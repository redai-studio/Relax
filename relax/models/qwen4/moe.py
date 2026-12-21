# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen4 shared expert forward with native grouped backward and EP transport.

Preserves native expert parameters and uses the serving batch-invariant
program. Expanded transport reduces weighted BF16 slots once in original router
order.
"""

from __future__ import annotations

import os
from copy import copy
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton.language as tl
from deep_ep import ElasticBuffer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.token_dispatcher import MoEFlexTokenDispatcher, _DeepepV2Manager
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from torch import Tensor
from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm
from transformer_engine.pytorch.module.base import get_dummy_wgrad

from relax.utils.logging_utils import get_logger


E_TOTAL, H, I, TOPK = 256, 2048, 512, 8
SG_CONFIG = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, GROUP_SIZE_M=8)
# Set before any GPU result; never widened automatically.
GRAD_TOLERANCE = dict(relative_l2=0.01, normalized_linf=0.02, absolute_floor=1e-5)
PROB_TOLERANCE = dict(relative_l2=1e-4, normalized_linf=1e-4, absolute_floor=1e-6)


def _counts(values, rows):
    if isinstance(values, torch.Tensor):
        assert values.device.type == "cpu", "Reuse DeepEP's CPU counts; no hidden GPU sync."
        values = values.tolist()
    values = tuple(int(v) for v in values)
    assert values and min(values) >= 0 and sum(values) == rows
    return values


def _weight_pack(weights):
    """Fresh storage inspection after DDP/optimizer remapping; never cache
    copies."""
    shape = tuple(weights[0].shape)
    assert all(tuple(w.shape) == shape and w.is_contiguous() for w in weights)
    storage = weights[0].untyped_storage().data_ptr()
    offsets = [w.storage_offset() for w in weights]
    step = offsets[1] - offsets[0]
    uniform = (
        abs(step) >= weights[0].numel()
        and all(w.untyped_storage().data_ptr() == storage for w in weights)
        and all(offsets[j] == offsets[0] + j * step for j in range(len(weights)))
    )
    if uniform:
        if step > 0:
            return weights[0].as_strided((len(weights), *shape), (step, shape[1], 1), offsets[0]), "view"
        # Torch prohibits negative strides. Read physical order from the last
        # logical expert; the caller maps IDs num_local_experts-1-e for this weight group.
        return weights[-1].as_strided((len(weights), *shape), (-step, shape[1], 1), offsets[-1]), "reverse_view"
    return torch.stack(weights, dim=0), "stack"


def _invoke(x, weights, out, probabilities, ids, metadata, weighted):
    sorted_ids, expert_ids, padded_count = metadata
    invoke_fused_moe_kernel(
        x,
        weights,
        None,
        out,
        None,
        None,
        None,
        probabilities,
        ids,
        sorted_ids,
        expert_ids,
        padded_count,
        weighted,
        1,
        SG_CONFIG,
        compute_type=tl.bfloat16,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        a_use_tma=False,
        b_use_tma=False,
        no_combine=False,
        c_sorted=False,
        filter_expert=True,
    )


def _dgrad(weights, gradient, counts, output_dtype):
    out = torch.empty(
        (sum(counts), weights[0].shape[1]),
        dtype=output_dtype,
        device=gradient.device,
    )
    general_grouped_gemm(
        list(weights),
        list(torch.split(gradient, counts)),
        [out],
        [None] * len(weights),
        output_dtype,
        layout="NN",
        m_splits=list(counts),
        single_output=True,
        grad=True,
    )
    return out


def _wgrad_operands(tensor: Tensor, counts: tuple[int, ...], padded: list[int]) -> list[Tensor]:
    parts = tensor.split(counts)
    if all(n == k for n, k in zip(counts, padded, strict=True)):
        return list(parts)
    # Pack once per operand, keeping the zeros inside each expert's K interval.
    zeros = tensor.new_zeros((127, tensor.size(1)))
    pieces = []
    for part, k in zip(parts, padded, strict=True):
        pieces.append(part)
        if k > part.size(0):
            pieces.append(zeros[: k - part.size(0)])
    return list(torch.cat(pieces).split(padded))


def _wgrad(inputs, gradient, weights, counts, fused):
    if fused:
        assert all(
            hasattr(w, "main_grad")
            and w.main_grad.dtype == torch.float32
            and w.main_grad.device == w.device
            and hasattr(w, "grad_added_to_main_grad")
            for w in weights
        ), "Native DDP FP32 main_grad must already exist."
        output = [w.main_grad for w in weights]
    else:
        output = [torch.empty_like(w, dtype=torch.float32) for w in weights]
    # cuBLAS issue 6580689: split-K can drop trailing rows in dY.T @ X.
    # Align only expert weight gradients. Dispatch, forward and dgrad use the true counts.
    padded = [(n + 127) // 128 * 128 for n in counts]
    general_grouped_gemm(
        _wgrad_operands(inputs, counts, padded),
        _wgrad_operands(gradient, counts, padded),
        output,
        [None] * len(weights),
        torch.float32,
        layout="NT",
        m_splits=padded,
        grad=True,
        accumulate=fused,
    )
    if not fused:
        return tuple(g.to(w.dtype) for g, w in zip(output, weights))
    returned = []
    for w in weights:
        w.grad_added_to_main_grad = True
        returned.append(get_dummy_wgrad(list(w.shape), w.dtype, zero=getattr(w, "zero_out_wgrad", False)))
    return tuple(returned)


def _activation_backward_chunks(da_unweighted, probabilities, gateup, activated):
    """Bound FP32 scratch while preserving the native BF16 operand
    boundaries."""
    dgateup = torch.empty_like(gateup)
    dprob = torch.empty_like(probabilities)
    for start in range(0, gateup.shape[0], 8192):
        end = min(start + 8192, gateup.shape[0])
        dprob[start:end].copy_((da_unweighted[start:end] * activated[start:end].float()).sum(dim=-1))
        probs = probabilities[start:end, None]
        da = (da_unweighted[start:end] * probs).to(torch.bfloat16).float()
        gate, up = gateup[start:end].float().chunk(2, dim=-1)
        sigmoid = torch.sigmoid(gate)
        dgate = da * up * sigmoid * (1 + gate * (1 - sigmoid))
        dup = da * gate * sigmoid
        dgateup[start:end, :I].copy_(dgate)
        dgateup[start:end, I:].copy_(dup)
        del da, gate, up, sigmoid, dgate, dup
    return dgateup, dprob


class _SGExpandedExpertsFn(torch.autograd.Function):
    # Release consumed output gradients before allocating the input gradient.
    boxed_grads_call = True

    @staticmethod
    def forward(ctx, x, probabilities, counts, fuse_wgrad, *weights):
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == H
        assert probabilities.dtype == torch.float32
        assert probabilities.shape == (x.shape[0],) and probabilities.is_contiguous()
        assert all(w.device == x.device for w in weights)
        local_experts = len(counts)
        assert len(weights) == 2 * local_experts
        w1, w2 = weights[:local_experts], weights[local_experts:]
        assert all(w.shape == (2 * I, H) and w.dtype == torch.bfloat16 for w in w1)
        assert all(w.shape == (H, I) and w.dtype == torch.bfloat16 for w in w2)
        assert all(w.requires_grad for w in weights), "Do not freeze or detach experts."
        counts = _counts(counts, x.shape[0])
        ctx.counts, ctx.fuse_wgrad = counts, bool(fuse_wgrad)
        ctx.empty = x.shape[0] == 0
        if ctx.empty:
            ctx.save_for_backward(x, probabilities, *weights)
            return torch.empty_like(x)
        ids = torch.repeat_interleave(
            torch.arange(local_experts, device=x.device, dtype=torch.int64),
            torch.tensor(counts, device=x.device),
            output_size=x.shape[0],
        ).view(-1, 1)
        packed1, mode1 = _weight_pack(w1)
        packed2, mode2 = _weight_pack(w2)
        reverse1, reverse2 = mode1 == "reverse_view", mode2 == "reverse_view"
        ids1 = local_experts - 1 - ids if reverse1 else ids
        metadata1 = moe_align_block_size(ids1, SG_CONFIG["BLOCK_SIZE_M"], local_experts)
        # FC1 and FC2 may occupy buffers with different physical expert order.
        # Reuse sort metadata only when their logical-to-physical maps agree.
        if reverse1 == reverse2:
            ids2, metadata2 = ids1, metadata1
        else:
            ids2 = local_experts - 1 - ids if reverse2 else ids
            metadata2 = moe_align_block_size(ids2, SG_CONFIG["BLOCK_SIZE_M"], local_experts)
        gateup = torch.empty((x.shape[0], 2 * I), device=x.device, dtype=x.dtype)
        activated = torch.empty((x.shape[0], I), device=x.device, dtype=x.dtype)
        probs = probabilities.view(-1, 1)
        _invoke(x, packed1, gateup, probs, ids1, metadata1, False)
        silu_and_mul(gateup, activated)
        # Rebuild these activations in backward instead of retaining them across layers.
        del gateup
        output = torch.empty_like(x)
        # Match actual default SG: FP32 FC2 accumulator * FP32 probability, THEN BF16.
        _invoke(activated, packed2, output, probs, ids2, metadata2, True)
        ctx.save_for_backward(x, probabilities, *weights)
        return output

    @staticmethod
    def backward(ctx, grad_outputs):
        grad_output = grad_outputs.pop()
        if ctx.empty:
            x, probabilities, *weights = ctx.saved_tensors
            grads = []
            for w in weights:
                if ctx.fuse_wgrad:
                    assert hasattr(w, "main_grad") and hasattr(w, "grad_added_to_main_grad")
                    w.grad_added_to_main_grad = True
                    grads.append(get_dummy_wgrad(list(w.shape), w.dtype, zero=True))
                else:
                    grads.append(torch.zeros_like(w))
            return torch.empty_like(x), torch.empty_like(probabilities), None, None, *grads
        x, probabilities, *weights = ctx.saved_tensors
        local_experts = len(ctx.counts)
        w1, w2 = weights[:local_experts], weights[local_experts:]
        # Replay the same serving FC1 and SiLU program at the saved inputs/weights.
        # This does not write main_grad; the native grouped wgrad path below owns it.
        ids = torch.repeat_interleave(
            torch.arange(local_experts, device=x.device, dtype=torch.int64),
            torch.tensor(ctx.counts, device=x.device),
            output_size=x.shape[0],
        ).view(-1, 1)
        packed1, mode1 = _weight_pack(w1)
        if mode1 == "reverse_view":
            ids = local_experts - 1 - ids
        metadata = moe_align_block_size(ids, SG_CONFIG["BLOCK_SIZE_M"], local_experts)
        gateup = torch.empty((x.shape[0], 2 * I), device=x.device, dtype=x.dtype)
        activated = torch.empty((x.shape[0], I), device=x.device, dtype=x.dtype)
        _invoke(x, packed1, gateup, probabilities.view(-1, 1), ids, metadata, False)
        silu_and_mul(gateup, activated)
        del packed1, ids, metadata
        dy = grad_output.contiguous()
        assert dy.dtype == torch.bfloat16
        # One grouped GEMM. This is the unweighted derivative, before probability scaling.
        da_unweighted = _dgrad(w2, dy, ctx.counts, torch.float32)
        dgateup, dprob = _activation_backward_chunks(da_unweighted, probabilities, gateup, activated)
        del da_unweighted, gateup
        # Bound FC2 scratch by grouping whole experts, preserving each GEMM's
        # complete row interval and its single main_grad accumulation.
        g2 = []
        row_start = 0
        for expert_start in range(0, local_experts, 8):
            counts = ctx.counts[expert_start : expert_start + 8]
            row_end = row_start + sum(counts)
            weighted_dy = torch.empty_like(dy[row_start:row_end])
            for start in range(row_start, row_end, 8192):
                end = min(start + 8192, row_end)
                weighted_dy[start - row_start : end - row_start].copy_(
                    dy[start:end].float() * probabilities[start:end, None]
                )
            g2.extend(
                _wgrad(
                    activated[row_start:row_end],
                    weighted_dy,
                    w2[expert_start : expert_start + 8],
                    counts,
                    ctx.fuse_wgrad,
                )
            )
            del weighted_dy
            row_start = row_end
        del activated, dy, grad_output
        dx = _dgrad(w1, dgateup, ctx.counts, torch.bfloat16)
        g1 = _wgrad(x, dgateup, w1, ctx.counts, ctx.fuse_wgrad)
        return dx, dprob, None, None, *g1, *g2


class Qwen4SGExpandedExperts(TEGroupedMLP):
    """Candidate spec replacement; inherited constructor keeps weight
    names/identities."""

    def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs):
        c = self.config
        assert is_batch_invariant_mode_enabled(), "Select this class only for Qwen4 BI1."
        assert os.getenv("RELAX_MOE_MATCH_TRAINING_ROUTED_EXPERT", "0").lower() not in ("1", "true", "yes", "on")
        assert c.tensor_model_parallel_size == c.pipeline_model_parallel_size == 1
        assert c.context_parallel_size in (1, 2)
        assert c.expert_model_parallel_size == self.ep_group.size() and self.ep_group.size() in (4, 8)
        assert self.num_local_experts * self.ep_group.size() == E_TOTAL
        assert self.tp_group.size() == 1
        assert c.num_moe_experts == E_TOTAL and c.hidden_size == H
        assert c.moe_ffn_hidden_size == I and c.moe_router_topk == TOPK
        assert c.moe_router_dtype == "fp32"
        assert c.gated_linear_unit and c.activation_func is F.silu
        assert not c.add_bias_linear and not c.fp8 and not c.fp4
        assert not c.moe_apply_probs_on_input and c.moe_expert_capacity_factor is None
        assert c.moe_grouped_gemm and not c.use_transformer_engine_op_fuser
        assert not getattr(self, "_qwen_expert_checkpoint_state", None), (
            "Expert-specific recompute state needs explicit integration review."
        )
        w1 = tuple(getattr(self.linear_fc1, f"weight{i}") for i in range(self.num_local_experts))
        w2 = tuple(getattr(self.linear_fc2, f"weight{i}") for i in range(self.num_local_experts))
        output = _SGExpandedExpertsFn.apply(
            permuted_local_hidden_states,
            permuted_probs,
            _counts(tokens_per_expert, permuted_local_hidden_states.shape[0]),
            c.gradient_accumulation_fusion,
            *w1,
            *w2,
        )
        return output, None


# The cache is per rank/process, keyed by the actual EP group and CUDA device.
# Its PG key and the contexts below keep the borrowed NCCL communicator alive.

logger = get_logger(__name__)

CAPACITY = 65536
_PAIR_CACHE = {}


def _event_args(buffer, asynchronous, allocate):
    # Same contract as relax.models.qwen3_5.deepep_expanded._event_args.
    return dict(
        previous_event=buffer.capture() if asynchronous and allocate else None,
        async_with_compute_stream=asynchronous,
        allocate_on_comm_stream=allocate,
    )


def get_buffer_pair(group, device, capacity=CAPACITY):
    device = torch.device(device)
    key = (group, device, capacity, H, TOPK, False, True)
    cached = _PAIR_CACHE.get(key)
    if cached is not None:
        return cached
    ep_size = group.size()
    assert ep_size in (4, 8) and device.type == "cuda"
    assert device.index == torch.cuda.current_device()
    assert os.environ.get("EP_DISABLE_GIN") == "1"
    # One-time subgroup materialization. No GPU scalar is read on cache hits.
    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.memory_saver import unmanaged_tms_allocations
    from relax.utils.reloadable_process_group import ReloadableProcessGroup, retain_process_groups

    free_before = torch.cuda.mem_get_info(device)[0]
    # DeepEP caches a borrowed raw NCCL handle across train-state sleep/wake.
    # Materialize its communicator outside TMS, and retain the owning group.
    with unmanaged_tms_allocations():
        warmup = torch.zeros(1, device=device)
        dist.all_reduce(warmup, group=group)
        dist.barrier(group=group, device_ids=[device.index])
        torch.cuda.synchronize(device)
        comm_pointer = int(group._get_backend(device)._comm_ptr())
        assert comm_pointer != 0
        del warmup
    if isinstance(group, ReloadableProcessGroup):
        retained = retain_process_groups([group], metadata_group=get_gloo_group())
        if retained is None:
            raise RuntimeError("Qwen4 DeepEP could not retain its borrowed NCCL communicator")
    free_after_comm = torch.cuda.mem_get_info(device)[0]
    common = dict(num_max_tokens_per_rank=capacity, hidden=H, num_topk=TOPK)
    # Keep ElasticBuffer's native defaults: CPU/GPU timeouts 300/100 seconds,
    # hybrid=True, deterministic=False, prefer_overlap_with_compute=True.
    single = ElasticBuffer(group, allow_multiple_reduction=False, **common)
    multiple = ElasticBuffer(group, allow_multiple_reduction=True, **common)
    assert tuple(single.get_physical_domain_size()) == (1, ep_size)
    assert tuple(single.get_logical_domain_size()) == (1, ep_size)
    assert tuple(multiple.get_logical_domain_size()) == (1, ep_size)
    free_after_buffers = torch.cuda.mem_get_info(device)[0]
    receipt = dict(
        capacity=capacity,
        hidden=H,
        topk=TOPK,
        ep_size=ep_size,
        device=str(device),
        single_num_bytes=single.num_bytes,
        multiple_num_bytes=multiple.num_bytes,
        measured_comm_initialization_bytes=free_before - free_after_comm,
        measured_buffer_initialization_bytes=free_after_comm - free_after_buffers,
        nccl_comm_pointer=comm_pointer,
        native_gpu_timeout_sec=100,
        native_cpu_timeout_sec=300,
        single_allow_multiple_reduction=False,
        backward_allow_multiple_reduction=True,
    )
    _PAIR_CACHE[key] = (single, multiple, receipt)
    logger.info("Qwen4 DeepEP buffer pair: %s", receipt)
    return _PAIR_CACHE[key]


class ExpandedDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, single, multiple, x, ids, probabilities, capacity, sms, asynchronous, allocate):
        assert not single.allow_multiple_reduction and multiple.allow_multiple_reduction
        assert single.group.size() == multiple.group.size() and single.group.size() in (4, 8)
        assert x.shape[1] == H and x.shape[0] <= capacity
        assert x.dtype == torch.bfloat16 and probabilities.dtype == torch.float32
        assert ids.shape == probabilities.shape == (x.shape[0], TOPK)
        rx, _, rp, handle, event = single.dispatch(
            x.contiguous(),
            topk_idx=ids,
            topk_weights=probabilities,
            num_experts=E_TOTAL,
            num_max_tokens_per_rank=capacity,
            expert_alignment=1,
            num_sms=sms,
            do_expand=True,
            do_cpu_sync=True,
            do_handle_copy=True,
            **_event_args(single, asynchronous, allocate),
        )
        if asynchronous:
            event.current_stream_wait()
        counts = tuple(handle.num_recv_tokens_per_expert_list)
        assert len(counts) * single.group.size() == E_TOTAL and sum(counts) == rx.shape[0]
        # Keep copied routing metadata for backward. Like native fused_a2a,
        # event/input references are local and expire after the stream wait.
        ctx.single, ctx.multiple, ctx.handle = single, multiple, handle
        ctx.sms = handle.num_sms  # Preserve DeepEP's resolved native auto-SM choice.
        ctx.asynchronous, ctx.allocate = asynchronous, allocate
        ctx.set_materialize_grads(False)
        return rx, rp, handle, counts

    @staticmethod
    def backward(ctx, dx, dp, _handle, _counts):
        assert dx is not None and dp is not None
        gx, gp, event = ctx.multiple.combine(
            dx.contiguous(),
            ctx.handle,
            topk_weights=dp.float().contiguous(),
            num_sms=ctx.sms,
            **_event_args(ctx.multiple, ctx.asynchronous, ctx.allocate),
        )
        if ctx.asynchronous:
            event.current_stream_wait()
        return None, None, gx, None, gp, None, None, None, None


class ExpandedCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, single, slots, handle, sms, asynchronous, allocate):
        assert not single.allow_multiple_reduction and handle.do_expand
        output, _, event = single.combine(
            slots.contiguous(),
            handle,
            num_sms=sms,
            **_event_args(single, asynchronous, allocate),
        )
        if asynchronous:
            event.current_stream_wait()
        ctx.single, ctx.handle, ctx.sms = single, handle, handle.num_sms
        ctx.asynchronous, ctx.allocate = asynchronous, allocate
        return output

    @staticmethod
    def backward(ctx, dy):
        routed_dy, _, _, _, event = ctx.single.dispatch(
            dy.contiguous(),
            handle=ctx.handle,
            do_expand=True,
            num_sms=ctx.sms,
            **_event_args(ctx.single, ctx.asynchronous, ctx.allocate),
        )
        if ctx.asynchronous:
            event.current_stream_wait()
        return None, routed_dy, None, None, None, None


class Qwen4ExpandedManager(_DeepepV2Manager):
    """Existing native manager interface, expanded rows and canonical slot
    combine."""

    def __init__(self, group, num_local_experts, router_topk, num_experts, config, capacity=CAPACITY):
        assert is_batch_invariant_mode_enabled()
        assert group.size() in (4, 8) and num_local_experts * group.size() == num_experts
        assert router_topk == TOPK and num_experts == E_TOTAL
        assert config.hidden_size == H and config.moe_router_dtype == "fp32"
        assert not config.fp8 and not config.fp4
        assert config.moe_expert_capacity_factor is None
        assert not config.moe_apply_probs_on_input
        super().__init__(group, num_local_experts, router_topk, num_experts, config)
        self.capacity = capacity
        self.backward_buffer = None
        self.cache_receipt = None

    def dispatch(self, hidden_states, async_finish=False, allocate_on_comm_stream=False):
        self.buffer, self.backward_buffer, self.cache_receipt = get_buffer_pair(
            self.group, hidden_states.device, self.capacity
        )
        hidden, self.dispatched_probs, self.handle, counts = ExpandedDispatch.apply(
            self.buffer,
            self.backward_buffer,
            hidden_states,
            self.token_indices,
            self.token_probs,
            self.capacity,
            self.num_sms,
            async_finish,
            allocate_on_comm_stream,
        )
        # Existing TE grouped backward requires CPU counts; this is the native
        # dispatch do_cpu_sync=True path, not an additional cache hot-path sync.
        self.tokens_per_expert = torch.tensor(counts, dtype=torch.long)
        return hidden

    def get_permuted_hidden_states_by_experts(self, hidden_states):
        return hidden_states, self.dispatched_probs

    def get_restored_hidden_states_by_experts(self, hidden_states):
        return hidden_states

    def combine(self, hidden_states, async_finish=False, allocate_on_comm_stream=False):
        assert self.handle is not None
        output = ExpandedCombine.apply(
            self.buffer,
            hidden_states,
            self.handle,
            self.handle.num_sms,
            async_finish,
            allocate_on_comm_stream,
        )
        # Both autograd contexts independently retain copied handle metadata.
        self.handle = None
        return output


class Qwen4SharedMoELayer(MoELayer):
    """Model-owned construction choice; native parameters/router/shared hooks
    remain."""

    def __init__(
        self,
        config,
        submodules=None,
        layer_number=None,
        pg_collection=None,
        is_mtp_layer=False,
        hash_moe_layer_threshold=None,
        name=None,
        dispatch_capacity=CAPACITY,
    ):
        assert is_batch_invariant_mode_enabled()
        assert config.moe_token_dispatcher_type == "flex"
        assert config.moe_flex_dispatcher_backend == "deepep"
        assert config.moe_megakernel_backend is None and config.moe_latent_size is None
        assert config.transformer_impl != "inference_optimized"
        assert not is_mtp_layer, "MTP is not qualified by this candidate."
        from megatron.core.transformer.enums import CudaGraphModule

        assert config.moe_shared_expert_gate and config.moe_shared_expert_intermediate_size == 512
        assert not config.use_grouped_gemm_for_shared_expert
        assert not config.moe_shared_expert_overlap
        assert not config.overlap_moe_expert_parallel_comm
        assert not config.overlap_dispatch_backward_with_experts_wgrad
        assert not config.fine_grained_activation_offloading
        assert not config.fp8 and not config.fp4
        assert not (
            {CudaGraphModule.moe_router, CudaGraphModule.moe_preprocess} & set(config.cuda_graph_modules or ())
        )
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
            name=name,
        )
        assert isinstance(self.experts, Qwen4SGExpandedExperts)
        from relax.models.qwen4.shared_expert import Qwen4RawSharedExpertMLP

        assert isinstance(self.shared_experts, Qwen4RawSharedExpertMLP)
        assert self.shared_experts.use_shared_expert_gate and self.shared_experts.gate_weight is not None
        dispatcher = self.token_dispatcher
        assert isinstance(dispatcher, MoEFlexTokenDispatcher)
        assert dispatcher.tp_size == 1 and dispatcher.ep_size in (4, 8)
        assert not hasattr(self, "_inference_token_dispatcher")
        # An explicit component selection during construction, not method patching.
        # The original dispatcher retains shared-expert and CUDA-graph hooks.
        # At ETP1 these have identical rank order; reuse the EP communicator used by weight sync.
        assert dist.get_process_group_ranks(dispatcher.ep_group) == dist.get_process_group_ranks(
            dispatcher.tp_ep_group
        )
        dispatcher._comm_manager = Qwen4ExpandedManager(
            group=dispatcher.ep_group,
            num_local_experts=dispatcher.num_local_experts,
            router_topk=config.moe_router_topk,
            num_experts=config.num_moe_experts,
            config=config,
            capacity=dispatch_capacity,
        )

    def forward(
        self,
        hidden_states: Tensor,
        intermediate_tensors: Any = None,
        padding_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> tuple[Tensor, None]:
        assert intermediate_tensors is None
        assert self.fwd_execution_map == ["route", "expert_compute", "postprocess"]
        return super().forward(
            hidden_states,
            intermediate_tensors=None,
            padding_mask=padding_mask,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
        )

    def shared_experts_compute(self, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
        assert self.fwd_execution_map == ["route", "expert_compute", "postprocess"]
        raw = super().shared_experts_compute(hidden_states)
        assert isinstance(raw, torch.Tensor)
        return raw, hidden_states

    def postprocess(self, output: Tensor, shared_expert_output: tuple[Tensor, Tensor]) -> Tensor:
        raw, hidden = shared_expert_output
        # Preserve native combine/reshape ownership exactly once, without native gate/join.
        routed = super().postprocess(output, None)
        from relax.models.qwen4.shared_expert import SharedGateAdd

        return SharedGateAdd.apply(hidden, self.shared_experts.gate_weight, raw, routed)


def bind_moe(spec, dispatch_capacity=CAPACITY):
    """Called only by the release Qwen4 provider's existing BI1 spec branch."""
    if not is_batch_invariant_mode_enabled():
        return
    from megatron.core.models.gpt.moe_module_specs import _build_shared_experts

    from relax.models.qwen4.router import Qwen4SharedTopKRouter
    from relax.models.qwen4.shared_expert import Qwen4RawSharedExpertMLP

    for layer in spec.layer_specs:
        mlp = layer.submodules.mlp
        if not isinstance(mlp, partial) or mlp.func not in (MoELayer, Qwen4SharedMoELayer):
            raise TypeError("Unexpected Qwen4 MoE layer specification")
        kwargs = dict(mlp.keywords or {})
        modules = copy(kwargs["submodules"])
        modules.router = Qwen4SharedTopKRouter
        expert = modules.experts
        if not isinstance(expert, partial) or expert.func not in (TEGroupedMLP, Qwen4SGExpandedExperts):
            raise TypeError("Unexpected Qwen4 grouped-expert specification")
        modules.experts = partial(Qwen4SGExpandedExperts, *expert.args, **dict(expert.keywords or {}))
        shared = modules.shared_experts
        if not isinstance(shared, partial) or shared.func not in (_build_shared_experts, Qwen4RawSharedExpertMLP):
            raise TypeError("Unexpected Qwen4 shared-expert specification")
        modules.shared_experts = partial(Qwen4RawSharedExpertMLP, *shared.args, **dict(shared.keywords or {}))
        kwargs["submodules"] = modules
        kwargs["dispatch_capacity"] = dispatch_capacity
        layer.submodules.mlp = partial(Qwen4SharedMoELayer, *mlp.args, **kwargs)
