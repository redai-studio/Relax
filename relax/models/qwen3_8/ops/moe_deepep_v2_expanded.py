# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Expanded DeepEP v2 manager for Qwen3.8 / Qwen4 BF16 MoE without
permute/unpermute.

When DeepEP v2 (`--moe-flex-dispatcher-backend deepepv2`, `EP_DISABLE_GIN=1`)
is selected, `buffer.dispatch(..., do_expand=True)` directly outputs
expert-permuted tokens and 1D aligned probabilities, eliminating
`_indices_to_multihot`, `permute`, and `unpermute` while remaining strictly
computation-equivalent. Sets `buffer.deterministic` from
`RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC` (default `False`, matching DeepEP v1's
non-sorted receive semantics) to avoid Megatron's extra bucketize + stable sort
+ double-copy overhead.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_PRIMED_EP_GROUP_IDS: set[int] = set()
_EXPANDED_LOGGED = False


def _prime_ep_group_once(group: dist.ProcessGroup) -> None:
    """Prime an EP subgroup NCCL communicator once before DeepEP v2 caches
    it."""
    gid = id(group)
    if gid in _PRIMED_EP_GROUP_IDS:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    scalar = torch.ones((), device=device, dtype=torch.float32)
    dist.all_reduce(scalar, group=group)
    torch.cuda.synchronize(device)
    _PRIMED_EP_GROUP_IDS.add(gid)


def _event_args(buffer: Any, asynchronous: bool, allocate: bool) -> dict[str, Any]:
    return {
        "previous_event": buffer.capture() if asynchronous and allocate else None,
        "async_with_compute_stream": asynchronous,
        "allocate_on_comm_stream": allocate,
    }


class _Qwen38ExpandedDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, x, indices, probs, experts, capacity, sms, asynchronous, allocate):
        out, _, out_probs, handle, event = buffer.dispatch(
            x.contiguous(),
            topk_idx=indices,
            topk_weights=probs,
            num_experts=experts,
            num_max_tokens_per_rank=capacity,
            expert_alignment=1,
            num_sms=sms,
            do_expand=True,
            do_cpu_sync=True,
            **_event_args(buffer, asynchronous, allocate),
        )
        if asynchronous:
            event.current_stream_wait()
        counts = tuple(handle.num_recv_tokens_per_expert_list)
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.asynchronous = asynchronous
        ctx.allocate = allocate
        ctx.set_materialize_grads(False)
        return out, out_probs, handle, counts

    @staticmethod
    def backward(ctx, dx, dp, _handle, _counts):
        if dx is None or dp is None:
            raise RuntimeError("Qwen38ExpandedDispatch.backward requires both dx and dp")
        gx, gp, event = ctx.buffer.combine(
            dx.contiguous(),
            ctx.handle,
            topk_weights=dp.float().contiguous(),
            num_sms=ctx.handle.num_sms,
            **_event_args(ctx.buffer, ctx.asynchronous, ctx.allocate),
        )
        if ctx.asynchronous:
            event.current_stream_wait()
        return None, gx, None, gp, None, None, None, None, None


class _Qwen38ExpandedCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, x, handle, asynchronous, allocate):
        def _run_combine() -> tuple[torch.Tensor]:
            combined_out, _, event = buffer.combine(
                x.contiguous(),
                handle,
                num_sms=handle.num_sms,
                **_event_args(buffer, asynchronous, allocate),
            )
            if asynchronous:
                event.current_stream_wait()
            return (combined_out.detach(),)

        replay_fn = None
        if Envs.RELAX_QWEN38_QSA_CP and Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:
            from relax.models.qwen3_8 import qsa_cp

            replay_fn = getattr(qsa_cp, "replay_output", None)
        if replay_fn is not None:
            (out,) = replay_fn("moe_combine", _Qwen38ExpandedCombine, _run_combine)
            out = out.detach()
        else:
            (out,) = _run_combine()
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.asynchronous = asynchronous
        ctx.allocate = allocate
        return out

    @staticmethod
    def backward(ctx, grad):
        out, _, _, _, event = ctx.buffer.dispatch(
            grad.contiguous(),
            handle=ctx.handle,
            do_expand=True,
            num_sms=ctx.handle.num_sms,
            **_event_args(ctx.buffer, ctx.asynchronous, ctx.allocate),
        )
        if ctx.asynchronous:
            event.current_stream_wait()
        return None, out, None, None, None


def install_deepep_v2_expanded() -> bool:
    """Install Qwen3.8/Qwen4 expanded DeepEP v2 manager on Megatron's
    `_DeepepV2Manager` when `RELAX_QWEN38_DEEPEP_V2_EXPANDED=1`."""
    if not Envs.RELAX_QWEN38_DEEPEP_V2_EXPANDED:
        return False
    from megatron.core.transformer.moe import fused_a2a as fa
    from megatron.core.transformer.moe import token_dispatcher as mcore_td

    if not getattr(fa, "HAVE_DEEP_EP_V2", False) or not callable(getattr(fa, "get_elastic_buffer", None)):
        logger.warning("RELAX_QWEN38_DEEPEP_V2_EXPANDED requested, but DeepEP v2 is unavailable.")
        return False

    orig_cls = getattr(mcore_td, "_DeepepV2Manager", None)
    if orig_cls is None:
        return False
    if getattr(orig_cls, "_relax_qwen38_expanded", False):
        return True

    os.environ.setdefault("EP_DISABLE_GIN", "1")
    default_capacity = int(os.environ.get("DEEPEP_V2_MAX_TOKENS_PER_RANK", "131072"))

    class Qwen38ExpandedDeepepV2Manager(orig_cls):
        _relax_qwen38_expanded = True

        def __init__(self, group, num_local_experts, router_topk, num_experts, config):
            super().__init__(group, num_local_experts, router_topk, num_experts, config)
            self._qwen38_expand_enabled = (
                Envs.RELAX_QWEN38_DEEPEP_V2_EXPANDED
                and not getattr(config, "fp8", None)
                and not getattr(config, "fp4", None)
                and not getattr(config, "moe_router_padding_for_quantization", False)
                and not getattr(config, "moe_combine_in_fp32", False)
                and not getattr(config, "moe_apply_probs_on_input", False)
                and getattr(config, "moe_expert_capacity_factor", None) is None
                and getattr(config, "moe_router_dtype", None) == "fp32"
                and group.size() <= 8
                and num_experts == group.size() * num_local_experts
            )
            self._qwen38_capacity = self.max_tokens_per_rank or default_capacity
            self.dispatched_probs = None

        def _get_buffer(self, hidden_states: torch.Tensor):
            if not self._qwen38_expand_enabled:
                return super()._get_buffer(hidden_states)
            _prime_ep_group_once(self.group)
            cap = self._qwen38_capacity
            if hidden_states.shape[0] > cap:
                raise ValueError(
                    f"Qwen38ExpandedDeepepV2Manager input has {hidden_states.shape[0]} rows > capacity {cap}"
                )
            self.buffer = fa.get_elastic_buffer(
                self.group,
                num_max_tokens_per_rank=cap,
                hidden=hidden_states.shape[1],
                num_topk=self.token_indices.shape[1],
            )
            if hasattr(self.buffer, "deterministic"):
                self.buffer.deterministic = bool(Envs.RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC)
            return self.buffer

        def dispatch(
            self,
            hidden_states: torch.Tensor,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
        ) -> torch.Tensor:
            global _EXPANDED_LOGGED
            if not self._qwen38_expand_enabled or hidden_states.dtype != torch.bfloat16:
                return super().dispatch(
                    hidden_states,
                    async_finish=async_finish,
                    allocate_on_comm_stream=allocate_on_comm_stream,
                )
            probs = self.token_probs if self.token_probs.dtype == torch.float32 else self.token_probs.float()
            buf = self._get_buffer(hidden_states)
            if not _EXPANDED_LOGGED:
                _EXPANDED_LOGGED = True
                logger.info(
                    "Qwen3.8 DeepEP v2 do_expand=True active (capacity=%d, ep=%d, local_experts=%d, num_sms=%d, deterministic=%s).",
                    self._qwen38_capacity,
                    self.group.size(),
                    self.num_local_experts,
                    self.num_sms,
                    getattr(buf, "deterministic", None),
                )
            hidden, self.dispatched_probs, self.handle, counts = _Qwen38ExpandedDispatch.apply(
                buf,
                hidden_states,
                self.token_indices,
                probs,
                self.num_experts,
                self._qwen38_capacity,
                self.num_sms,
                async_finish,
                allocate_on_comm_stream,
            )
            self.tokens_per_expert = torch.tensor(counts, dtype=torch.long)
            return hidden

        def get_permuted_hidden_states_by_experts(self, hidden_states: torch.Tensor):
            if not self._qwen38_expand_enabled:
                return super().get_permuted_hidden_states_by_experts(hidden_states)
            return hidden_states, self.dispatched_probs

        def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if not self._qwen38_expand_enabled:
                return super().get_restored_hidden_states_by_experts(hidden_states)
            return hidden_states

        def combine(
            self,
            hidden_states: torch.Tensor,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
        ) -> torch.Tensor:
            if not self._qwen38_expand_enabled:
                return super().combine(
                    hidden_states,
                    async_finish=async_finish,
                    allocate_on_comm_stream=allocate_on_comm_stream,
                )
            out = _Qwen38ExpandedCombine.apply(
                self.buffer,
                hidden_states,
                self.handle,
                async_finish,
                allocate_on_comm_stream,
            )
            self.handle = None
            self.dispatched_probs = None
            return out

    mcore_td._DeepepV2Manager = Qwen38ExpandedDeepepV2Manager
    logger.info("Installed Qwen3.8 expanded DeepEP v2 manager on Megatron _DeepepV2Manager.")
    return True
