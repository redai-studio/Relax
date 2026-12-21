# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Direct TP×CP exchange with permutation-only backward for packed GDN."""

from functools import lru_cache
from types import FunctionType

import torch
from megatron.core.context_parallel_layout import conversion
from megatron.core.context_parallel_layout.routes import (
    _build_thd_layout_segments,
    _build_thd_layout_side_route,
    _validate_thd_route_partitioning,
)

from relax.hot_tune.sft.megatron.operators.gdn import gdn_training_forward
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


@lru_cache(maxsize=8)
def _report_activation(rank):
    logger.info("Direct packed GDN TP×CP exchange executed on rank %s", rank)


def _sp_segments(offsets, cp_size, tp_size, group_order, layout):
    shard_len = offsets[-1] // (cp_size * tp_size)
    by_group_rank = [None] * len(group_order)
    for cp_rank in range(cp_size):
        segments, _ = _build_thd_layout_segments(offsets, cp_size, cp_rank, layout)
        for tp_rank in range(tp_size):
            start = tp_rank * shard_len
            stop = start + shard_len
            shard = []
            for global_start, length, local_start in segments:
                left = max(start, local_start)
                right = min(stop, local_start + length)
                if left < right:
                    shard.append((global_start + left - local_start, right - left, left - start))
            by_group_rank[group_order[cp_rank * tp_size + tp_rank]] = shard
    return by_group_rank


@lru_cache(maxsize=64)
def _route(offsets, cp_size, tp_size, group_order, rank, device):
    if torch.autograd._profiler_enabled():
        route_offsets = ",".join(map(str, offsets))
        with torch.profiler.record_function(f"relax.gdn_cp.route_offsets:{route_offsets}"):
            pass
    offsets = list(dict.fromkeys(offsets))
    _validate_thd_route_partitioning(offsets, cp_size)
    zigzag = _sp_segments(offsets, cp_size, tp_size, group_order, "zigzag")
    contiguous = _sp_segments(offsets, cp_size, tp_size, group_order, "contiguous")
    return (
        _build_thd_layout_side_route(zigzag[rank], contiguous, device=device),
        _build_thd_layout_side_route(contiguous[rank], zigzag, device=device),
    )


class _PermutedExchange(torch.autograd.Function):
    """Send each row exactly once and invert the route in backward."""

    @staticmethod
    def forward(ctx, value, group, send, receive):
        ctx.group = group
        ctx.send = send
        ctx.receive = receive
        send_index, input_splits = send
        receive_index, output_splits = receive
        packed = conversion._pack_thd_cp_route_send_buffer(value, send_index)
        exchanged = conversion.all_to_all(group, packed, output_splits, input_splits)
        return conversion._scatter_thd_cp_route_recv_buffer(exchanged, receive_index, value.shape)

    @staticmethod
    def backward(ctx, gradient):
        # Both index vectors are permutations. The transpose of the forward
        # exchange swaps the two routes, including their unequal split sizes.
        with torch.profiler.record_function("relax.gdn_cp.direct_tp_cp_backward"):
            original_order = _PermutedExchange.apply(gradient, ctx.group, ctx.receive, ctx.send)
        return original_order, None, None, None


class _DirectConverter(conversion.CpPartitionModeConverter):
    def convert(self, value, *, seq_dim=0, sequence_parallel=False):
        packed = self.packed_seq_params
        offsets = getattr(packed, "cu_seqlens_q_cpu", None)
        cp = self.cp_group
        tp = self.tp_group
        group = self.tp_cp_group
        if (
            not self.conversion_needed
            or not isinstance(value, torch.Tensor)
            or seq_dim != 0
            or {self.source_partition_mode, self.target_partition_mode} != {"zigzag", "contiguous"}
            or not sequence_parallel
            or self.config.cuda_graph_impl == "full_iteration"
            or getattr(packed, "qkv_format", None) != "thd"
            or not offsets
            or getattr(packed, "cu_seqlens_q_padded", None) is not packed.cu_seqlens_q
            or tp is None
            or tp.size() <= 1
            or group is None
            or group.size() != cp.size() * tp.size()
            or offsets[-1] != value.shape[0] * group.size()
        ):
            return super().convert(value, seq_dim=seq_dim, sequence_parallel=sequence_parallel)

        order = conversion._get_sbhd_group_rank_by_logical_rank(cp, tp, group)
        zigzag, contiguous = _route(tuple(offsets), cp.size(), tp.size(), order, group.rank(), value.device)
        send, receive = (zigzag, contiguous) if self.source_partition_mode == "zigzag" else (contiguous, zigzag)
        with torch.profiler.record_function("relax.gdn_cp.direct_tp_cp"):
            result = _PermutedExchange.apply(value, group, send, receive)
        _report_activation(torch.distributed.get_rank())
        packed.cp_partition_mode = self.target_partition_mode
        return result


def _with_global(fn, key, value):
    globals_ = dict(fn.__globals__, **{key: value})
    patched = FunctionType(fn.__code__, globals_, fn.__name__, fn.__defaults__, fn.__closure__)
    patched.__kwdefaults__ = fn.__kwdefaults__
    return patched


@lru_cache(maxsize=4)
def _forward(fn):
    key = "convert_module_input_tensors_cp_partition_mode"
    converter = fn.__globals__.get(key)
    if converter is not conversion.convert_module_input_tensors_cp_partition_mode:
        raise TypeError("Direct packed GDN patch requires the native Megatron CP layout converter")
    return _with_global(fn, key, _with_global(converter, "CpPartitionModeConverter", _DirectConverter))


def gdn_forward(original, layer, args, kwargs):
    context = args[2] if len(args) > 2 else kwargs.get("inference_context")
    if context is not None or kwargs.get("inference_params") is not None:
        return original(*args, **kwargs)
    return _forward(gdn_training_forward(original).__func__)(layer, *args, **kwargs)
