# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Four-way Zigzag CP adapters for the packed Qwen long-context recipe."""

import os
from functools import wraps

import torch
import torch.nn.functional as F

from relax.utils.data import zigzag


def split_axis(value, size, dim, rank):
    return torch.cat([value.narrow(dim, a, b - a) for a, b in zigzag.ranges(value.size(dim), size, rank)], dim=dim)


def _preprocess(input_ids, attention_mask, pre_process=True, pg_collection=None, alignment=None):
    from megatron.core import parallel_state as ps
    from megatron.core.packed_seq_params import PackedSeqParams

    if pg_collection is None:
        tp, cp, rank = (
            ps.get_tensor_model_parallel_world_size(),
            ps.get_context_parallel_world_size(),
            ps.get_context_parallel_rank(),
        )
    else:
        tp, cp, rank = pg_collection.tp.size(), pg_collection.cp.size(), pg_collection.cp.rank()
    base = tp * cp * (2 if cp > 1 else 1)
    if alignment is None:
        alignment = base
    if alignment <= 0 or alignment % base:
        raise ValueError(f"Invalid packed alignment {alignment} for TP={tp}, CP={cp}")
    keep = attention_mask.bool()
    lengths = keep.sum(dim=-1, dtype=torch.int32)
    padded = ((lengths + alignment - 1) // alignment) * alignment
    cu = F.pad(padded.cumsum(0, dtype=torch.int32), (1, 0))
    widths = padded.tolist()
    maximum = max(widths)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=maximum,
        max_seqlen_kv=maximum,
    )
    if not pre_process:
        return input_ids, params
    result = input_ids.new_zeros((sum(widths) // cp, *input_ids.shape[2:]))
    offset = 0
    for row, width in enumerate(widths):
        valid = input_ids[row, keep[row]]
        for lo, hi in zigzag.ranges(width, cp, rank):
            part = valid[lo:hi]
            result[offset : offset + len(part)] = part
            offset += hi - lo
    return result.unsqueeze(0), params


def _mtp_roll(native):
    @wraps(native)
    def roll(tensor, shifts, dims, cu_seqlens, cp_group, fill_value=0):
        size = cp_group.size()
        bounds = zigzag.partition_bounds(cu_seqlens, size)
        out = native(tensor, shifts, dims, bounds, cp_group, fill_value)
        # The two sides of each artificial seam both belong to rank zero.
        if cp_group.rank() == 0:
            # Short documents can have empty quarters. Repair each internal boundary only once.
            seams = bounds[:-1].view(-1, zigzag.REPEATS)[:, 1:]
            ends = bounds[1:].view(-1, zigzag.REPEATS)[:, 1:]
            valid = (seams > cu_seqlens[:-1, None]) & (seams < ends)
            indices = (seams[valid] // size).to(device=tensor.device, dtype=torch.long)
            out.index_copy_(dims, indices - 1, tensor.index_select(dims, indices))
        return out

    return roll


def install(*, ple_enabled: bool = True) -> None:
    """Bind the new partition to the same Python consumers used by the pinned
    recipe."""
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as bridge
    from megatron.bridge.training.utils import packed_seq_utils
    from megatron.core.context_parallel_layout import routes
    from megatron.core.ssm import mamba_context_parallel as mamba
    from megatron.core.ssm.gated_delta_net import common as gdn
    from megatron.core.transformer import multi_token_prediction as mtp
    from megatron.core.transformer import ple_input_halo_cp as ple

    from relax.models.qwen3_8.ops.ple_halo import quad_halo_windows

    # ROCm's 4a4de8657 patch builds PLE windows inline. Remove this guard and the one at installation
    # once all supported Megatron patches provide _input_halo_windows via an upgrade or backport.
    if ple_enabled and os.environ.get("QWEN38_PLE_INPUT_HALO_CP") == "1" and not hasattr(ple, "_input_halo_windows"):
        raise RuntimeError("Quad zigzag with PLE input halos requires the current Relax Megatron patch")

    if bridge.preprocess_packed_seqs is _preprocess:
        return
    bridge.preprocess_packed_seqs = _preprocess

    def split(val, cp_size, seq_dim, cp_rank=None):
        return split_axis(val, cp_size, seq_dim, cp_rank)

    bridge.split_data_cp_rank = split

    def thd_index(cu_seqlens, *, total_tokens, cp_group, device):
        return zigzag.local_positions(
            cu_seqlens.to(device), total_tokens // cp_group.size(), cp_group.size(), cp_group.rank()
        )

    packed_seq_utils.get_thd_cp_partition_indices = thd_index

    def mamba_indices(cu_seqlens, total_tokens, cp_size, cp_rank):
        return zigzag.local_positions(cu_seqlens, total_tokens // cp_size, cp_size, cp_rank).int()

    mamba._thd_partitioned_indices = mamba_indices
    build = gdn._build_thd_cp_a2a_perm

    def gdn_perm(cu_seqlens, cp_size, t_global):
        return build(zigzag.partition_bounds(cu_seqlens, cp_size), cp_size, t_global)

    gdn._build_thd_cp_a2a_perm = gdn_perm
    build_segments = routes._build_thd_layout_segments

    def route_segments(cu, cp_size, cp_rank, cp_partition_mode):
        if cp_partition_mode == "zigzag":
            partitions = [cu[0]]
            for lo, hi in zip(cu, cu[1:]):
                cuts = zigzag.boundaries(hi - lo, cp_size)
                partitions.extend(lo + b for a, b in zip(cuts, cuts[1:], strict=False) if b > a)
            cu = partitions
        return build_segments(cu, cp_size, cp_rank, cp_partition_mode)

    routes._build_thd_layout_segments = route_segments
    mtp._roll_tensor_packed_seq_zigzag_cp = _mtp_roll(mtp._roll_tensor_packed_seq_zigzag_cp)
    if ple_enabled and hasattr(ple, "_input_halo_windows"):
        ple._input_halo_windows = quad_halo_windows
