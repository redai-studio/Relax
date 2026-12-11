# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Four-way Zigzag CP adapters for the packed Qwen long-context recipe."""

from functools import wraps
from itertools import accumulate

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


def _halo_inputs(hidden, lengths, group, halo, mode, packed):
    """Construct document-bounded convolution windows and their gradient-
    preserving inputs."""
    from megatron.core.ssm.mamba_context_parallel import reconstruct_tensor_cp
    from torch.distributed.nn.functional import all_gather

    size, rank = group.size(), group.rank()
    device = hidden.device
    # (global start, global end, owner, local offset, offset in owner's halo payload)
    segments = []
    send = []
    windows = []
    offset = 0
    halo_width = 0
    for base, length in zip(accumulate((0, *lengths)), lengths, strict=False):
        doc = []
        for peer in range(size):
            local = offset
            slot = halo_width
            for lo, hi in zigzag.ranges(length, size, peer):
                n = hi - lo
                if not n:
                    continue
                tail = min(halo, n)
                doc.append((base + lo, base + hi, peer, local, slot))
                if peer == rank:
                    send.append(hidden.narrow(0, local + n - tail, tail))
                    windows.append((base, base + lo, base + hi))
                local += n
                slot += tail
        segments.extend(sorted(doc))
        offset = local
        halo_width = slot
    if mode == "adaptive":
        mode = "halo" if all(hi - lo >= halo for lo, hi, *_ in segments) else "full"

    def indices(intervals):
        return torch.cat([torch.arange(a, b, device=device, dtype=torch.long) for a, b in intervals])

    rows = [(max(base, lo - halo), hi) for base, lo, hi in windows]
    ids = indices(rows)
    positions = indices([(a - base, hi - base) for (a, hi), (base, _, _) in zip(rows, windows, strict=True)])
    keeps = []
    end = 0
    for (a, hi), (_, lo, _) in zip(rows, windows, strict=True):
        keeps.append((end + lo - a, end + hi - a))
        end += hi - a
    if mode == "full":
        source = reconstruct_tensor_cp(hidden, packed, dim=0, differentiable=True)
        return source.index_select(0, ids), ids, positions, indices(keeps)
    if mode != "halo":
        raise ValueError(f"Invalid PLE input halo transport {mode!r}")
    if halo_width:
        boundaries = all_gather(torch.cat(send), group=group)
        source = torch.cat((hidden, *boundaries))
    else:
        source = hidden
    # Each remote intersection is a suffix of its owner's segment.
    from bisect import bisect_right

    ends = [item[1] for item in segments]
    reads = []
    for a, b in rows:
        i = bisect_right(ends, a)
        while a < b:
            lo, hi, peer, local, slot = segments[i]
            stop = min(b, hi)
            if peer == rank:
                start = local + a - lo
            else:
                tail = min(halo, hi - lo)
                start = len(hidden) + peer * halo_width + slot + a - (hi - tail)
            reads.append((start, start + stop - a))
            a, i = stop, i + 1
    return source.index_select(0, indices(reads)), ids, positions, indices(keeps)


def _ple(layer, hidden):
    import os

    from megatron.core import parallel_state
    from megatron.core.transformer import ple_input_halo_cp as ple

    if any(p.requires_grad for p in layer.parameters()) or layer.tp_group.size() != 1:
        raise RuntimeError("Input-halo PLE requires TP1 and frozen PLE parameters")
    group = parallel_state.get_context_parallel_group()
    lengths = ple._prepared_lengths(layer)
    mode = os.environ.get("QWEN38_PLE_INPUT_HALO_TRANSPORT", "halo")
    x, ids, positions, keep = _halo_inputs(hidden, lengths, group, layer.halo, mode, layer._cp_packed_seq_params)
    embeddings = layer.ple_embedding(layer._ngram_ids.index_select(1, ids)).to(x.dtype)
    key, value = layer.key_proj(embeddings), layer.value_proj(embeddings)
    from relax.utils.env import Envs

    rows = Envs.RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS
    if rows < 0:
        raise ValueError("PLE pointwise chunk rows must be nonnegative")
    if rows:
        gated, normalized = ple._chunked_pointwise(layer, x, key, value, rows)
    else:
        gated, normalized = ple._pointwise(
            x,
            key,
            value,
            layer.norm_key.weight,
            layer.norm_query.weight,
            layer.norm_conv.weight,
            layer.n,
            layer.hidden_size,
            layer.norm_eps,
        )
    conv = layer._causal_dilated_conv(normalized, positions.view(-1, 1))
    return (gated + F.silu(conv.float()).to(x.dtype)).index_select(0, keep)


def install():
    """Bind the new partition to the same Python consumers used by the pinned
    recipe."""
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as bridge
    from megatron.bridge.training.utils import packed_seq_utils
    from megatron.core.context_parallel_layout import routes
    from megatron.core.ssm import mamba_context_parallel as mamba
    from megatron.core.ssm.gated_delta_net import common as gdn
    from megatron.core.transformer import multi_token_prediction as mtp
    from megatron.core.transformer import ple_input_halo_cp as ple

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
    ple.forward_input_halo = _ple
