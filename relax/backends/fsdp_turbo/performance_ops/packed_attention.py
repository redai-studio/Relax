# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Convert Ulysses rank-major shards to contiguous, unpadded document rows."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _rank_rows(layout, device):
    # All-to-all gives [rank, doc, token]. Each document has its own padded shard width.
    widths = torch.tensor(layout.local_lengths, device=device)
    starts = torch.tensor(layout.local_offsets[:-1], device=device)
    offsets = torch.tensor(layout.offsets, device=device)
    rows = torch.arange(layout.offsets[-1], device=device)
    doc = torch.repeat_interleave(
        torch.arange(len(layout.lengths), device=device), offsets.diff(), output_size=rows.numel()
    )
    pos = rows - offsets[doc]
    return (pos // widths[doc]) * layout.local_offsets[-1] + starts[doc] + pos % widths[doc]


def pack_rows(x, layout, dim=1):
    if x.size(dim) != layout.local_offsets[-1] * layout.cp_size:
        raise ValueError("Packed sequence length does not match document shards")
    if layout.cp_size == 1:
        return x
    return x.index_select(dim, _rank_rows(layout, x.device))


def restore_rows(x, layout):
    if layout.cp_size == 1:
        return x
    padded = x.new_zeros((x.size(0), layout.local_offsets[-1] * layout.cp_size, *x.shape[2:]))
    return padded.index_copy_(1, _rank_rows(layout, x.device), x)


def packed_gdn(module, hidden, mask, layout):
    """Run one segmented convolution and recurrent scan per pack."""
    from fsdp_turbo.modules.gated_delta_net import (
        apply_mask_to_padding_states,
        ulysses_gdn_all_to_all_heads,
        ulysses_gdn_all_to_all_output,
        ulysses_gdn_get_conv_params,
        ulysses_gdn_slice_a_log_dt_bias,
    )
    from fsdp_turbo.ops import get_op

    from ..model_utils import _ulysses_cp_context
    from .context_parallel import conv_time_first

    group, rank, size = _ulysses_cp_context()
    if (rank, size) != (layout.cp_rank, layout.cp_size) or hidden.size(0) != 1:
        raise ValueError("Packed GDN requires one pack with a matching Ulysses group")
    hidden = apply_mask_to_padding_states(hidden, mask)
    mixed = module.in_proj_qkv(hidden)
    z = module.in_proj_z(hidden)
    b, a = module.in_proj_b(hidden), module.in_proj_a(hidden)
    if size > 1:
        mixed, b, a, _ = ulysses_gdn_all_to_all_heads(module, mixed, b, a, 1, hidden.size(1), group, size)
    mixed, b, a = (pack_rows(x, layout) for x in (mixed, b, a))
    kd, vd = module.key_dim // size, module.value_dim // size
    weight, bias = (
        ulysses_gdn_get_conv_params(module, rank, kd, vd) if size > 1 else (module.conv1d.weight, module.conv1d.bias)
    )
    # Both AscendC wrappers consume host lists. Keep offsets off the device.
    cu = torch.tensor(layout.offsets, dtype=torch.int64, device="cpu")
    mixed = conv_time_first(module, mixed, weight.squeeze(1), bias, module.activation, cu_seqlens=cu)
    q, k, v = mixed.split((kd, kd, vd), -1)
    q, k = (x.unflatten(-1, (-1, module.head_k_dim)) for x in (q, k))
    v = v.unflatten(-1, (-1, module.head_v_dim))
    if not getattr(module, "gdn_grouped_qk", False) and v.size(2) != q.size(2):
        repeat = v.size(2) // q.size(2)
        q, k = (x.repeat_interleave(repeat, dim=2) for x in (q, k))
    g = ulysses_gdn_slice_a_log_dt_bias(module, a, rank, v.size(2))
    out, _ = get_op("chunk_gated_delta_rule")(
        q, k, v, g=g, beta=b.sigmoid(), cu_seqlens=cu, use_qk_l2norm_in_kernel=True
    )
    if size > 1:
        out = ulysses_gdn_all_to_all_output(restore_rows(out, layout), group)
    out = module.norm(out.reshape(-1, module.head_v_dim), z.reshape(-1, module.head_v_dim))
    return module.out_proj(out.reshape_as(z))
