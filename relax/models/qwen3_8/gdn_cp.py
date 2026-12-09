# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from NVIDIA/Megatron-LM#8161, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

"""GDN CP adapter wiring fused Triton layout ops and THD permutation
caching."""

from functools import lru_cache

import torch
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm import gated_delta_net as mcore_gdn
from torch.distributed import ProcessGroup

from relax.models.qwen3_8.ops.gdn_cp_ops import (
    FusedA2AHp2CpAndUnpack,
    FusedGatherRowsAndSplit4,
    FusedPermuteAndA2ACp2Hp,
    PermuteAlongDim,
    build_a2a_tiled_runs,
)


@lru_cache(maxsize=8)
def _head_permutations(
    sections: tuple[int, ...], cp_size: int, device: torch.device
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    perm = mcore_gdn.common._build_head_perm_for_split_sections(sections, cp_size, device)
    inv = perm.argsort()
    c_hp = perm.numel() // cp_size
    a2a_runs = build_a2a_tiled_runs(perm.cpu().tolist(), c_hp, device)
    return perm, inv, a2a_runs


def _get_thd_cp_a2a_perm(
    cu_seqlens_q: torch.Tensor,
    cp_size: int,
    seq_len: int,
    packed_seq_params: PackedSeqParams | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cacheable = packed_seq_params is not None and not cu_seqlens_q.is_inference()
    version = cu_seqlens_q._version if cacheable else None
    if cacheable:
        cached = getattr(packed_seq_params, "_relax_gdn_thd_cp_perm", None)
        if cached is not None:
            c_meta, c_cu, c_ver, c_idx, c_inv = cached
            if c_meta == (cp_size, seq_len) and c_cu is cu_seqlens_q and c_ver == version:
                return c_idx, c_inv
    idx, inv = mcore_gdn.common._build_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len)
    if cacheable:
        packed_seq_params._relax_gdn_thd_cp_perm = ((cp_size, seq_len), cu_seqlens_q, version, idx, inv)
    return idx, inv


def _lookup_cached_fwd_idx(
    packed_seq_params: PackedSeqParams | None,
    thd_cp_a2a_inv: torch.Tensor,
) -> torch.Tensor | None:
    cached = getattr(packed_seq_params, "_relax_gdn_thd_cp_perm", None)
    if cached is not None:
        _, _, _, c_idx, c_inv = cached
        if c_inv is thd_cp_a2a_inv:
            return c_idx
    return None


def _cp_to_hp(
    qkvzba: torch.Tensor,
    in_proj_split_sections: tuple[int, ...],
    cp_size: int,
    cp_group: ProcessGroup,
    cu_seqlens_q: torch.Tensor | None,
    seq_len: int,
    packed_seq_params: PackedSeqParams | None,
    *,
    split_sections: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None]:
    common = mcore_gdn.common
    if cp_size == 1:
        return common.a2a_cp_to_hp(
            qkvzba, in_proj_split_sections, cp_size, cp_group, cu_seqlens_q, seq_len, packed_seq_params
        )
    perm, inverse, a2a_runs = _head_permutations(in_proj_split_sections, cp_size, qkvzba.device)
    packed = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
    qkvzba = FusedPermuteAndA2ACp2Hp.apply(qkvzba, a2a_runs, perm, inverse, cp_size, cp_group)
    if not packed:
        return common._undo_attention_load_balancing(qkvzba, cp_size), None
    idx, inv = _get_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len, packed_seq_params)
    if (
        split_sections is not None
        and len(split_sections) == 4
        and all(section > 0 for section in split_sections)
        and qkvzba.ndim == 3
        and qkvzba.shape[1] == 1
        and qkvzba.shape[-1] == sum(split_sections)
        and idx.shape[0] == qkvzba.shape[0]
    ):
        return FusedGatherRowsAndSplit4.apply(qkvzba, idx, inv, tuple(split_sections)), inv
    return PermuteAlongDim.apply(qkvzba, idx, inv, 0), inv


_cp_to_hp._relax_supports_fused_split4 = True


def _hp_to_cp(
    norm_out: torch.Tensor,
    cp_size: int,
    cp_group: ProcessGroup,
    packed_seq_params: PackedSeqParams | None,
    thd_cp_a2a_inv: torch.Tensor | None,
) -> torch.Tensor:
    common = mcore_gdn.common
    if cp_size == 1 or packed_seq_params is None or packed_seq_params.qkv_format != "thd":
        return common.a2a_hp_to_cp(norm_out, cp_size, cp_group, packed_seq_params, thd_cp_a2a_inv)
    assert thd_cp_a2a_inv is not None
    idx = _lookup_cached_fwd_idx(packed_seq_params, thd_cp_a2a_inv)
    if idx is None or idx.shape != thd_cp_a2a_inv.shape or idx.device != thd_cp_a2a_inv.device:
        idx = torch.empty_like(thd_cp_a2a_inv)
        idx[thd_cp_a2a_inv] = torch.arange(idx.numel(), device=idx.device)
    norm_out = PermuteAlongDim.apply(norm_out, thd_cp_a2a_inv, idx, 0)
    return FusedA2AHp2CpAndUnpack.apply(norm_out, cp_size, cp_group)


def install() -> None:
    """Install on the GDN consumer when MCore lacks inverse-gather backward."""
    common = getattr(mcore_gdn, "common", None)
    if common is None or hasattr(common, "_PermuteAlongDim"):
        return
    gdn = mcore_gdn.gdn
    if gdn.a2a_cp_to_hp is common.a2a_cp_to_hp and gdn.a2a_hp_to_cp is common.a2a_hp_to_cp:
        gdn.a2a_cp_to_hp = _cp_to_hp
        gdn.a2a_hp_to_cp = _hp_to_cp
