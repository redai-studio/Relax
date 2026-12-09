# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from NVIDIA/Megatron-LM#8161, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

"""Use the inverse permutation for GDN context-parallel reorder gradients."""

from functools import lru_cache

import torch
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm import gated_delta_net as mcore_gdn
from torch.distributed import ProcessGroup


class _PermuteAlongDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, perm, inverse, dim):
        ctx.dim = dim
        ctx.save_for_backward(inverse)
        return x.index_select(dim, perm)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(ctx.dim, inverse), None, None, None


@lru_cache(maxsize=8)
def _head_permutations(
    sections: tuple[int, ...], cp_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    perm = mcore_gdn.common._build_head_perm_for_split_sections(sections, cp_size, device)
    return perm, perm.argsort()


def _cp_to_hp(
    qkvzba: torch.Tensor,
    in_proj_split_sections: tuple[int, ...],
    cp_size: int,
    cp_group: ProcessGroup,
    cu_seqlens_q: torch.Tensor | None,
    seq_len: int,
    packed_seq_params: PackedSeqParams | None,
    *,
    head_permuted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    common = mcore_gdn.common
    if cp_size == 1:
        return common.a2a_cp_to_hp(
            qkvzba, in_proj_split_sections, cp_size, cp_group, cu_seqlens_q, seq_len, packed_seq_params
        )
    if not head_permuted:
        perm, inverse = _head_permutations(in_proj_split_sections, cp_size, qkvzba.device)
        qkvzba = _PermuteAlongDim.apply(qkvzba, perm, inverse, -1)
    packed = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
    qkvzba = common.tensor_a2a_cp2hp(
        qkvzba, seq_dim=0, head_dim=-1, cp_group=cp_group, undo_attention_load_balancing=not packed
    )
    if not packed:
        return qkvzba, None
    idx, inv = common._build_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len)
    return _PermuteAlongDim.apply(qkvzba, idx, inv, 0), inv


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
    idx = torch.empty_like(thd_cp_a2a_inv)
    idx[thd_cp_a2a_inv] = torch.arange(idx.numel(), device=idx.device)
    norm_out = _PermuteAlongDim.apply(norm_out, thd_cp_a2a_inv, idx, 0)
    return common.tensor_a2a_hp2cp(
        norm_out, seq_dim=0, head_dim=-1, cp_group=cp_group, redo_attention_load_balancing=False
    )


def install() -> None:
    """Install on the GDN consumer when MCore lacks inverse-gather backward."""
    common = getattr(mcore_gdn, "common", None)
    if common is None or hasattr(common, "_PermuteAlongDim"):
        return
    gdn = mcore_gdn.gdn
    if gdn.a2a_cp_to_hp is common.a2a_cp_to_hp and gdn.a2a_hp_to_cp is common.a2a_hp_to_cp:
        gdn.a2a_cp_to_hp = _cp_to_hp
        gdn.a2a_hp_to_cp = _hp_to_cp
