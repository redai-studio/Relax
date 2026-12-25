# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_rank_agreement(rank, rendezvous):
    from relax.backends.megatron.model_provider import _maybe_mark_unsplit_forward, synchronize_unsplit_forward
    from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import (
        _chunk_with_mla_pairing,
        _synchronize_fusion_groups,
    )
    from relax.utils.data.packing import get_binpack_partitions, padded_document_length, vl_cp_document_alignment
    from relax.utils.distributed_utils import init_gloo_group

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        init_gloo_group()
        args = Namespace(qwen38_sft_mok_packing=False)
        model = torch.nn.Module()
        if rank == 0:
            model.uses_unsplit_forward = True
            model.unsplit_token_alignment = 16
        _maybe_mark_unsplit_forward(args, model)
        synchronize_unsplit_forward(args)
        assert args.uses_unsplit_forward
        assert args.unsplit_token_alignment == 16
        alignment = vl_cp_document_alignment(args, tp_size=1, cp_size=2)
        lengths = [padded_document_length(length, alignment) for length in [5, 5]]
        assert get_binpack_partitions(lengths, max_tokens_per_gpu=32) == [[0], [1]]

        args = Namespace(uses_unsplit_forward=True, unsplit_token_alignment=16 if rank == 0 else 24)
        synchronize_unsplit_forward(args)
        assert args.unsplit_token_alignment == 48

        declaration = (".q_a_proj.", ".kv_a_proj_with_mqa.", ".gate_proj.")
        groups = _synchronize_fusion_groups([declaration] if rank == 0 else [])
        tensor = torch.zeros(8)
        weights = [(f"layers.0{fragment}weight", tensor) for fragment in declaration]
        chunks = iter(_chunk_with_mla_pairing(weights, tensor.nbytes, extra_fused_groups=groups))
        assert next(chunks) == weights
        assert list(chunks) == []
        with pytest.raises(ValueError, match="Incomplete"):
            list(_chunk_with_mla_pairing(weights[:-1], tensor.nbytes, extra_fused_groups=groups))
        with pytest.raises(ValueError, match="Duplicate member"):
            list(_chunk_with_mla_pairing([weights[0], *weights], tensor.nbytes, extra_fused_groups=groups))

        conflicting_group = (".gate_proj.", ".up_proj.")
        with pytest.raises(ValueError, match="only appear once"):
            _synchronize_fusion_groups([declaration] if rank == 0 else [conflicting_group])
    finally:
        dist.destroy_process_group()


def test_packing_alignment_and_fusion_boundaries_agree_across_ranks(tmp_path):
    mp.spawn(_check_rank_agreement, args=(str(tmp_path / "rendezvous"),), nprocs=2)


def test_vl_cp_document_alignment_preserves_default_and_honors_model_contract():
    from relax.utils.data.packing import vl_cp_document_alignment

    # Generic VL models without model-declared unsplit alignment keep tp*cp*2 even under MXFP8.
    generic_mxfp8_args = Namespace(qwen38_sft_mok_packing=False, fp8="e4m3", fp8_recipe="mxfp8")
    assert vl_cp_document_alignment(generic_mxfp8_args, tp_size=1, cp_size=4) == 8

    # Model-declared unsplit_token_alignment (e.g. KimiK3VLModel FP8/MXFP8) scales per CP rank.
    mxfp8_tp1 = Namespace(qwen38_sft_mok_packing=False, unsplit_token_alignment=32)
    mxfp8_tp2 = Namespace(qwen38_sft_mok_packing=False, unsplit_token_alignment=64)
    fp8_tp1 = Namespace(qwen38_sft_mok_packing=False, unsplit_token_alignment=16)

    assert vl_cp_document_alignment(mxfp8_tp1, tp_size=1, cp_size=4) == 128
    assert vl_cp_document_alignment(mxfp8_tp2, tp_size=2, cp_size=4) == 256
    assert vl_cp_document_alignment(fp8_tp1, tp_size=1, cp_size=4) == 64
