# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


pytest.importorskip("megatron.training.arguments")

from relax.backends.megatron.arguments import _validate_mok_workspace  # noqa: E402


@pytest.mark.parametrize("dynamic,qkv", [(True, "bshd"), (False, "thd")])
@pytest.mark.parametrize("capacity", [None, True, 256, 513, 768])
def test_variable_mok_batches_require_compatible_fixed_capacity(dynamic, qkv, capacity):
    args = Namespace(
        moe_megakernel_backend="mok",
        fp8="e4m3",
        fp8_recipe="mxfp8",
        context_parallel_size=4,
        use_dynamic_batch_size=dynamic,
        qkv_format=qkv,
        moe_megakernel_backend_config={"fixed_num_local_tokens": capacity} if capacity is not None else None,
    )
    if capacity == 768:
        _validate_mok_workspace(args)
    else:
        with pytest.raises(ValueError, match="fixed_num_local_tokens"):
            _validate_mok_workspace(args)


@pytest.mark.parametrize("length", [32, 37])
@pytest.mark.parametrize("rank", range(4))
def test_legacy_vl_cp_forward_excludes_alignment_padding_from_aux_loss(monkeypatch, rank, length):
    bridge = pytest.importorskip("megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model")
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.moe.moe_utils import compute_routing_scores_for_aux_loss

    # Keep the real Bridge packing and MoE statistics; capture their LM boundary on CPU.
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *_: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    model = SimpleNamespace(
        pg_collection=SimpleNamespace(
            cp=SimpleNamespace(size=lambda: 4, rank=lambda: rank), tp=SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        ),
        config=Namespace(
            fp8="e4m3",
            fp8_recipe="mxfp8",
            moe_megakernel_backend="mok",
            sequence_parallel=False,
            spatial_merge_size=2,
            mtp_num_layers=None,
        ),
        pre_process=False,
        language_model=Mock(),
        use_dist_train=False,
        image_token_id=1000,
        video_token_id=1001,
        vision_start_token_id=1002,
    )
    ids = torch.arange(length)[None]
    cu = torch.tensor([0, 128], dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu
    )
    bridge.Qwen3VLModel.forward(model, ids, attention_mask=torch.ones_like(ids), packed_seq_params=params)
    inputs = model.language_model.call_args.kwargs
    positions = torch.arange(128).view(8, 16)[[rank, 7 - rank]].flatten()
    expected = positions < length
    assert torch.equal(inputs["padding_mask"][0], ~expected)
    assert torch.equal(inputs["input_ids"][0, expected], positions[expected])
    logits = torch.stack((positions.float(), -positions.float()), dim=-1)
    routed, scores = compute_routing_scores_for_aux_loss(logits, 1, "softmax", padding_mask=inputs["padding_mask"][0])
    reference_routes, reference_scores = compute_routing_scores_for_aux_loss(logits[expected], 1, "softmax")
    torch.testing.assert_close(routed.sum(0), reference_routes.sum(0))
    torch.testing.assert_close(scores.sum(0), reference_scores.sum(0))
