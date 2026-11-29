# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import MethodType, SimpleNamespace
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


@pytest.mark.parametrize("pre_process,has_input", [(True, True), (False, False), (True, False)])
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_qwen_decoder_receives_sp_mask_and_postprocess_receives_cp_mask(monkeypatch, pre_process, has_input, tp_rank):
    text = pytest.importorskip("megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model")
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel import mappings

    # SP scatter is a local slice; use the explicit TP group without starting a rendezvous.
    monkeypatch.setattr(mappings, "get_tensor_model_parallel_group_if_none", lambda group: group)

    # CP0's two zigzag pieces for a document of 13 tokens padded to 16.
    ids = torch.tensor([[1, 2, 3, 4, 13, 0, 0, 0]])
    mask = ids == 0
    hidden = torch.zeros(4, 1, 2)
    model = SimpleNamespace(
        config=Namespace(sequence_parallel=True, ple_layer_ids=[]),
        pre_process=pre_process,
        pg_collection=SimpleNamespace(tp=SimpleNamespace(size=lambda: 2, rank=lambda: tp_rank)),
        position_embedding_type="none",
        mtp_process=False,
        embedding=Mock(scatter_to_sequence_parallel=False, return_value=torch.zeros(8, 1, 2)),
        decoder=Mock(return_value=hidden),
        _postprocess=Mock(return_value=hidden),
    )
    model._preprocess = MethodType(GPTModel._preprocess, model)
    text.Qwen3VLGPTModel.forward(
        model,
        ids,
        None,
        None,
        decoder_input=hidden if has_input else None,
        padding_mask=mask,
    )
    torch.testing.assert_close(model.decoder.call_args.kwargs["padding_mask"], mask.chunk(2, dim=1)[tp_rank])
    torch.testing.assert_close(model._postprocess.call_args.kwargs["padding_mask"], mask)


@pytest.mark.parametrize("family", ["gpt", "hybrid"])
def test_bridge_later_stage_scatter_is_local_to_decoder(family, monkeypatch):
    step = pytest.importorskip("megatron.bridge.training.gpt_step")
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.tensor_parallel import mappings

    monkeypatch.setattr(mappings, "get_tensor_model_parallel_group_if_none", lambda group: group)
    ids = torch.tensor([[1, 2, 3, 4, 13, 0, 0, 0]])
    cp_mask = ids == 0
    hidden = torch.zeros(4, 1, 2)
    model = SimpleNamespace(
        config=Namespace(
            sequence_parallel=True,
            ple_layer_ids=[],
            moe_n_hash_layers=0,
            mtp_num_layers=None,
            fine_grained_activation_offloading=False,
            moe_paged_stash=False,
            is_hybrid_model=family == "hybrid",
        ),
        pre_process=False,
        post_process=False,
        mtp_process=True,
        pg_collection=SimpleNamespace(tp=SimpleNamespace(size=lambda: 2, rank=lambda: 1), cp=None),
        position_embedding_type="none",
        share_embeddings_and_output_weights=False,
        decoder=Mock(return_value=hidden),
        mtp=Mock(return_value=hidden),
        embedding=Mock(),
        _postprocess=Mock(),
    )
    model._preprocess = MethodType(GPTModel._preprocess, model)
    mask = step._prepare_packed_padding_mask(
        cp_mask, config=model.config, model=model, pg_collection=model.pg_collection
    )
    torch.testing.assert_close(mask, cp_mask)
    forward = GPTModel.forward if family == "gpt" else HybridModel.forward
    forward(model, input_ids=ids, position_ids=None, attention_mask=None, padding_mask=mask)
    torch.testing.assert_close(model.decoder.call_args.kwargs["padding_mask"], cp_mask[:, 4:])
    consumer = model._postprocess if family == "gpt" else model.mtp
    torch.testing.assert_close(consumer.call_args.kwargs["padding_mask"], cp_mask)
