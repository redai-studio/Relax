# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


pytest.importorskip("megatron.training.arguments")

from relax.backends.megatron.arguments import _validate_qwen38_sft_mok_packing  # noqa: E402


@pytest.mark.parametrize(
    "backend,mode,custom",
    [
        ("fsdp", "bridge", None),
        ("fsdp_turbo", "bridge", None),
        ("megatron", "raw", None),
        ("megatron", "bridge", "demo.provide"),
    ],
)
def test_common_validation_rejects_incompatible_packing_providers(backend, mode, custom):
    from relax.utils.arguments import relax_validate_args

    args = Namespace(
        qwen38_sft_mok_packing=True, train_backend=backend, megatron_to_hf_mode=mode, custom_model_provider_path=custom
    )
    with pytest.raises(ValueError, match="built-in patched Qwen3.8 Megatron Bridge"):
        relax_validate_args(args)


def test_packing_requires_the_bridge_model_to_consume_document_alignment():
    bridge = pytest.importorskip("megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model")
    from relax.backends.megatron.model_provider import _maybe_mark_unsplit_forward

    args = Namespace(qwen38_sft_mok_packing=True)
    with pytest.raises(ValueError, match="qwen38_sft_document_alignment"):
        _maybe_mark_unsplit_forward(args, torch.nn.Module())
    _maybe_mark_unsplit_forward(args, object.__new__(bridge.Qwen3VLModel))
    assert args.uses_unsplit_forward


@pytest.mark.parametrize("capacity", [None, True, 256, 513, 32768, 16384])
def test_capacity_covers_the_full_1m_singleton(capacity):
    args = Namespace(
        qwen38_sft_mok_packing=True,
        loss_type="sft",
        task_type="causal_lm",
        colocate=True,
        fully_async=False,
        hybrid=False,
        use_dynamic_batch_size=True,
        dynamic_context_parallel=False,
        allgather_cp=False,
        qkv_format="thd",
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=32,
        moe_megakernel_backend="mok",
        fp8="e4m3",
        fp8_recipe="mxfp8",
        max_tokens_per_gpu=16384,
        seq_length=1048576,
        moe_megakernel_backend_config={"fixed_num_local_tokens": capacity},
    )
    if capacity == 32768:
        _validate_qwen38_sft_mok_packing(args)
    else:
        with pytest.raises(ValueError, match="fixed_num_local_tokens.*32768"):
            _validate_qwen38_sft_mok_packing(args)
    args.qwen38_sft_mok_packing = False
    _validate_qwen38_sft_mok_packing(args)


@pytest.mark.parametrize("length", [32, 37])
@pytest.mark.parametrize("pre_process", [True, False])
@pytest.mark.parametrize("rank", range(4))
def test_bridge_packs_token_ids_and_padding_mask_on_each_cp_shard(monkeypatch, rank, length, pre_process):
    bridge = pytest.importorskip("megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model")
    from megatron.core.packed_seq_params import PackedSeqParams

    # Call the real Bridge forward and capture its inputs to the language model.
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
        pre_process=pre_process,
        square_merge_size=4,
        language_model=Mock(),
        use_dist_train=False,
        image_token_id=1000,
        video_token_id=1001,
        vision_start_token_id=1002,
    )
    ids = torch.arange(length)[None]
    model.language_model.embedding.side_effect = lambda input_ids, position_ids: input_ids.T.unsqueeze(-1).float()
    cu = torch.tensor([0, 128], dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu
    )
    params.qwen38_sft_document_alignment = 128
    bridge.Qwen3VLModel.forward(model, ids, attention_mask=torch.ones_like(ids), packed_seq_params=params)
    inputs = model.language_model.call_args.kwargs
    positions = torch.arange(128).view(8, 16)[[rank, 7 - rank]].flatten()
    expected = positions < length
    assert torch.equal(inputs["padding_mask"][0], ~expected)
    assert torch.equal(inputs["input_ids"][0, expected], positions[expected])
    if pre_process:
        assert torch.equal(inputs["decoder_input"][:, 0, 0], inputs["input_ids"][0])


def test_sft_mok_finishes_only_inflight_muon_buckets():
    from relax.backends.megatron.model import _finish_sft_mok_param_gathers

    pending, idle, distopt = Mock(), Mock(), Mock()
    pending.ddp_config.use_distributed_optimizer = idle.ddp_config.use_distributed_optimizer = False
    idle.param_gather_handle = None
    distopt.ddp_config.use_distributed_optimizer = True
    _finish_sft_mok_param_gathers(
        [SimpleNamespace(bucket_groups=[idle, distopt], expert_parallel_bucket_groups=[pending])]
    )
    pending.start_param_sync.assert_called_once_with(force_sync=True)
    idle.start_param_sync.assert_not_called()
    distopt.start_param_sync.assert_not_called()
