# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch


bridge_vision = pytest.importorskip("megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl")

from relax.models.minimax_m31.bridge import MiniMaxM31Bridge, MiniMaxM31ModelProvider  # noqa: E402
from relax.models.minimax_m31.vlm import MiniMaxM31VLModel  # noqa: E402


@pytest.mark.parametrize(
    ("sparse", "legacy_factory", "gate_dtype"),
    [(False, False, torch.float32), (False, True, torch.float32), (True, False, torch.bfloat16)],
)
def test_minimax_router_precision_survives_bridge_pre_wrap(monkeypatch, sparse, legacy_factory, gate_dtype):
    from megatron.bridge.models.minimax_m3.minimax_m3_bridge import MiniMaxM3VLModelProvider
    from megatron.core.transformer.module import Float16Module
    from megatron.core.transformer.moe.router import TopKRouter

    from relax.backends.megatron.model_provider import configure_model_fp32

    text = SimpleNamespace(
        torch_dtype=torch.bfloat16,
        num_hidden_layers=2,
        hidden_size=4,
        intermediate_size=8,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_local_experts=2,
        sparse_attention_config={
            "sparse_attention_freq": [sparse, True],
            "use_sparse_attention": True,
            "sparse_score_type": "max",
            "sparse_disable_index_value": [True],
            "sparse_num_index_heads": 1,
        },
    )
    bridge = MiniMaxM31Bridge()
    if legacy_factory:
        # Older Bridge versions always build the base provider, even for registered subclasses.
        bridge.PROVIDER_CLASS = MiniMaxM3VLModelProvider
    provider = bridge.provider_bridge(SimpleNamespace(config=SimpleNamespace(text_config=text)))
    assert provider.lightning_indexer_layers == ([] if sparse else [1])
    # Exercise Core's router without constructing a full decoder or its CUDA-only bias buffer.
    provider.moe_router_enable_expert_bias = False
    provider.perform_initialization = False
    groups = SimpleNamespace(tp=None, expt_tp=None, cp=None, tp_cp=None, tp_dp_cp=None)
    router = TopKRouter(provider, pg_collection=groups)
    router.share_embeddings_and_output_weights = False
    router.shared_embedding_or_output_weight = None
    monkeypatch.setattr(provider, "provide_language_model", lambda **kwargs: router)

    model = provider.provide(pre_process=False, post_process=False)
    assert provider.moe_router_dtype == "fp32"
    assert router.weight.dtype == gate_dtype
    if provider.pre_wrap_hook is not None:
        (model,) = provider.pre_wrap_hook([model])
    configure_model_fp32(model)
    wrapped = Float16Module(provider, model)
    assert wrapped.module.language_model.weight.dtype == gate_dtype


def test_minimax_packed_vision_isolates_images():
    config = SimpleNamespace(
        hidden_size=24,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        patch_size=2,
        temporal_patch_size=2,
    )
    model = MiniMaxM31VLModel.__new__(MiniMaxM31VLModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(spatial_merge_size=2)
    model.vision_tower = bridge_vision.MiniMaxM3VisionTower(config, spatial_merge_size=2)
    model.multi_modal_projector = bridge_vision.MiniMaxM3ProjectorMLP(24, 32, 24, bias=True)
    model.patch_merge_mlp = bridge_vision.MiniMaxM3ProjectorMLP(96, 32, 24, bias=True)
    model.eval()
    pixels = torch.randn(20, 24, generator=torch.Generator().manual_seed(42))
    grids = [[1, 2, 2], [1, 2, 4], [1, 2, 4]]
    model.pre_process = True
    model.config._pg_collection = SimpleNamespace(cp=SimpleNamespace(size=lambda: 1))
    model.config.sequence_parallel = False
    model.config.image_token_id, model.config.video_token_id = 7, 8
    model.language_model = lambda *, decoder_input, **kwargs: decoder_input
    with torch.no_grad():
        packed = model(
            input_ids=torch.full((1, 5), 7),
            inputs_embeds=torch.zeros(1, 5, 24),
            pixel_values=pixels,
            grid_thws=torch.tensor(grids),
        )
        separate = [
            model.get_image_features(patches, torch.tensor([grid]))
            for patches, grid in zip(pixels.split([4, 8, 8]), grids, strict=True)
        ]
        torch.testing.assert_close(packed[:, 0], torch.cat(separate), rtol=1e-5, atol=1e-6)


def test_minimax_forward_returns_tensor_when_labels_are_absent():
    model = MiniMaxM31VLModel.__new__(MiniMaxM31VLModel)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    groups = SimpleNamespace(cp=SimpleNamespace(size=lambda: 1), tp=SimpleNamespace(size=lambda: 2, rank=lambda: 1))
    model.config = SimpleNamespace(_pg_collection=groups, sequence_parallel=True)
    logits = torch.zeros(1, 3, 8)
    mask = torch.tensor([[0, 1, 1]])
    labels = torch.tensor([[1, 2, 3]])
    expected_logits = logits.clone()
    expected_mask = mask.clone()

    def language_forward(*, labels, loss_mask, padding_mask, **kwargs):
        if labels is None:
            assert loss_mask is None
            torch.testing.assert_close(padding_mask, torch.tensor([[False, False, True]]))
            return logits
        assert padding_mask is None
        torch.testing.assert_close(loss_mask, expected_mask, rtol=0, atol=0)
        return torch.zeros_like(labels, dtype=torch.float32)

    model.language_model = language_forward
    # A later pipeline stage receives a CP-local mask. Its second SP shard
    # must exclude only the last token, independently of the target mask.
    output = model(loss_mask=mask, padding_mask=torch.tensor([[False, True, True, False, False, True]]))
    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output, expected_logits, rtol=0, atol=0)

    token_losses, returned_mask = model(labels=labels, loss_mask=mask)
    assert token_losses.shape == labels.shape
    torch.testing.assert_close(returned_mask, expected_mask, rtol=0, atol=0)


@pytest.fixture
def minimax_runtime():
    provider = SimpleNamespace(
        freeze_language_model=False, freeze_vision_model=True, freeze_vision_projection=True, num_query_groups=4
    )
    args = SimpleNamespace(
        loss_type="custom_loss",
        sft_predict_interval=None,
        colocate=True,
        fully_async=False,
        debug_train_only=False,
        debug_rollout_only=False,
        lora_rank=0,
        lora_scope="language",
        lora_merge_mode=False,
        multimodal_keys={"image": "images"},
        overlap_grad_reduce=False,
        context_parallel_size=8,
        dynamic_context_parallel=False,
        enable_mtp_training=False,
        qkv_format="thd",
        allgather_cp=False,
        tensor_model_parallel_size=2,
        cp_partition_mode="zigzag",
        apply_rope_fusion=False,
    )
    return provider, args


@pytest.mark.parametrize(
    "loss_type,multimodal_keys,lora_rank,lora_scope,merge_mode,frozen_vision,error",
    [
        ("sft", {"image": "images"}, 0, "all", False, False, "trainable vision parameters"),
        ("sft", {"image": "images"}, 16, "all", False, False, "trainable vision parameters"),
        ("sft", {"image": "images"}, 16, "language", False, False, None),
        ("sft", None, 0, "all", False, False, "trainable vision parameters"),
        ("sft", None, 0, "all", False, True, None),
        ("policy_loss", {"image": "images"}, 16, "language", True, False, None),
        ("policy_loss", None, 0, "all", False, True, None),
        ("policy_loss", None, 0, "all", False, False, "vision tower and projection frozen"),
        ("policy_loss", {"image": "images"}, 0, "all", False, True, None),
        ("custom_loss", {"image": "images"}, 0, "all", False, False, "vision tower and projection frozen"),
        ("policy_loss", None, 16, "all", True, True, "merged language LoRA"),
        ("policy_loss", None, 16, "language", False, True, "merged language LoRA"),
    ],
)
def test_minimax_runtime_checks_training_mode_and_trainable_vision(
    minimax_runtime, loss_type, multimodal_keys, lora_rank, lora_scope, merge_mode, frozen_vision, error
):
    provider, args = minimax_runtime
    provider.freeze_vision_model = provider.freeze_vision_projection = frozen_vision
    args.loss_type = loss_type
    args.colocate = loss_type != "sft"
    args.multimodal_keys = multimodal_keys
    args.overlap_grad_reduce = True
    args.lora_rank = lora_rank
    args.lora_scope = lora_scope
    args.lora_merge_mode = merge_mode
    args.context_parallel_size = 1
    if error is None:
        MiniMaxM31ModelProvider.configure_runtime(provider, args)
    else:
        with pytest.raises(ValueError, match=error):
            MiniMaxM31ModelProvider.configure_runtime(provider, args)


def test_minimax_offline_sft_needs_colocation_only_for_predict(minimax_runtime):
    provider, args = minimax_runtime
    args.loss_type = "sft"
    args.colocate = False
    MiniMaxM31ModelProvider.configure_runtime(provider, args)
    args.sft_predict_interval = 10
    with pytest.raises(ValueError, match="--colocate"):
        MiniMaxM31ModelProvider.configure_runtime(provider, args)
    args.colocate = True
    MiniMaxM31ModelProvider.configure_runtime(provider, args)


@pytest.mark.parametrize("lora_rank", [0, 16])
def test_minimax_policy_requires_colocation_only_for_synchronous_weight_sync(minimax_runtime, lora_rank):
    provider, args = minimax_runtime
    args.context_parallel_size = 1
    args.loss_type = "policy_loss"
    args.lora_rank = lora_rank
    args.lora_merge_mode = lora_rank > 0
    args.colocate = False
    with pytest.raises(ValueError, match="--colocate"):
        MiniMaxM31ModelProvider.configure_runtime(provider, args)
    args.fully_async = True
    MiniMaxM31ModelProvider.configure_runtime(provider, args)


@pytest.mark.parametrize("lora_rank", [0, 16])
def test_minimax_image_custom_loss_sets_up_packed_cp(minimax_runtime, lora_rank):
    provider, args = minimax_runtime
    args.lora_rank = lora_rank
    args.lora_merge_mode = lora_rank > 0
    MiniMaxM31ModelProvider.configure_runtime(provider, args)
    assert args.multimodal_input_key_map["image_grid_thw"] == "grid_thws"
    assert args.global_packed_thd_cp
    assert args.uses_unsplit_forward


def test_minimax_policy_rejects_incompatible_model_settings(minimax_runtime):
    provider, args = minimax_runtime
    args.enable_mtp_training = True
    with pytest.raises(ValueError, match="without MTP"):
        MiniMaxM31ModelProvider.configure_runtime(provider, args)
    args.enable_mtp_training = False
    provider.freeze_language_model = True
    with pytest.raises(ValueError, match="language model trainable"):
        MiniMaxM31ModelProvider.configure_runtime(provider, args)
