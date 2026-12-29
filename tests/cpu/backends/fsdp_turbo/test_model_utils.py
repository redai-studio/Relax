# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import (
    _apply_mtp_detach_paths,
    _apply_param_freeze,
    _patch_router_precision,
    _resolved_mtp_estimation_state,
    _resolved_ple_freeze_state,
    _resolved_vision_freeze_state,
    compute_rollout_log_probs,
    grpo_microbatch_loss,
    uses_native_cp,
)


class _Ple(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ple_embedding = torch.nn.Module()
        self.ple_embedding.ngram_embedding = torch.nn.Module()
        self.ple_embedding.ngram_embedding.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.key_proj = torch.nn.Module()
        self.key_proj.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.value_proj = torch.nn.Module()
        self.value_proj.weight = torch.nn.Parameter(torch.zeros(2, 2))


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ple = _Ple()


class _Model(torch.nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList([_Layer() for _ in range(num_layers)])


def _freeze_args(*patterns):
    return Namespace(only_train_params_name_list=None, freeze_params_name_list=list(patterns))


def _force_freeze_lookups(model):
    # The non-VP build calls materialize_ngram_embedding_on_cpu(freeze=True),
    # which force-freezes the table weights regardless of the regexes.
    for name, param in model.named_parameters():
        if name.endswith("ple_embedding.ngram_embedding.weight"):
            param.requires_grad_(False)


def test_resolved_ple_freeze_state_reports_fully_trainable():
    model = _Model()
    assert _resolved_ple_freeze_state(model) == (False, False)


def test_resolved_ple_freeze_state_reports_lookup_only_freeze():
    model = _Model()
    _force_freeze_lookups(model)
    assert _resolved_ple_freeze_state(model) == (True, False)


def test_resolved_ple_freeze_state_reports_fully_frozen():
    model = _Model()
    _apply_param_freeze(model, _freeze_args(r"\.ple\."))
    assert _resolved_ple_freeze_state(model) == (True, True)


def test_resolved_ple_freeze_state_preserves_partial_projection_freeze():
    # The non-VP build freezes the lookup, and a regex freezing only key_proj
    # leaves the projections bucket mixed: collapsing that mix to the
    # trainable side would let the estimator over-count the frozen key
    # weights' backward work, so the state must stay partial (None).
    model = _Model()
    _force_freeze_lookups(model)
    _apply_param_freeze(model, _freeze_args(r"\.ple\.key_proj\.weight$"))
    assert _resolved_ple_freeze_state(model) == (True, None)


def test_resolved_ple_freeze_state_preserves_partial_lookup_freeze():
    # Per-layer mixes must not collapse either: one frozen lookup and one
    # trainable lookup price differently in every layer's forward.
    model = _Model(num_layers=2)
    lookup = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight
    lookup.requires_grad_(False)
    assert _resolved_ple_freeze_state(model) == (None, False)


def test_resolved_ple_freeze_state_returns_none_without_ple():
    assert _resolved_ple_freeze_state(torch.nn.Module()) is None


class _MtpModel(torch.nn.Module):
    def __init__(self, text_cfg):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(**text_cfg))


def test_resolved_mtp_estimation_state_reads_built_detach_config():
    # fsdp_turbo forwards turbo_config.model.mtp_detach_* onto the built text
    # config; the estimator recipe must report the detach the model applies.
    model = _MtpModel({"mtp_num_layers": 1, "mtp_detach_embedding": True, "mtp_detach_lm_head": True})
    assert _resolved_mtp_estimation_state(model, sft_mode=True, mtp_loss_scaling=0.2) == {
        "enable_mtp_training": True,
        "mtp_num_layers": 1,
        "mtp_detach_paths": ("embedding", "lm-head"),
    }


def test_resolved_mtp_estimation_state_defaults_without_detach_flags():
    model = _MtpModel({"mtp_num_layers": 1})
    assert _resolved_mtp_estimation_state(model, sft_mode=True, mtp_loss_scaling=0.2) == {
        "enable_mtp_training": True,
        "mtp_num_layers": 1,
        "mtp_detach_paths": (),
    }


def test_resolved_mtp_estimation_state_counts_only_packed_rl_with_labels():
    model = _MtpModel({"mtp_num_layers": 1, "mtp_detach_lm_head": True})
    assert _resolved_mtp_estimation_state(model, sft_mode=False, mtp_loss_scaling=0.2, packed_rl=True) == {
        "enable_mtp_training": True,
        "mtp_num_layers": 1,
        "mtp_detach_paths": ("lm-head",),
    }
    assert _resolved_mtp_estimation_state(model, sft_mode=False, mtp_loss_scaling=0.2) == {
        "enable_mtp_training": False,
        "mtp_num_layers": 0,
        "mtp_detach_paths": ("lm-head",),
    }


def test_apply_mtp_detach_paths_forces_megatron_default_in_rl():
    # Megatron trains the MTP draft head detached by default; an RL build that leaves
    # the paths attached silently mixes the MTP loss's gradient into the policy gradient.
    text_cfg = SimpleNamespace()
    turbo_config = SimpleNamespace(model=SimpleNamespace())
    _apply_mtp_detach_paths(text_cfg, turbo_config, sft_mode=False)
    flags = (text_cfg.mtp_detach_embedding, text_cfg.mtp_detach_backbone, text_cfg.mtp_detach_lm_head)
    assert flags == (True, True, True)


def test_apply_mtp_detach_paths_explicit_flags_override_rl_default():
    text_cfg = SimpleNamespace()
    turbo_config = SimpleNamespace(model=SimpleNamespace(mtp_detach_backbone=False))
    _apply_mtp_detach_paths(text_cfg, turbo_config, sft_mode=False)
    assert text_cfg.mtp_detach_backbone is False
    assert text_cfg.mtp_detach_embedding is True
    assert text_cfg.mtp_detach_lm_head is True


def test_apply_mtp_detach_paths_sft_keeps_model_default():
    text_cfg = SimpleNamespace()
    turbo_config = SimpleNamespace(model=SimpleNamespace())
    _apply_mtp_detach_paths(text_cfg, turbo_config, sft_mode=True)
    assert getattr(text_cfg, "mtp_detach_embedding", False) is False
    assert getattr(text_cfg, "mtp_detach_backbone", False) is False
    assert getattr(text_cfg, "mtp_detach_lm_head", False) is False


def test_patch_router_precision_follows_env_switch(monkeypatch):
    # The env stays the off switch in every training mode (RL included): enabled, the real
    # patcher runs and a router-less model raises, proving the patch path executes;
    # disabled, the build skips the patch. The resolver takes no mode input on purpose —
    # SFT, RL and routing-replay builds share one router precision.
    monkeypatch.setenv("RELAX_SFT_ROUTER_FP32", "1")
    with pytest.raises(RuntimeError, match="no Qwen4ExpTextTopKRouter"):
        _patch_router_precision(torch.nn.Module())
    monkeypatch.setenv("RELAX_SFT_ROUTER_FP32", "0")
    assert _patch_router_precision(torch.nn.Module()) == 0


class _VisualTree(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = torch.nn.Module()
        self.patch_embed.proj = torch.nn.Module()
        self.patch_embed.proj.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.pos_embed = torch.nn.Module()
        self.pos_embed.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.blocks = torch.nn.ModuleList()
        for _ in range(2):
            block = torch.nn.Module()
            block.attn = torch.nn.Module()
            block.attn.qkv = torch.nn.Module()
            block.attn.qkv.weight = torch.nn.Parameter(torch.zeros(2, 2))
            self.blocks.append(block)
        self.merger = torch.nn.Module()
        self.merger.linear_fc1 = torch.nn.Module()
        self.merger.linear_fc1.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.deepstack_merger_list = torch.nn.ModuleList()
        deepstack = torch.nn.Module()
        deepstack.linear_fc1 = torch.nn.Module()
        deepstack.linear_fc1.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.deepstack_merger_list.append(deepstack)


class _VisionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = _VisualTree()


def test_resolved_vision_freeze_state_blocks_only_freeze_is_partial_tower():
    # Freezing only the blocks leaves the upstream patch/position embeddings
    # trainable: backward must still flow through the frozen blocks, so the
    # tower scope is partial and the estimator must refuse rather than score
    # the whole tower as forward-only.
    model = _VisionModel()
    _apply_param_freeze(model, _freeze_args(r"^model\.visual\.blocks\."))
    assert _resolved_vision_freeze_state(model) == (None, False)


def test_resolved_vision_freeze_state_whole_tower_frozen_merger_trainable():
    # Freezing the tower while keeping the merger (and its deepstack copies)
    # trainable resolves to the whole-scope pair #1059's independent
    # accounting scores.
    model = _VisionModel()
    _apply_param_freeze(model, _freeze_args(r"^model\.visual\.(?!(?:merger|deepstack_merger_list)\.)"))
    assert _resolved_vision_freeze_state(model) == (True, False)


def test_resolved_vision_freeze_state_merger_only_freeze():
    # Freezing the merger (and its deepstack copies) while training the tower
    # resolves to the opposite whole-scope pair.
    model = _VisionModel()
    _apply_param_freeze(model, _freeze_args(r"^model\.visual\.(?:merger|deepstack_merger_list)\."))
    assert _resolved_vision_freeze_state(model) == (False, True)


def test_models_with_native_cp() -> None:
    assert uses_native_cp(SimpleNamespace(model_type="kimi_k31_pro"))
    assert uses_native_cp(SimpleNamespace(text_config=SimpleNamespace(model_type="qwen4_exp")))
    assert not uses_native_cp(SimpleNamespace(model_type="deepseek_v4"))


class _RecordingModel(torch.nn.Module):
    def __init__(self, vocab=16):
        super().__init__()
        self.forward_calls: list[dict] = []
        self.vocab = vocab

    def forward(self, input_ids, attention_mask, **kwargs):
        self.forward_calls.append(kwargs)
        return SimpleNamespace(logits=torch.randn(input_ids.shape[0], input_ids.shape[1], self.vocab))


def test_padded_recompute_forwards_multimodal_payloads():
    # The padded (non-packing) log-prob recompute must forward the collated
    # vision inputs alongside the token ids: dropping them would train the
    # visual tower on bare image placeholder tokens without any error.
    model = _RecordingModel()
    rollout_data = {
        "tokens": [torch.tensor([5, 6, 7, 8]), torch.tensor([5, 6, 7])],
        "total_lengths": [4, 3],
        "response_lengths": [2, 2],
        "multimodal_train_inputs": [
            {"pixel_values": torch.ones(2, 3), "image_grid_thw": torch.tensor([[1, 2, 2]])},
            None,
        ],
    }

    log_probs = compute_rollout_log_probs(model, rollout_data, [[0, 1]], torch.device("cpu"))

    assert [tuple(lp.shape) for lp in log_probs] == [(2,), (2,)]
    (kwargs,) = model.forward_calls
    assert torch.equal(kwargs["pixel_values"], torch.ones(2, 3))
    assert torch.equal(kwargs["image_grid_thw"], torch.tensor([[1, 2, 2]]))
    assert kwargs["use_cache"] is False


def test_padded_grpo_loss_forwards_multimodal_payloads(monkeypatch):
    # Same contract on the loss forward: the padded (non-packing) GRPO loss
    # must forward the collated vision inputs alongside the token ids, or the
    # visual tower trains on bare image placeholder tokens without any error.
    from relax.backends.fsdp_turbo import model_utils

    # This host has no working Inductor toolchain; run the shared clipped
    # surrogate in its eager form (same object the NPU branch uses).
    monkeypatch.setattr(model_utils, "compute_policy_loss", model_utils.compute_policy_loss._torchdynamo_orig_callable)
    model = _RecordingModel()
    rollout_data = {
        "tokens": [torch.tensor([5, 6, 7, 8]), torch.tensor([5, 6, 7])],
        "total_lengths": [4, 3],
        "response_lengths": [2, 2],
        "loss_masks": [torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])],
        "advantages": [torch.tensor(0.3), torch.tensor(-0.2)],
        "log_probs": [torch.tensor([-0.5, -0.7]), torch.tensor([-0.4])],
        "multimodal_train_inputs": [
            {"pixel_values": torch.ones(2, 3), "image_grid_thw": torch.tensor([[1, 2, 2]])},
            None,
        ],
    }
    args = SimpleNamespace(
        use_rollout_logprobs=False,
        rollout_temperature=1.0,
        eps_clip=0.2,
        eps_clip_high=None,
        eps_clip_c=None,
        advantage_estimator="grpo",
        calculate_per_token_loss=False,
        get_mismatch_metrics=False,
    )

    loss, metrics = grpo_microbatch_loss(model, args, rollout_data, [0, 1], torch.device("cpu"))

    assert torch.isfinite(loss)
    assert metrics["pg_loss"] == loss.item()
    (kwargs,) = model.forward_calls
    assert torch.equal(kwargs["pixel_values"], torch.ones(2, 3))
    assert torch.equal(kwargs["image_grid_thw"], torch.tensor([[1, 2, 2]]))


@pytest.mark.parametrize("fp32", [False, True])
def test_qwen4_exp_restore_rotary_buffers(monkeypatch, fp32):
    cfg = pytest.importorskip("transformers.models.qwen4_exp.configuration_qwen4_exp")
    hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    states = pytest.importorskip("fsdp_turbo.distributed.parallel_state")
    from relax.backends.fsdp_turbo import data_parallel, model_utils

    monkeypatch.setattr(states, "get_parallel_state", lambda: None)
    monkeypatch.setattr(data_parallel, "vision_tensor_parallel_group", lambda state: None)
    monkeypatch.setattr(model_utils, "Envs", SimpleNamespace(RELAX_SFT_ROPE_FP32=fp32))
    config = cfg.Qwen4ExpTextConfig(
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}
    )
    reference = hf.Qwen4ExpTextRotaryEmbedding(config)
    with torch.device("meta"):
        rotary = hf.Qwen4ExpTextRotaryEmbedding(config).bfloat16()
    rotary.to_empty(device="cpu")
    for buffer in rotary.buffers():
        buffer.fill_(float("nan"))

    model_utils._restore_qwen4_exp_nonpersistent_buffers(rotary, "cpu")
    dtype = torch.float32 if fp32 else torch.bfloat16
    for name in ("inv_freq", "original_inv_freq"):
        torch.testing.assert_close(getattr(rotary, name), getattr(reference, name).to(dtype), rtol=0, atol=0)


def test_qwen4_exp_restored_vision_frame_outputs(monkeypatch):
    cfg = pytest.importorskip("transformers.models.qwen4_exp.configuration_qwen4_exp")
    hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    states = pytest.importorskip("fsdp_turbo.distributed.parallel_state")
    from relax.backends.fsdp_turbo import data_parallel, model_utils
    from relax.backends.fsdp_turbo.performance_ops.vision import install_vision_adapters

    monkeypatch.setattr(states, "get_parallel_state", lambda: None)
    monkeypatch.setattr(data_parallel, "vision_tensor_parallel_group", lambda state: None)
    config = cfg.Qwen4ExpVisionConfig(
        depth=1,
        num_heads=2,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=24,
        num_position_embeddings=16,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=2,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    config._attn_implementation = "eager"
    visual = hf.Qwen4ExpVisionModel(config).eval()
    model_utils._restore_qwen4_exp_nonpersistent_buffers(visual, "cpu")
    frames = [[1, 2, 2], [1, 2, 2]]
    pixels, grid = torch.randn(8, 12), torch.tensor(frames)
    expected = visual(pixels, grid)
    backbone = SimpleNamespace(
        visual=visual, forward=lambda: None, get_image_features=lambda: None, get_input_embeddings=torch.nn.Identity
    )
    install_vision_adapters(SimpleNamespace(model=backbone), chunk_size=4, balance=True)
    actual = visual(pixels, grid, _relax_vision_grid=frames)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
