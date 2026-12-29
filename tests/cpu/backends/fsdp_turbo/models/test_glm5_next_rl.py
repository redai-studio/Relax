# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for GLM-5.3-Flash multimodal GRPO (RL) on FSDPTurbo."""

from __future__ import annotations

import importlib
import json
import sys
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from relax.backends.fsdp_turbo.model_utils import compute_rollout_log_probs, grpo_microbatch_loss
from relax.backends.fsdp_turbo.models.glm5_next import (
    build_glm5_next_weight_exporter,
    describe_glm5_next_export,
    is_glm5_next_fp32_sync_param,
    load_glm5_next_shards,
    resolve_glm5_ce_chunk_rows,
    resolve_glm5_split_sizes,
)
from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, set_sft_model_options
from relax.utils.types import Sample


def _load_weight_update_module():
    stubs = [
        "sglang",
        "sglang.srt",
        "sglang.srt.utils",
        "sglang.srt.utils.patch_torch",
        "sglang.srt.weight_sync",
        "sglang.srt.weight_sync.tensor_bucket",
    ]
    if importlib.util.find_spec("ray") is None:
        stubs.extend(["ray", "ray.actor"])
    saved = {name: sys.modules.get(name) for name in stubs}
    for name in stubs:
        sys.modules[name] = MagicMock()
    loaded = ["relax.backends.fsdp_turbo.weight_update", "relax.backends.megatron.sglang"]
    saved_loaded = {name: sys.modules.get(name) for name in loaded}
    try:
        return importlib.import_module("relax.backends.fsdp_turbo.weight_update")
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        for name, orig in saved_loaded.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def _build_asymmetric_glm5_model() -> nn.Module:
    """Tiny Glm5Next with asymmetric KDA Q/K/V (4/4/6), mHC, MoE, visual, and
    router bias buffer."""
    model = nn.Module()
    model.config = SimpleNamespace(model_type="glm5_next")
    model.lm_head = nn.Linear(4, 6, bias=False)
    model.model = nn.Module()
    model.model.visual = nn.Module()
    model.model.visual.patch_embed = nn.Linear(4, 4, bias=False)
    model.model.visual.patch_embed.weight.requires_grad_(False)
    model.model.language_model = nn.Module()
    layers = nn.ModuleList()

    # Layer 0: KDA linear attention (q=4, k=4, v=6 -> total 14) + dense MLP
    layer0 = nn.Module()
    layer0.attn_hc = nn.Module()
    layer0.attn_hc.register_parameter("base", nn.Parameter(torch.empty(4)))
    layer0.attn_hc.register_parameter("fn", nn.Parameter(torch.empty(4)))
    layer0.attn_hc.register_parameter("scale", nn.Parameter(torch.empty(())))
    layer0.self_attn = nn.Module()
    layer0.self_attn.key_dim = 4
    layer0.self_attn.value_dim = 6
    layer0.self_attn.qkv_proj = nn.Linear(4, 14, bias=False)
    layer0.self_attn.conv1d = nn.Conv1d(14, 14, kernel_size=2, groups=14, bias=False)
    layer0.self_attn.forget_gate = nn.Module()
    layer0.self_attn.forget_gate.register_parameter("A_log", nn.Parameter(torch.empty(2)))
    layer0.self_attn.forget_gate.register_parameter("dt_bias", nn.Parameter(torch.empty(2)))
    layer0.self_attn.forget_gate.f_a_proj = nn.Linear(4, 2, bias=False)
    layer0.self_attn.forget_gate.f_b_proj = nn.Linear(2, 4, bias=False)
    layer0.mlp = nn.Module()
    layer0.mlp.gate_up_proj = nn.Linear(4, 6, bias=False)
    layer0.mlp.down_proj = nn.Linear(3, 4, bias=False)
    layers.append(layer0)

    # Layer 1: DSA/MLA + MoE layer with q_a_proj/q_b_proj/kv_a_proj_with_mqa, shared experts,
    # router bias buffer, and 2 routed experts
    layer1 = nn.Module()
    layer1.ffn_hc = nn.Module()
    layer1.ffn_hc.register_parameter("base", nn.Parameter(torch.empty(4)))
    layer1.ffn_hc.register_parameter("fn", nn.Parameter(torch.empty(4)))
    layer1.ffn_hc.register_parameter("scale", nn.Parameter(torch.empty(3)))
    layer1.self_attn = nn.Module()
    layer1.self_attn.q_a_proj = nn.Linear(4, 3, bias=False)
    layer1.self_attn.q_b_proj = nn.Linear(3, 8, bias=False)
    layer1.self_attn.kv_a_proj_with_mqa = nn.Linear(4, 2, bias=False)
    layer1.self_attn.indexer = nn.Module()
    layer1.self_attn.indexer.register_parameter("index_kpool_compress_ape", nn.Parameter(torch.empty(4)))
    layer1.mlp = nn.Module()
    layer1.mlp.gate = nn.Module()
    layer1.mlp.gate.register_parameter("weight", nn.Parameter(torch.empty(2, 4)))
    layer1.mlp.gate.register_buffer("e_score_correction_bias", torch.empty(2))
    layer1.mlp.shared_experts = nn.Module()
    layer1.mlp.shared_experts.gate_up_proj = nn.Linear(4, 6, bias=False)
    layer1.mlp.shared_experts.down_proj = nn.Linear(3, 4, bias=False)
    layer1.mlp.experts = nn.Module()
    layer1.mlp.experts.register_parameter("gate_up_proj", nn.Parameter(torch.empty(2, 6, 4)))
    layer1.mlp.experts.register_parameter("down_proj", nn.Parameter(torch.empty(2, 4, 3)))
    layers.append(layer1)

    model.model.language_model.layers = layers
    return model


def _sample_unfused_hf_weights() -> dict[str, torch.Tensor]:
    p0 = "model.language_model.layers.0."
    p1 = "model.language_model.layers.1."
    return {
        "lm_head.weight": torch.arange(24, dtype=torch.bfloat16).reshape(6, 4),
        "model.visual.patch_embed.weight": torch.arange(16, dtype=torch.bfloat16).reshape(4, 4),
        p0 + "hc_attn_base": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
        p0 + "hc_attn_fn": torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=torch.bfloat16),
        p0 + "hc_attn_scale": torch.tensor(0.5, dtype=torch.float32),
        p0 + "self_attn.q_proj.weight": torch.full((4, 4), 1.0, dtype=torch.bfloat16),
        p0 + "self_attn.k_proj.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
        p0 + "self_attn.v_proj.weight": torch.full((6, 4), 3.0, dtype=torch.bfloat16),
        p0 + "self_attn.q_conv1d.weight": torch.full((4, 1, 2), 4.0, dtype=torch.bfloat16),
        p0 + "self_attn.k_conv1d.weight": torch.full((4, 1, 2), 5.0, dtype=torch.bfloat16),
        p0 + "self_attn.v_conv1d.weight": torch.full((6, 1, 2), 6.0, dtype=torch.bfloat16),
        p0 + "self_attn.A_log": torch.tensor([-1.125, -2.375], dtype=torch.float32),
        p0 + "self_attn.dt_bias": torch.tensor([0.125, -0.625], dtype=torch.float32),
        p0 + "self_attn.f_a_proj.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
        p0 + "self_attn.f_b_proj.weight": torch.arange(8, dtype=torch.bfloat16).reshape(4, 2),
        p0 + "mlp.gate_proj.weight": torch.full((3, 4), 7.0, dtype=torch.bfloat16),
        p0 + "mlp.up_proj.weight": torch.full((3, 4), 8.0, dtype=torch.bfloat16),
        p0 + "mlp.down_proj.weight": torch.arange(12, dtype=torch.bfloat16).reshape(4, 3),
        p1 + "hc_ffn_base": torch.tensor([9.0, 10.0, 11.0, 12.0], dtype=torch.float32),
        p1 + "hc_ffn_fn": torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.bfloat16),
        p1 + "hc_ffn_scale": torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32),
        p1 + "self_attn.q_a_proj.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        p1 + "self_attn.q_b_proj.weight": torch.arange(24, dtype=torch.bfloat16).reshape(8, 3),
        p1 + "self_attn.kv_a_proj_with_mqa.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
        p1 + "self_attn.indexer.index_kpool_compress_ape": torch.tensor([1.5, 2.5, 3.5, 4.5], dtype=torch.bfloat16),
        p1 + "mlp.gate.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
        p1 + "mlp.gate.e_score_correction_bias": torch.tensor([0.25, -0.25], dtype=torch.float32),
        p1 + "mlp.shared_experts.gate_proj.weight": torch.full((3, 4), 13.0, dtype=torch.bfloat16),
        p1 + "mlp.shared_experts.up_proj.weight": torch.full((3, 4), 14.0, dtype=torch.bfloat16),
        p1 + "mlp.shared_experts.down_proj.weight": torch.arange(12, dtype=torch.bfloat16).reshape(4, 3),
        p1 + "mlp.experts.0.gate_proj.weight": torch.full((3, 4), 20.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.0.up_proj.weight": torch.full((3, 4), 21.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.0.down_proj.weight": torch.full((4, 3), 22.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.gate_proj.weight": torch.full((3, 4), 30.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.up_proj.weight": torch.full((3, 4), 31.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.down_proj.weight": torch.full((4, 3), 32.0, dtype=torch.bfloat16),
    }


def test_glm5_next_weight_export_roundtrip_unfused_and_asymmetric_qkv(tmp_path: Path) -> None:
    model = _build_asymmetric_glm5_model()
    hf_weights = _sample_unfused_hf_weights()
    ckpt = tmp_path / "hf_unfused"
    ckpt.mkdir()
    save_file(hf_weights, ckpt / "model.safetensors")
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(hf_weights, "model.safetensors")})
    )
    load_glm5_next_shards(model, str(ckpt))

    # Wrap in an FSDPTurbo-like outer module ("model." prefix) and stream via _iter_weight_chunks.
    wu = _load_weight_update_module()
    wrapper = nn.Module()
    wrapper.model = model
    args = SimpleNamespace(train_backend="fsdp_turbo", qwen_ple_skip_frozen_sync=False, sglang_dtype="bfloat16")
    updater = wu.FSDPTurboUpdateWeight(args, wrapper)
    exporter = build_glm5_next_weight_exporter(wrapper)

    # Use a tight chunk budget (64 bytes) so chunks split frequently, and verify
    # q_a_proj + kv_a_proj_with_mqa STILL land atomically in the exact same chunk
    # (required by SGLang Glm5Next fuse_qkv_a_proj chunk-local cached_a_proj).
    exported: dict[str, torch.Tensor] = {}
    chunks_seen: list[list[str]] = []
    for chunk in wu._iter_weight_chunks(
        updater._named_weights,
        buffer_size_bytes=64,
        device=torch.device("cpu"),
        target_dtype=torch.bfloat16,
        skip_frozen=False,
        skip_experts=True,
        weight_converter=exporter,
        preserve_fp32_predicate=is_glm5_next_fp32_sync_param,
    ):
        chunks_seen.append([name for name, _ in chunk])
        for name, tensor in chunk:
            assert name not in exported, f"Duplicate exported key: {name}"
            exported[name] = tensor

    assert len(chunks_seen) > 3
    q_a_key = "model.language_model.layers.1.self_attn.q_a_proj.weight"
    kv_a_key = "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa.weight"
    pair_chunks = [names for names in chunks_seen if q_a_key in names or kv_a_key in names]
    assert len(pair_chunks) == 1 and q_a_key in pair_chunks[0] and kv_a_key in pair_chunks[0]

    assert set(exported.keys()) == set(hf_weights.keys())
    for key, expected in hf_weights.items():
        actual = exported[key]
        assert actual.dtype == expected.dtype, f"dtype mismatch for {key}: {actual.dtype} vs {expected.dtype}"
        torch.testing.assert_close(actual, expected)

    # Round 2 with skip_frozen=True skips frozen visual weights while STILL syncing
    # trainable weights AND syncable MoE router bias buffers (e_score_correction_bias).
    exported_round2: dict[str, torch.Tensor] = {}
    for chunk in wu._iter_weight_chunks(
        updater._named_weights,
        buffer_size_bytes=1024 * 1024,
        device=torch.device("cpu"),
        target_dtype=torch.bfloat16,
        skip_frozen=True,
        skip_experts=True,
        weight_converter=build_glm5_next_weight_exporter(wrapper),
        preserve_fp32_predicate=is_glm5_next_fp32_sync_param,
    ):
        for name, tensor in chunk:
            exported_round2[name] = tensor

    assert "model.visual.patch_embed.weight" not in exported_round2
    assert "model.language_model.layers.1.mlp.gate.e_score_correction_bias" in exported_round2
    assert "model.language_model.layers.0.self_attn.v_proj.weight" in exported_round2
    assert exported_round2["model.language_model.layers.0.self_attn.v_proj.weight"].shape == (6, 4)


class _TinyGlm5MultimodalRLStub(nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="glm5_next",
            image_token_id=9,
            text_config=SimpleNamespace(eos_token_id=15),
        )
        self.model = nn.Module()
        self.model.visual = nn.Linear(4, hidden, bias=False).to(dtype=torch.bfloat16)
        self.model.visual.weight.requires_grad_(False)
        self.model.visual.eval()
        self.embed = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        set_sft_model_options(
            self,
            SFTModelOptions(
                enable_hf_checkpointing=False,
                frozen_visual_eval=True,
                megatron_weight_decay=True,
                use_supervised_projection=True,
                ce_chunk_rows=2,
                visual_dtype=torch.bfloat16,
                force_micro_batch_size_in_rl=True,
            ),
        )
        self.forbid_mm_token_type_ids = True
        self.seen_calls: list[dict] = []
        self.head_input_shapes: list[tuple[int, ...]] = []
        self.lm_head.register_forward_hook(lambda _m, inp, _out: self.head_input_shapes.append(tuple(inp[0].shape)))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        **kwargs,
    ):
        if self.forbid_mm_token_type_ids:
            assert "mm_token_type_ids" not in kwargs, "glm5_next must not receive mm_token_type_ids"
        self.seen_calls.append(
            {
                "input_shape": tuple(input_ids.shape),
                "pixel_dtype": None if pixel_values is None else pixel_values.dtype,
                "image_grid_thw": image_grid_thw,
                "visual_training": self.model.visual.training,
            }
        )
        hidden = self.embed(input_ids)
        if pixel_values is not None:
            if pixel_values.dtype != self.model.visual.weight.dtype:
                pixel_values = pixel_values.to(dtype=self.model.visual.weight.dtype)
            vis = self.model.visual(pixel_values).float().mean(dim=0, keepdim=True).unsqueeze(0)
            hidden = hidden + vis
        return SimpleNamespace(logits=self.lm_head(hidden))


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_glm5_next_multimodal_grpo_log_probs_loss_parity_and_visual_eval(temperature: float) -> None:
    torch.manual_seed(123)
    stub = _TinyGlm5MultimodalRLStub()

    class _TurboWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.model = inner

        def forward(self, *args, **kwargs):
            return self.model(*args, **kwargs)

    wrapped = _TurboWrapper(stub)
    # Keep frozen visual in eval mode before RL recompute + train.
    wrapped.train()
    stub.model.visual.eval()

    cpu = torch.device("cpu")
    # Sample 0: prompt len 3, response len 3 (total 6)
    # Sample 1: prompt len 2, response len 4 (total 6)
    tokens = [
        torch.tensor([1, 9, 2, 3, 4, 5], dtype=torch.long),
        torch.tensor([2, 9, 6, 7, 8, 10], dtype=torch.long),
    ]
    pixels = [
        torch.randn(2, 4, dtype=torch.float32),
        torch.randn(3, 4, dtype=torch.float32),
    ]
    grids = [
        torch.tensor([[1, 2, 2]], dtype=torch.long),
        torch.tensor([[1, 2, 3]], dtype=torch.long),
    ]
    rollout_data = {
        "tokens": tokens,
        "total_lengths": [6, 6],
        "response_lengths": [3, 4],
        "loss_masks": [
            torch.tensor([1.0, 1.0, 1.0]),
            torch.tensor([1.0, 1.0, 0.0, 1.0]),
        ],
        "advantages": [
            torch.tensor([0.5, 0.5, 0.5]),
            torch.tensor([-0.4, -0.4, -0.4, -0.4]),
        ],
        "rollout_log_probs": [
            torch.tensor([-2.5, -2.6, -2.7]),
            torch.tensor([-2.8, -2.9, -3.0, -3.1]),
        ],
        "multimodal_train_inputs": [
            {"pixel_values": pixels[0], "image_grid_thw": grids[0]},
            {"pixel_values": pixels[1], "image_grid_thw": grids[1]},
        ],
    }

    # Reference dense log-probs computed without lm_head hook.
    with torch.no_grad():
        input_ids = torch.stack(tokens, dim=0)
        cat_pixels = torch.cat(pixels, dim=0).to(dtype=torch.bfloat16)
        dense_logits = stub(
            input_ids=input_ids, pixel_values=cat_pixels, image_grid_thw=torch.cat(grids, dim=0)
        ).logits
        dense_logp = torch.log_softmax(dense_logits[:, :-1].float() / temperature, dim=-1)
        dense_gathered = dense_logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        ref_lps = [dense_gathered[0, 2:5], dense_gathered[1, 1:5]]

    stub.seen_calls.clear()
    stub.head_input_shapes.clear()

    recomputed = compute_rollout_log_probs(
        wrapped,
        rollout_data,
        microbatches=[[0, 1]],
        device=cpu,
        temperature=temperature,
    )
    assert len(recomputed) == 2
    torch.testing.assert_close(recomputed[0], ref_lps[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(recomputed[1], ref_lps[1], atol=1e-5, rtol=1e-5)
    # Frozen visual must remain in eval mode even after compute_rollout_log_probs calls model.train()!
    assert stub.model.visual.training is False
    assert stub.seen_calls[-1]["pixel_dtype"] == torch.bfloat16
    expected_grid = torch.cat(grids, dim=0)
    assert torch.equal(stub.seen_calls[-1]["image_grid_thw"], expected_grid)
    # Only 3 + 4 = 7 response positions projected through lm_head (not 2 * 6 = 12).
    assert stub.head_input_shapes[-1] == (1, 7, 6)

    rollout_data["log_probs"] = recomputed
    args = SimpleNamespace(
        use_rollout_logprobs=False,
        use_rollout_entropy=True,
        rollout_temperature=temperature,
        eps_clip=0.2,
        eps_clip_high=0.28,
        eps_clip_c=None,
        advantage_estimator="grpo",
        calculate_per_token_loss=True,
        get_mismatch_metrics=True,
    )
    wrapped.zero_grad()
    loss, metrics = grpo_microbatch_loss(
        wrapped,
        args,
        rollout_data,
        microbatch=[0, 1],
        device=cpu,
        step_sample_count=2.0,
        step_token_count=6.0,
    )
    loss.backward()
    assert stub.lm_head.weight.grad is not None
    assert stub.embed.weight.grad is not None
    assert "train_rollout_prob_abs_max" in metrics
    assert "entropy_loss" in metrics
    assert torch.equal(stub.seen_calls[-1]["image_grid_thw"], expected_grid)
    assert stub.model.visual.training is False

    # Compare gradients and entropy_loss against dense forward without selective lm_head.
    grad_head_selective = stub.lm_head.weight.grad.detach().clone()
    grad_embed_selective = stub.embed.weight.grad.detach().clone()

    set_sft_model_options(stub, SFTModelOptions())
    stub.forbid_mm_token_type_ids = False
    wrapped.zero_grad()
    dense_loss, dense_metrics = grpo_microbatch_loss(
        wrapped,
        args,
        rollout_data,
        microbatch=[0, 1],
        device=cpu,
        step_sample_count=2.0,
        step_token_count=6.0,
    )
    dense_loss.backward()
    torch.testing.assert_close(loss.detach(), dense_loss.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        torch.tensor(metrics["entropy_loss"]),
        torch.tensor(dense_metrics["entropy_loss"]),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(grad_head_selective, stub.lm_head.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grad_embed_selective, stub.embed.weight.grad, atol=1e-5, rtol=1e-5)


def test_convert_samples_to_train_data_allows_multimodal_fsdp_turbo_rl(monkeypatch) -> None:
    if importlib.util.find_spec("ray") is None:
        monkeypatch.setitem(sys.modules, "ray", MagicMock())
        monkeypatch.setitem(sys.modules, "ray.actor", MagicMock())
        monkeypatch.setitem(sys.modules, "ray.util", MagicMock())
        monkeypatch.setitem(sys.modules, "ray.util.placement_group", MagicMock())
    if importlib.util.find_spec("tensordict") is None:
        td_mod = ModuleType("tensordict")
        td_mod.TensorDict = type("TensorDict", (), {})
        td_mod.TensorDictBase = type("TensorDictBase", (), {})
        monkeypatch.setitem(sys.modules, "tensordict", td_mod)
    if importlib.util.find_spec("pybase64") is None:
        import base64

        monkeypatch.setitem(sys.modules, "pybase64", base64)
    from relax.utils.utils import convert_samples_to_train_data

    sample = Sample(
        index=0,
        prompt="what is in the image?",
        tokens=[1, 9, 2, 3, 4],
        response="42",
        response_length=2,
        loss_mask=[1, 1],
        reward=1.0,
        rollout_log_probs=[-0.5, -0.4],
        multimodal_inputs={"image": ["dummy"]},
        multimodal_train_inputs={
            "pixel_values": torch.randn(2, 4),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        },
    )
    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        loss_type="policy_loss",
        custom_convert_samples_to_train_data_path=None,
        advantage_estimator="grpo",
        multimodal_keys={"image": "image"},
        use_opd=False,
        debug_train_only=True,
        rewards_normalization=False,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        use_rollout_logprobs=False,
        get_mismatch_metrics=False,
        custom_reward_post_process_path=None,
        agentic_custom_advantage_path=None,
        reward_key=None,
        n_samples_per_prompt=1,
        use_tis=False,
        observation_fields=[],
        agentic_obs_enabled=False,
        agentic_obs_dir=None,
        use_teacher_logprobs=False,
        use_kl_loss=False,
        kl_coef=0.0,
        advantage_estimator_kwargs={},
        enable_multimodal_train_inputs=True,
    )
    train_data = convert_samples_to_train_data(args, [sample])
    assert len(train_data["multimodal_train_inputs"]) == 1
    assert "pixel_values" in train_data["multimodal_train_inputs"][0]


def test_glm5_rl_chunk_rows_and_microbatch_cap(monkeypatch) -> None:
    assert resolve_glm5_ce_chunk_rows(SimpleNamespace(sft_chunked_logits=False, log_probs_chunk_size=1024)) == 1024
    assert resolve_glm5_ce_chunk_rows(SimpleNamespace(sft_chunked_logits=False, log_probs_chunk_size=-1)) == 4096

    try:
        from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in ("ray", "sglang", "megatron", "fsdp_turbo", "transfer_queue"):
            pytest.skip(f"Real actor import requires optional external runtime dependency: {exc.name}")
        raise

    actor = FSDPTurboTrainRayActor.__new__(FSDPTurboTrainRayActor)
    actor.args = SimpleNamespace(loss_type="policy_loss", micro_batch_size=1)
    actor._sft_options = SFTModelOptions(force_micro_batch_size_in_rl=True)
    actor._rl_train_packing = None
    actor.turbo = SimpleNamespace(
        config=SimpleNamespace(relax_performance=SimpleNamespace(use_packing=False, sft_length_sorted_rounds=False))
    )
    monkeypatch.setattr("torch.distributed.get_world_size", lambda *a, **k: 1)
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda out, obj, **k: out.__setitem__(0, obj),
    )
    monkeypatch.setattr("relax.backends.fsdp_turbo.actor.get_gloo_group", lambda: None)
    # Even with max_tokens=4096, GLM-5.3-Flash honors micro_batch_size=1 so each microbatch stays B=1.
    mbs = actor._aligned_microbatches([512, 512, 512], max_tokens=4096)
    assert mbs == [[0], [1], [2]]


def test_resolve_glm5_split_sizes_unwrapped_and_non_glm_router_bias_fp32() -> None:
    # Unwrapped Glm5Next model (with .lm_head and .model) must not over-unwrap into model.model.
    model = _build_asymmetric_glm5_model()
    model._relax_glm5_split_sizes = {"model.language_model.layers.0.self_attn.conv1d.weight": (4, 4, 6)}
    splits = resolve_glm5_split_sizes(model)
    assert splits["model.language_model.layers.0.self_attn.qkv_proj.weight"] == (4, 4, 6)
    assert splits["model.language_model.layers.0.self_attn.conv1d.weight"] == (4, 4, 6)

    # Non-GLM models syncing .e_score_correction_bias (preserve_fp32_predicate=None) keep FP32.
    wu = _load_weight_update_module()
    params = [
        ("model.model.layers.0.mlp.gate.e_score_correction_bias", torch.ones(4, dtype=torch.float32)),
        ("model.model.layers.0.mlp.gate.weight", torch.ones(4, 4, dtype=torch.float32)),
    ]
    chunks = list(
        wu._iter_weight_chunks(
            lambda: iter(params),
            buffer_size_bytes=1 << 20,
            device=torch.device("cpu"),
            target_dtype=torch.bfloat16,
            preserve_fp32_predicate=None,
        )
    )
    exported = dict(chunks[0])
    assert exported["model.layers.0.mlp.gate.e_score_correction_bias"].dtype == torch.float32
    assert exported["model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16


def _replicated_ep_and_partial_worker(rank: int, world_size: int, init_file: str, mode: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Partial, Shard

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        wu = _load_weight_update_module()

        if mode == "partial":
            mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
            # 1024.0 + 0.25 and -1024.0 + 0.25 lose 0.25 if cast to bf16 before reduction,
            # but preserve exact 0.5 when reduced in FP32 before casting to bf16.
            local = torch.full((4,), 1024.25 if rank == 0 else -1023.75, dtype=torch.float32)
            dt = DTensor.from_local(local, mesh, (Partial(),), shape=(4,), stride=(1,), run_check=False)
            out = wu._materialize_dtensor_for_sync(dt, torch.device("cpu"), torch.bfloat16, cast=True)
            assert out.dtype == torch.bfloat16
            torch.testing.assert_close(out, torch.full((4,), 0.5, dtype=torch.bfloat16))
            return

        # 2x2 (efsdp, ep) mesh: 2 EFS groups ([0,1] and [2,3]), EP=2 (2 experts/rank -> 4 global experts/layer).
        # EFS shards dim 1 across efsdp ranks so every layer requires a cross-group EFS all-gather before slicing.
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("efsdp", "ep"))
        efsdp_rank, ep_rank = rank // 2, rank % 2
        expected_tensors: dict[str, torch.Tensor] = {}

        model = nn.Module()
        layers = nn.ModuleList()
        for layer_idx in range(2):
            lay = nn.Module()
            lay.mlp = nn.Module()
            lay.mlp.experts = nn.Module()

            global_gu = torch.empty((4, 4, 2), dtype=torch.bfloat16)
            global_down = torch.empty((4, 2, 2), dtype=torch.bfloat16)
            for gid in range(4):
                base = float(layer_idx * 100 + gid * 10)
                global_gu[gid, :2, :].fill_(base + 1.0)
                global_gu[gid, 2:, :].fill_(base + 2.0)
                global_down[gid, 0, :].fill_(base + 3.0)
                global_down[gid, 1, :].fill_(base + 4.0)
                expected_tensors[f"layers.{layer_idx}.mlp.experts.{gid}.gate_proj.weight"] = global_gu[gid, :2, :]
                expected_tensors[f"layers.{layer_idx}.mlp.experts.{gid}.up_proj.weight"] = global_gu[gid, 2:, :]
                expected_tensors[f"layers.{layer_idx}.mlp.experts.{gid}.down_proj.weight"] = global_down[gid]

            local_gu = global_gu[
                ep_rank * 2 : (ep_rank + 1) * 2, efsdp_rank * 2 : (efsdp_rank + 1) * 2, :
            ].contiguous()
            local_down = global_down[ep_rank * 2 : (ep_rank + 1) * 2, efsdp_rank : efsdp_rank + 1, :].contiguous()
            dt_gu = DTensor.from_local(
                local_gu, mesh, (Shard(1), Shard(0)), shape=(4, 4, 2), stride=(8, 2, 1), run_check=False
            )
            dt_down = DTensor.from_local(
                local_down, mesh, (Shard(1), Shard(0)), shape=(4, 2, 2), stride=(4, 2, 1), run_check=False
            )
            lay.mlp.experts.register_parameter("gate_up_proj", nn.Parameter(dt_gu))
            lay.mlp.experts.register_parameter("down_proj", nn.Parameter(dt_down))
            layers.append(lay)
        model.layers = layers

        args = SimpleNamespace(
            train_backend="fsdp_turbo",
            qwen_ple_skip_frozen_sync=False,
            sglang_dtype="bf16",
            sglang_enable_weights_cpu_backup=True,
        )
        upd = wu.FSDPTurboUpdateWeight(args, model)
        group0 = dist.new_group(ranks=[0, 1])
        group1 = dist.new_group(ranks=[2, 3])
        my_group = group0 if efsdp_rank == 0 else group1
        upd._ipc_gather_group = None if (mode == "mixed_uncovered" and efsdp_rank == 0) else my_group
        upd._ipc_gather_src = 0 if efsdp_rank == 0 else 2
        upd._ipc_same_node = True
        upd._expert_sync_replicated_ep = True
        wu.get_gloo_group = lambda: dist.group.WORLD

        captured_by_owner: dict[str, torch.Tensor] = {}
        prepare_calls = [0]

        def _fake_prepare(chunk_items, _device, *, replicated=False, replicated_src_slot=None, **_k):
            prepare_calls[0] += 1
            assert replicated is True
            if ep_rank == replicated_src_slot:
                for item_name, tensor in chunk_items:
                    captured_by_owner[item_name] = tensor.detach().cpu().clone()
            return [["pkt"]], [{"keep": True}]

        upd._prepare_chunk_for_engine = _fake_prepare
        upd._submit_chunk_to_engine = lambda pkts: ["ref"] if pkts else []
        if mode == "mixed_submit_fail":
            # Only group0's rank 0 fails on its first submitted chunk; group1 stays healthy across both layers.
            upd._wait_chunk_refs = lambda _refs: "engine submit failed" if rank == 0 else None
        else:
            upd._wait_chunk_refs = lambda _refs: None

        if mode == "mixed_copy_fail":
            # Force host-copy failure on group0's rank 1 only; group1 remains healthy and keeps EFS-gathering.
            orig_mat = wu._materialize_dtensor_for_sync

            def _fake_mat(*a, **k):
                t = orig_mat(*a, **k)
                if rank == 1:
                    return SimpleNamespace(
                        device=SimpleNamespace(type="npu"), shape=t.shape, dtype=t.dtype
                    )  # triggers torch.empty(pin_memory=True) / copy_ failure
                return t

            wu._materialize_dtensor_for_sync = _fake_mat

        if mode in ("mixed_submit_fail", "mixed_copy_fail"):
            with pytest.raises(RuntimeError):
                upd._sync_replicated_ep_expert_chunks(torch.device("cpu"), buffer_size_bytes=1 << 20)
            if efsdp_rank == 0:
                # Failing group halted without leaking /dev/shm on later chunks/layers, while still participating
                # in EFS all-gather for the healthy peer group (group1).
                assert prepare_calls[0] == (1 if mode == "mixed_submit_fail" else 0)
            else:
                # Healthy peer group completed all 2 layers * 2 params * 2 EP slots = 8 chunks cleanly.
                assert prepare_calls[0] == 8
        elif mode == "mixed_uncovered":
            n_chunks = upd._sync_replicated_ep_expert_chunks(torch.device("cpu"), buffer_size_bytes=1 << 20)
            if efsdp_rank == 0:
                assert n_chunks == 0 and prepare_calls[0] == 0
            else:
                assert n_chunks == 8 and prepare_calls[0] == 8
        else:
            n_chunks = upd._sync_replicated_ep_expert_chunks(torch.device("cpu"), buffer_size_bytes=1 << 20)
            assert n_chunks == 8
            expected_gids = [ep_rank * 2, ep_rank * 2 + 1]
            expected_names = {
                f"layers.{layer_idx}.mlp.experts.{gid}.{proj}.weight"
                for layer_idx in range(2)
                for gid in expected_gids
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            assert set(captured_by_owner) == expected_names
            for item_name in expected_names:
                torch.testing.assert_close(captured_by_owner[item_name], expected_tensors[item_name])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["partial", "ok", "mixed_uncovered", "mixed_copy_fail", "mixed_submit_fail"])
def test_partial_dtensor_and_replicated_ep_sync_distributed(tmp_path: Path, mode: str) -> None:
    import torch.multiprocessing as mp

    init_file = str(tmp_path / f"gloo_{mode}")
    nprocs = 2 if mode == "partial" else 4
    mp.spawn(_replicated_ep_and_partial_worker, args=(nprocs, init_file, mode), nprocs=nprocs, join=True)


def test_glm5_next_unified_shard_p2p_export_descriptor_and_fp32_preservation(tmp_path: Path) -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import UnifiedFSDPTurboSource

    model = _build_asymmetric_glm5_model()
    hf_weights = _sample_unfused_hf_weights()
    ckpt = tmp_path / "hf_unfused_sp2p"
    ckpt.mkdir()
    save_file(hf_weights, ckpt / "model.safetensors")
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(hf_weights, "model.safetensors")})
    )
    load_glm5_next_shards(model, str(ckpt))

    wrapper = nn.Module()
    wrapper.model = model
    wu = _load_weight_update_module()
    args = SimpleNamespace(train_backend="fsdp_turbo", qwen_ple_skip_frozen_sync=False, sglang_dtype="bfloat16")
    updater = wu.FSDPTurboUpdateWeight(args, wrapper)
    glm5_splits = resolve_glm5_split_sizes(wrapper)

    source = UnifiedFSDPTurboSource(
        wrapper,
        rank=0,
        world_size=1,
        target_dtype=torch.bfloat16,
        export_descriptor=partial(describe_glm5_next_export, split_sizes=glm5_splits),
        preserve_fp32_predicate=is_glm5_next_fp32_sync_param,
        named_params_fn=lambda: [(wu._strip_turbo_param_prefix(rn), p) for rn, p in updater._named_weights()],
    )
    bres = source.build(skip_frozen=False)

    # Asymmetric KDA qkv_proj exports as direct candidates with exact per-part shapes.
    assert bres.candidate_specs["model.language_model.layers.0.self_attn.q_proj.weight"] == {
        "shape": [4, 4],
        "dtype": "torch.bfloat16",
    }
    assert bres.candidate_specs["model.language_model.layers.0.self_attn.v_proj.weight"] == {
        "shape": [6, 4],
        "dtype": "torch.bfloat16",
    }
    # KDA conv1d and 0D hc_attn_scale stay on native fallback (conv1d refreshes _conv_weights_t).
    assert "model.language_model.layers.0.self_attn.conv1d.weight" in bres.rejected_raw_reasons
    assert "model.language_model.layers.0.attn_hc.scale" in bres.rejected_raw_reasons
    # Renamed forget_gate/hc tensors and router bias buffers preserve FP32 wire dtype.
    for fp32_key in (
        "model.language_model.layers.0.self_attn.A_log",
        "model.language_model.layers.0.self_attn.dt_bias",
        "model.language_model.layers.0.hc_attn_base",
        "model.language_model.layers.1.hc_ffn_base",
        "model.language_model.layers.1.hc_ffn_scale",
        "model.language_model.layers.1.mlp.gate.e_score_correction_bias",
    ):
        assert bres.candidate_specs[fp32_key]["dtype"] == "torch.float32", fp32_key
    # MLA q_a_proj and kv_a_proj_with_mqa share one atomic group.
    q_a_key = "model.language_model.layers.1.self_attn.q_a_proj.weight"
    kv_a_key = "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa.weight"
    assert any({q_a_key, kv_a_key} <= group for group in bres.atomic_source_groups.values())
    # Routed 3D fused experts unpack cleanly into per-expert candidate specs.
    assert bres.candidate_specs["model.language_model.layers.1.mlp.experts.0.gate_proj.weight"]["shape"] == [3, 4]
    assert bres.candidate_specs["model.language_model.layers.1.mlp.experts.1.down_proj.weight"]["shape"] == [4, 3]


def test_submit_chunk_failure_releases_only_unsent_serialized_packets(monkeypatch) -> None:
    import base64
    import gc
    import io
    from multiprocessing.reduction import ForkingPickler

    wu = _load_weight_update_module()
    deserialized: list[str] = []

    class _ForkingFileSystemSerializer:
        @staticmethod
        def serialize(obj, output_str: bool = False):
            buf = io.BytesIO()
            ForkingPickler(buf).dump(obj)
            raw = buf.getvalue()
            return base64.b64encode(raw).decode("ascii") if output_str else raw

        @staticmethod
        def deserialize(data):
            raw = base64.b64decode(data) if isinstance(data, str) else data
            obj = ForkingPickler.loads(raw)
            deserialized.append(data)
            return obj

    monkeypatch.setattr(wu, "MultiprocessingSerializer", _ForkingFileSystemSerializer)

    # 3 packets (2 TP slots each) backed by real PyTorch file_system shared storage.
    src_tensors = [torch.full((4,), float(i)) for i in range(3)]
    assert all(not t.is_shared() for t in src_tensors)
    packets = [[wu._serialize_payload({"flattened_tensor": t, "metadata": []}) for _ in range(2)] for t in src_tensors]
    assert all(t.is_shared() for t in src_tensors)

    waited_refs: list[object] = []
    submitted_packets: list[list[str]] = []

    class _FailingEngine:
        class _Remote:
            @staticmethod
            def remote(*, serialized_named_tensors, load_format):
                if len(submitted_packets) == 1:
                    raise RuntimeError("local Ray submit failed before dispatch")
                submitted_packets.append(serialized_named_tensors)
                return f"ref-{len(submitted_packets) - 1}"

        update_weights_from_tensor = _Remote()

    upd = wu.FSDPTurboUpdateWeight.__new__(wu.FSDPTurboUpdateWeight)
    upd._ipc_engine = _FailingEngine()
    upd._wait_chunk_refs = lambda refs: waited_refs.extend(refs) or None

    with pytest.raises(RuntimeError, match="local Ray submit failed"):
        upd._submit_chunk_to_engine(packets)

    # Drop sender's local tensor references so only serialized refcounts can keep segments alive.
    del src_tensors
    gc.collect()

    # Packet 0 was already submitted: wait for its ref and do NOT deserialize it locally.
    assert waited_refs == ["ref-0"]
    assert len(submitted_packets) == 1
    assert all(slot not in deserialized for slot in packets[0])
    # Packets 1 and 2 were never submitted: every slot decoded cleanly once and their shared
    # segments are now unlinked (attempting to re-open must fail).
    assert deserialized == [*packets[1], *packets[2]]
    for unsent_packet in packets[1:]:
        with pytest.raises(RuntimeError, match="unable to open shared memory|No such file"):
            ForkingPickler.loads(base64.b64decode(unsent_packet[0]))

    # Simulated receiver consumes both TP slots of submitted packet 0 and sees exact values;
    # once both slots drop their rebuilt tensors, packet 0's shared segment is unlinked too.
    received_slots = [ForkingPickler.loads(base64.b64decode(slot)) for slot in submitted_packets[0]]
    for slot_data in received_slots:
        torch.testing.assert_close(slot_data["flattened_tensor"], torch.full((4,), 0.0))
    del received_slots, slot_data
    gc.collect()
    with pytest.raises(RuntimeError, match="unable to open shared memory|No such file"):
        ForkingPickler.loads(base64.b64decode(submitted_packets[0][0]))

    # Mid-prepare failure (e.g. ENOSPC on slot 3 of 4) must also release earlier slots' shm segments.
    deserialized.clear()
    ser_calls = [0]
    orig_serialize = _ForkingFileSystemSerializer.serialize

    def _flaky_serialize(obj, output_str: bool = False):
        ser_calls[0] += 1
        if ser_calls[0] == 3:
            raise OSError("No space left on device")
        return orig_serialize(obj, output_str=output_str)

    monkeypatch.setattr(wu.MultiprocessingSerializer, "serialize", staticmethod(_flaky_serialize))
    monkeypatch.setattr(
        wu,
        "FlattenedTensorBucket",
        lambda named_tensors: SimpleNamespace(
            get_flattened_tensor=lambda: named_tensors[0][1],
            get_metadata=lambda: [],
        ),
    )
    monkeypatch.setattr(wu.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(
        wu,
        "raise_if_any_rank_failed",
        lambda err, _group, msg: (_ for _ in ()).throw(RuntimeError(f"{msg}: {err}")) if err else None,
    )
    upd._ipc_gather_group = object()
    upd._ipc_gather_src = 0
    prep_tensor = torch.ones(4)
    assert not prep_tensor.is_shared()
    with pytest.raises(RuntimeError, match="No space left on device"):
        upd._prepare_chunk_for_engine(
            [("layers.0.mlp.experts.0.down_proj.weight", prep_tensor)],
            torch.device("cpu"),
            replicated=True,
            replicated_src_slot=0,
        )
    assert prep_tensor.is_shared()
    assert len(deserialized) == 2
    leaked_probe = deserialized[0]
    del prep_tensor
    gc.collect()
    with pytest.raises(RuntimeError, match="unable to open shared memory|No such file"):
        ForkingPickler.loads(base64.b64decode(leaked_probe))
