# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Strictness decision in ``save_hf_model``.

Bridge under ``strict=True`` refuses every safetensors shard containing a key
the training model never emits, which loses the real tensors sharing those
shards rather than just the absent ones. So strictness is relaxed exactly when
a group the reference declares really will be absent from the export: MTP
layers a model trained without MTP, or a vision tower that could not be copied
in from the reference (FP8, or no safetensors source to copy from). Supplying
the tower leaves nothing missing, so those exports keep strict on.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("megatron.bridge")

import relax.utils.hf_export as hf_export  # noqa: E402
from relax.backends.megatron import model as model_mod  # noqa: E402


class _NullCtx:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _install_fakes(monkeypatch, recorded):
    class _FakeBridge:
        def __init__(self):
            # A safetensors-backed source, as the vision supplement expects to find.
            self.hf_pretrained = SimpleNamespace(
                save_artifacts=lambda *a, **k: None,
                state=SimpleNamespace(
                    source=SimpleNamespace(key_to_filename_map={}, save_generator=lambda *a, **k: None)
                ),
            )

        def save_hf_pretrained(self, model, path, strict):
            recorded["strict"] = strict
            (path / "config.json").write_text("{}")

    monkeypatch.setattr(
        "megatron.bridge.AutoBridge.from_hf_pretrained",
        classmethod(lambda cls, *a, **k: _FakeBridge()),
    )
    monkeypatch.setattr(model_mod, "patch_megatron_model", _NullCtx)
    monkeypatch.setattr(model_mod, "is_lora_enabled", lambda args: False)
    monkeypatch.setattr(model_mod.torch.distributed, "is_initialized", lambda: False)


def _args(tmp_path):
    return SimpleNamespace(
        ref_load=None,
        save_hf=str(tmp_path / "hf_out/iter_{rollout_id}"),
        save_hf_dtype="bf16",
        save_hf_post_hook_path=None,
        hf_checkpoint="/tmp/fake-hf",
        mtp_num_layers=None,
    )


def _model(*, vision: bool):
    """A model whose real ``get_model_config`` walk finds a provider-like
    config.

    Only the VL providers declare ``vision_config``; the plain text providers
    have no such field, which is what distinguishes them here.
    """
    config = SimpleNamespace(vision_config=object()) if vision else SimpleNamespace()
    return [SimpleNamespace(config=config)]


@pytest.mark.parametrize("save_dtype,quantized_reference", [("bf16", False), ("bf16", True), ("fp8", False)])
def test_export_reference_preserves_quantized_rollout_config(tmp_path, save_dtype, quantized_reference):
    rollout = tmp_path / "rollout"
    original = tmp_path / "original"
    rollout.mkdir()
    original.mkdir()
    quantized = {"quantization_config": {"quant_method": "fp8"}}
    (rollout / "config.json").write_text(json.dumps(quantized))
    (original / "config.json").write_text(json.dumps(quantized if quantized_reference else {}))
    args = SimpleNamespace(hf_checkpoint=str(rollout), ref_load=str(original), save_hf_dtype=save_dtype)
    expected = original if save_dtype == "bf16" and not quantized_reference else rollout
    assert model_mod._hf_export_reference(args) == str(expected)
    assert args.hf_checkpoint == str(rollout)
    assert json.loads((rollout / "config.json").read_text()) == quantized


def test_bf16_export_uses_original_reference_and_keeps_strict(monkeypatch, tmp_path):
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    from megatron.bridge import AutoBridge

    factory = AutoBridge.from_hf_pretrained

    def record_reference(path, **kwargs):
        recorded.setdefault("references", []).append(path)
        return factory(path, **kwargs)

    monkeypatch.setattr(AutoBridge, "from_hf_pretrained", record_reference)
    monkeypatch.setattr(model_mod, "_hf_export_reference", lambda args: "/original-bf16")
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: False)
    model_mod.save_hf_model(_args(tmp_path), rollout_id=1, model=_model(vision=False))
    assert recorded == {"references": ["/original-bf16", "/tmp/fake-hf"], "strict": True}


@pytest.mark.parametrize("mtp_mode", ["trained", "missing", "supplement"])
def test_qwen_fp8_reference_exports_strict_bf16_shards(monkeypatch, tmp_path, mtp_mode):
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
    from safetensors.torch import load_file, save_file
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    source = tmp_path / "source"
    source.mkdir()
    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        mtp_num_hidden_layers=1,
        ple_embedding_dtype="float8_e4m3fn",
        quantization_config={"quant_method": "fp8"},
    )
    base = "model.layers.0.weight"
    mtp = "mtp.layers.0.weight"
    w = torch.tensor([[1.5]], dtype=torch.float32)
    filename = "weights.safetensors"
    tensors = {
        base: w.to(torch.float8_e4m3fn),
        base + "_scale_inv": w.clone(),
        mtp: w.to(torch.float8_e4m3fn),
        mtp + "_scale_inv": torch.full_like(w, 2),
    }
    save_file(tensors, source / filename)
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, filename)}))
    wrapper = PreTrainedCausalLM(source, device="cpu")
    wrapper.config = config
    bridge = AutoBridge(wrapper)
    monkeypatch.setattr(AutoBridge, "from_hf_pretrained", lambda *a, **kw: bridge)
    monkeypatch.setattr(wrapper, "save_artifacts", lambda path, **kw: config.save_pretrained(path))

    # Replace the distributed model producer with two known tensors. The actual
    # AutoBridge export, strict safetensors writer and config postprocessing run.
    def stream(self, model, hf_pretrained, *, weight_dtype, **kwargs):
        yield base, w.to(weight_dtype)
        if mtp_mode == "trained":
            yield mtp, w.to(weight_dtype)

    monkeypatch.setattr(type(bridge._model_bridge), "stream_weights_megatron_to_hf", stream)
    monkeypatch.setattr(model_mod, "patch_megatron_model", _NullCtx)
    args = _args(tmp_path)
    args.hf_checkpoint = str(source)
    args.mtp_num_layers = int(mtp_mode != "supplement")
    module = torch.nn.Module()
    module.config = SimpleNamespace(mtp_num_layers=args.mtp_num_layers)
    model = [module]
    if mtp_mode == "missing":
        with pytest.raises((ValueError, RuntimeError), match="(?i)(missing|not written)"):
            model_mod.save_hf_model(args, 1, model)
        return
    model_mod.save_hf_model(args, 1, model)
    output = tmp_path / "hf_out/iter_1"
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == {base, mtp}
    torch.testing.assert_close(load_file(output / index[base])[base], w.bfloat16())
    expected_mtp = w * 2 if mtp_mode == "supplement" else w
    torch.testing.assert_close(load_file(output / index[mtp])[mtp], expected_mtp.bfloat16())
    saved_config = json.loads((output / "config.json").read_text())
    assert saved_config["ple_embedding_dtype"] == "bfloat16"
    assert "quantization_config" not in saved_config


def test_glm_fp8_reference_exports_bf16_weights_and_preserves_fp32_router_bias(monkeypatch, tmp_path):
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
    from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
    from safetensors.torch import load_file, save_file
    from transformers import GlmMoeDsaConfig

    if not hasattr(MegatronModelBridge, "_iter_export_weights"):
        pytest.skip("Requires the pinned Bridge with per-tensor export dtype handling")
    pytest.importorskip("relax.models.glm_moe_dsa.glm5_bridge", exc_type=ImportError)
    source = tmp_path / "source"
    source.mkdir()
    config = GlmMoeDsaConfig(
        architectures=["GlmMoeDsaForCausalLM"],
        quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]},
    )
    config.save_pretrained(source)
    base = "model.layers.0.mlp.experts.0.down_proj.weight"
    bias = "model.layers.0.mlp.gate.e_score_correction_bias"
    router_bias = torch.tensor([1.0001, -1.003], dtype=torch.float32)
    tensors = {
        base: torch.full((1, 1), 2, dtype=torch.float8_e4m3fn),
        base + "_scale_inv": torch.tensor([[3.0]]),
        bias: router_bias,
    }
    filename = "weights.safetensors"
    save_file(tensors, source / filename)
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, filename)}))
    wrapper = PreTrainedCausalLM(source, device="cpu")
    wrapper.config = config
    bridge = AutoBridge(wrapper)
    monkeypatch.setattr(AutoBridge, "from_hf_pretrained", lambda *a, **kw: bridge)
    monkeypatch.setattr(wrapper, "save_artifacts", lambda path, **kw: config.save_pretrained(path))

    # Replace distributed weight gathering while exercising Bridge's export
    # casting and the real safetensors writer.
    def stream(self, model, hf_pretrained, *, weight_dtype=None, **kwargs):
        yield from self._iter_export_weights(
            {name: self.maybe_modify_loaded_hf_weight(name, hf_pretrained.state) for name in (base, bias)},
            weight_dtype,
        )

    monkeypatch.setattr(type(bridge._model_bridge), "stream_weights_megatron_to_hf", stream)
    module = torch.nn.Module()
    module.config = SimpleNamespace(mtp_num_layers=0, share_embeddings_and_output_weights=False)
    args = _args(tmp_path)
    args.hf_checkpoint = str(source)
    model_mod.save_hf_model(args, 1, [module])

    output = tmp_path / "hf_out/iter_1"
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == {base, bias}
    exported = load_file(output / index[bias])
    torch.testing.assert_close(exported[bias], router_bias, rtol=0, atol=0)
    torch.testing.assert_close(exported[base], torch.full((1, 1), 6, dtype=torch.bfloat16), rtol=0, atol=0)
    assert "quantization_config" not in json.loads((output / "config.json").read_text())


def test_glm_loop_grpo_fp8_export_preserves_draft_and_vision_config(monkeypatch, tmp_path):
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
    from safetensors.torch import load_file, save_file

    from relax.models.glm_loop.bridge import GlmLoopBridge
    from relax.models.glm_loop.config import GlmLoopConfig

    source = tmp_path / "source"
    source.mkdir()
    config = {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "text_config": {"num_hidden_layers": 1, "num_nextn_predict_layers": 1},
        "vision_config": {"model_type": "glm_loop_vision"},
    }
    (source / "config.json").write_text(json.dumps(config))
    # Norms stay on CPU in the FP8 writer. Only the backbone comes from training.
    base = "model.language_model.layers.0.input_layernorm.weight"
    draft = "model.language_model.layers.1.input_layernorm.weight"
    tensors = {base: torch.tensor([1.0]), draft: torch.tensor([2.0])}
    save_file(tensors, source / "model.safetensors")
    wrapper = PreTrainedCausalLM(source, device="cpu")
    wrapper.config = GlmLoopConfig(**config)
    bridge = AutoBridge(wrapper)
    monkeypatch.setattr(AutoBridge, "from_hf_pretrained", lambda *a, **kw: bridge)
    monkeypatch.setattr(wrapper, "save_artifacts", lambda path, **kw: wrapper.config.save_pretrained(path))
    monkeypatch.setattr(GlmLoopBridge, "stream_weights_megatron_to_hf", lambda *a, **kw: iter([(base, tensors[base])]))

    args = _args(tmp_path)
    args.hf_checkpoint = str(source)
    args.loss_type = "policy_loss"
    args.save_hf_dtype = "fp8"
    args.save_hf_fp8_quant_mode = "block"
    args.save_hf_fp8_block_size = [128, 128]
    module = torch.nn.Module()
    module.config = SimpleNamespace(mtp_num_layers=None, share_embeddings_and_output_weights=False)
    model_mod.save_hf_model(args, 1, [module])

    output = tmp_path / "hf_out/iter_1"
    torch.testing.assert_close(load_file(output / "model.safetensors")[draft], tensors[draft])
    saved_config = json.loads((output / "config.json").read_text())
    assert saved_config["vision_config"] == config["vision_config"]
    assert saved_config["quantization_config"]["quant_method"] == "fp8"


def test_vision_reference_with_text_only_model_keeps_strict(monkeypatch, tmp_path):
    """The tower is copied in from the reference, so nothing ends up absent."""
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: True)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=1, model=_model(vision=False))

    assert recorded["strict"] is True


def test_vision_relaxation_returns_when_the_tower_cannot_be_copied(monkeypatch, tmp_path):
    """No safetensors source to read the tower from -- fall back to
    relaxing."""
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: True)
    monkeypatch.setattr(model_mod, "_install_vision_supplement", lambda bridge, reference: None)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=1, model=_model(vision=False))

    assert recorded["strict"] is False


def test_fp8_still_relaxes_for_a_text_only_model(monkeypatch, tmp_path):
    """FP8 cannot take a BF16 tower, so the group really is absent there."""
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: True)
    monkeypatch.setattr(model_mod, "_install_streaming_fp8_writer", lambda *a: (None, None))
    monkeypatch.setattr(model_mod, "_apply_fp8_quantization_config", lambda *a: None)
    args = _args(tmp_path)
    args.save_hf_dtype = "fp8"
    args.save_hf_fp8_quant_mode = "block"
    args.save_hf_fp8_block_size = [128, 128]

    model_mod.save_hf_model(args, rollout_id=1, model=_model(vision=False))

    assert recorded["strict"] is False


def test_vision_reference_with_vl_model_keeps_strict(monkeypatch, tmp_path):
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: True)

    # The model does build a vision tower, so nothing is structurally absent.
    model_mod.save_hf_model(_args(tmp_path), rollout_id=2, model=_model(vision=True))

    assert recorded["strict"] is True


def test_plain_reference_keeps_strict_without_touching_the_model(monkeypatch, tmp_path):
    """A non-VL reference must short-circuit before the model config is read.

    ``model=[]`` makes ``get_model_config(model[0])`` raise, so the short-
    circuit also verifies that a plain reference does not abort the export.
    """
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: False)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=3, model=[])

    assert recorded["strict"] is True


def test_mtp_reference_without_mtp_model_relaxes_strict(monkeypatch, tmp_path):
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: True)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: False)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=4, model=[])

    assert recorded["strict"] is False


def _record_reconcile(monkeypatch):
    """Capture how save_hf_model calls the reconciler instead of running it."""
    calls = []

    def _fake(path, reference_hf_dir=None, supplement_mtp=True, **kwargs):
        calls.append({"path": path, "reference_hf_dir": reference_hf_dir, "supplement_mtp": supplement_mtp})

    monkeypatch.setattr(hf_export, "reconcile_hf_export_index", _fake)
    return calls


def test_reconcile_runs_for_a_vision_only_relaxation_and_leaves_mtp_alone(monkeypatch, tmp_path):
    """Ghost entries can come from either relaxation, MTP supplementation
    cannot.

    Reconcile has to run whenever the save was non-strict, but pulling mtp.*
    weights out of the base is only ever right when MTP was the relaxed group
    -- otherwise a genuinely missing MTP tensor gets papered over with base
    weights.
    """
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    calls = _record_reconcile(monkeypatch)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: True)
    # Only an export that could not take the tower is still short of it.
    monkeypatch.setattr(model_mod, "_install_vision_supplement", lambda bridge, reference: None)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=6, model=_model(vision=False))

    assert recorded["strict"] is False
    assert len(calls) == 1
    assert calls[0]["supplement_mtp"] is False


def test_reconcile_skipped_once_the_tower_was_supplied(monkeypatch, tmp_path):
    """Nothing was relaxed, so there are no ghost entries to reconcile."""
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    calls = _record_reconcile(monkeypatch)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: True)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=6, model=_model(vision=False))

    assert recorded["strict"] is True
    assert calls == []


def test_reconcile_supplements_mtp_for_the_mtp_relaxation(monkeypatch, tmp_path):
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    calls = _record_reconcile(monkeypatch)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: True)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: False)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=7, model=[])

    assert recorded["strict"] is False
    assert len(calls) == 1
    assert calls[0]["supplement_mtp"] is True


def test_reconcile_skipped_when_the_save_was_strict(monkeypatch, tmp_path):
    """Nothing was relaxed, so there can be no ghost entries to reconcile."""
    recorded = {}
    _install_fakes(monkeypatch, recorded)
    calls = _record_reconcile(monkeypatch)
    monkeypatch.setattr(hf_export, "reference_expects_mtp", lambda path: False)
    monkeypatch.setattr(hf_export, "reference_expects_vision", lambda path: False)

    model_mod.save_hf_model(_args(tmp_path), rollout_id=8, model=[])

    assert recorded["strict"] is True
    assert calls == []
