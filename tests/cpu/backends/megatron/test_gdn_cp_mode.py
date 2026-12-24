# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU tests for GDN CP configuration and runtime dispatch.

Covers the CLI, construction-time mode constraints, packing validation, dynamic
CP group selection, and Relax's all-gather fallback guards. Uses fakes and
spies for dispatch; real layout communication is covered in
``test_gdn_cp_gpu.py``.
"""

from __future__ import annotations

import argparse
import ast
import inspect
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch


pytest.importorskip("megatron.core.context_parallel_layout", reason="requires the patched Megatron-LM")

from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group  # noqa: E402
from megatron.core.ssm.gated_delta_net import GatedDeltaNet  # noqa: E402


def _load_relax_functions(filename, names):
    """Execute the real functions without importing the Ray/optimizer stack."""
    path = Path(__file__).resolve().parents[4] / "relax/backends/megatron" / filename
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == set(names)
    module = ModuleType("_gdn_cp_test_" + path.stem)
    module.__package__ = "relax.backends.megatron"
    module.torch = torch
    tree = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), vars(module))
    return module


megatron_arguments = _load_relax_functions("arguments.py", ["_validate_linear_cp_mode"])
gdn_model = _load_relax_functions(
    "model.py", ["_patch_gdn_for_dynamic_cp", "_resolve_gdn_cp", "_assert_gdn_full_recompute"]
)
_validate_linear_cp_mode = megatron_arguments._validate_linear_cp_mode


# ---------------------------------------------------------------------------
# CLI flag
# ---------------------------------------------------------------------------
def _parse_megatron_args(monkeypatch, *argv):
    pytest.importorskip("triton", reason="the full Megatron training CLI imports Triton kernels")
    training_arguments = pytest.importorskip("megatron.training.arguments")

    monkeypatch.setattr("sys.argv", ["test-linear-cp-mode", *argv])
    return training_arguments.parse_args(
        ignore_unknown_args=False,
    )


def test_unspecified_linear_cp_mode_uses_model_default(monkeypatch):
    args = _parse_megatron_args(monkeypatch)
    _validate_linear_cp_mode(args)
    assert _gdn_config(linear_cp_mode=args.linear_cp_mode).linear_cp_mode == "chunkwise"


@pytest.mark.parametrize("mode", ["headwise", "chunkwise", "all_gather"])
def test_linear_cp_mode_flag_accepts_all_concrete_modes(monkeypatch, mode):
    args = _parse_megatron_args(monkeypatch, "--linear-cp-mode", mode)
    assert args.linear_cp_mode == mode


@pytest.mark.parametrize(
    "mode,layout,expected",
    [
        (None, None, ("chunkwise", "zigzag")),
        ("all_gather", None, ("all_gather", "zigzag")),
        ("chunkwise", "contiguous", ("chunkwise", "contiguous")),
    ],
)
def test_qwen35_provider_preserves_cp_inputs_at_hybrid_build(monkeypatch, mode, layout, expected):
    from megatron.bridge.models.qwen_vl.qwen35_vl_provider import Qwen35VLMoEModelProvider

    class CaptureModel:
        vision_model = None

        def __init__(self, *, language_transformer_config, **kwargs):
            self.config = language_transformer_config

    # Retain the provider, builder, and config resolution. The final CUDA model
    # constructor is outside the scope of this CPU configuration test.
    monkeypatch.setattr(Qwen35VLMoEModelProvider, "MODEL_CLASS", CaptureModel, raising=False)
    provider = Qwen35VLMoEModelProvider(
        num_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=64,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_ffn_hidden_size=128,
        moe_shared_expert_intermediate_size=128,
        vocab_size=512,
        gradient_accumulation_fusion=False,
        linear_cp_mode=mode,
        linear_cp_layout=layout,
    )
    provider._pg_collection = object()
    provider.finalize()
    model = provider.provide(pre_process=True, post_process=True)
    assert (model.config.linear_cp_mode, model.config.linear_cp_layout) == expected


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------
def _args(**overrides):
    base = dict(
        linear_cp_mode="chunkwise",
        experimental_attention_variant="gated_delta_net",
        allgather_cp=False,
        deterministic_mode=False,
        dynamic_context_parallel=False,
        context_parallel_size=1,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.mark.parametrize("bad", ["auto", "allgather"])
def test_validate_linear_cp_mode_rejects_unsupported_value(bad):
    with pytest.raises(ValueError, match="must be one of"):
        _validate_linear_cp_mode(_args(linear_cp_mode=bad))


def test_validate_linear_cp_mode_rejects_chunkwise_with_allgather_cp():
    with pytest.raises(ValueError, match="allgather-cp"):
        _validate_linear_cp_mode(_args(linear_cp_mode="chunkwise", allgather_cp=True, context_parallel_size=2))


@pytest.mark.parametrize("cp_kwargs", [{"context_parallel_size": 2}, {"dynamic_context_parallel": True}])
@pytest.mark.parametrize("variant", ["gated_delta_net", "gdn"])
def test_validate_linear_cp_mode_rejects_chunkwise_deterministic_when_cp_may_exceed_one(cp_kwargs, variant):
    with pytest.raises(ValueError, match="deterministic"):
        _validate_linear_cp_mode(
            _args(
                experimental_attention_variant=variant,
                linear_cp_mode="chunkwise",
                deterministic_mode=True,
                **cp_kwargs,
            )
        )


# ---------------------------------------------------------------------------
# Runtime dispatcher
# ---------------------------------------------------------------------------
class _FakeGroup:
    """Minimal process-group stand-in exposing only .size()/.rank(): the
    dispatcher and resolve_cp_group() never issue a real collective."""

    def __init__(self, size, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _fake_packed_seq_params(qkv_format="thd", cp_group=None, local_cp_size=None):
    params = PackedSeqParams(qkv_format=qkv_format)
    if cp_group is not None:
        params.cp_group = cp_group
    if local_cp_size is not None:
        params.local_cp_size = local_cp_size
    return params


def _fake_gdn_module(*, linear_cp_mode, static_cp_size=1, deterministic_mode=False):
    """Duck-typed GatedDeltaNet 'self': just enough attributes for the
    dispatcher guards to read -- no real nn.Module/CUDA/FLA state."""
    return SimpleNamespace(
        pg_collection=SimpleNamespace(cp=_FakeGroup(static_cp_size)),
        cp_size=static_cp_size,
        config=SimpleNamespace(linear_cp_mode=linear_cp_mode, deterministic_mode=deterministic_mode),
    )


@pytest.fixture(autouse=True)
def _isolate_gdn_forward_patch():
    """`_patch_gdn_for_dynamic_cp` idempotently monkey-patches the *shared*
    GatedDeltaNet class attribute; save/restore it around every test so it
    cannot leak into test_gdn_cp_gpu.py."""
    orig_forward = GatedDeltaNet.forward
    orig_patched_flag = getattr(GatedDeltaNet, "_dcp_patched", False)
    yield
    GatedDeltaNet.forward = orig_forward
    GatedDeltaNet._dcp_patched = orig_patched_flag


def _install_dispatcher_with_spies(*, native=False):
    """Install the dispatcher over a spy for the original MCore forward."""
    calls = {"orig": 0}

    def spy_orig(self, hidden_states, attention_mask, inference_context=None, packed_seq_params=None, *a, **kw):
        calls["orig"] += 1
        return "orig", hidden_states

    legacy_gdn = type("LegacyGatedDeltaNet", (), {"forward": spy_orig})
    if native:
        legacy_gdn._prepare_input_for_gated_delta_rule = lambda self: None
    with patch("megatron.core.ssm.gated_delta_net.GatedDeltaNet", legacy_gdn):
        gdn_model._patch_gdn_for_dynamic_cp("all_gather" if native else None)
    GatedDeltaNet.forward = legacy_gdn.forward
    return calls


def test_dispatcher_cp1_goes_to_original_forward_regardless_of_mode():
    for mode in ("headwise", "chunkwise", "all_gather"):
        calls = _install_dispatcher_with_spies()
        m = _fake_gdn_module(linear_cp_mode=mode, static_cp_size=1)
        out = GatedDeltaNet.forward(m, "hs", None, None, None)
        assert calls == {"orig": 1}, mode
        assert out == ("orig", "hs")


@pytest.mark.parametrize("mode", ["headwise", "chunkwise"])
def test_dispatcher_headwise_and_chunkwise_cp_gt_1_go_to_original_forward(mode):
    calls = _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode=mode, static_cp_size=4)
    psp = _fake_packed_seq_params(cp_group=_FakeGroup(4, rank=2), local_cp_size=4)
    GatedDeltaNet.forward(m, "hs", None, None, psp)
    assert calls == {"orig": 1}


def test_dispatcher_all_gather_cp_gt_1_goes_to_relax_fallback():
    calls = _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode="all_gather", static_cp_size=4)
    psp = _fake_packed_seq_params(qkv_format="sbhd", cp_group=_FakeGroup(4, rank=3), local_cp_size=4)
    with pytest.raises(AssertionError, match=r"packed \(thd\) sequences"):
        GatedDeltaNet.forward(m, "hs", None, None, psp)
    assert calls == {"orig": 0}


@pytest.mark.parametrize("sp_size", [1, 2])
def test_native_all_gather_uses_full_sequence_prep_and_preserves_gradients(monkeypatch, sp_size):
    """The native prep must see gathered tokens and TP-local, unsharded
    heads."""
    native_gdn = type(
        "NativeGatedDeltaNet",
        (),
        {
            "forward": lambda *args, **kwargs: pytest.fail("native CP forward bypassed the fallback"),
            "_prepare_input_for_gated_delta_rule": lambda *args: None,
        },
    )
    with patch("megatron.core.ssm.gated_delta_net.GatedDeltaNet", native_gdn):
        gdn_model._patch_gdn_for_dynamic_cp("all_gather")
    module = _fake_gdn_module(linear_cp_mode="all_gather", static_cp_size=2)
    module.sp_size = sp_size
    hidden = torch.arange(6.0).reshape(6, 1, 1).requires_grad_(True)
    cu = torch.tensor([0, 8 * sp_size, 12 * sp_size], dtype=torch.int32)
    packed = _fake_packed_seq_params(cp_group=_FakeGroup(2), local_cp_size=2)
    module._resolve_thd_cu_seqlens = lambda params, length, size: (cu, cu)
    module.in_proj = lambda value: (value.repeat(sp_size, 1, 1), None)
    monkeypatch.setattr(gdn_model, "_gdn_cp_gather_full", lambda value, *args: value.repeat(2, 1, 1), raising=False)
    monkeypatch.setattr(gdn_model, "_assert_gdn_full_recompute", lambda: None)

    def prepare(value, batch, seq_len, **kwargs):
        assert value.shape == (12 * sp_size, 1, 1)
        assert (batch, seq_len) == (1, 12 * sp_size)
        assert kwargs == {
            "cp_size_headwise": 1,
            "cp_group_headwise": None,
            "cu_seqlens_q": cu,
            "chunkwise_cp_context": None,
            "packed_seq_params": packed,
        }
        value = value.transpose(0, 1).unsqueeze(-1)
        return value, value, value, torch.ones_like(value), value, value

    module.pre_gated_delta_rule = prepare
    module.gated_delta_rule = lambda q, k, value, **kwargs: (value * 3, None)
    module._apply_gated_norm = lambda value, gate: value * gate
    module.out_proj = lambda value: (value, None)
    before = (module.cp_size, module.pg_collection.cp, module.config.linear_cp_mode)
    out, bias = native_gdn.forward(module, hidden, None, packed_seq_params=packed)
    full = hidden.repeat(2 * sp_size, 1, 1) * 3
    indices = torch.cat(
        [
            torch.arange(owner * (end - start) // 4 + start, (owner + 1) * (end - start) // 4 + start)
            for start, end in zip(cu[:-1], cu[1:])
            for owner in (0, 3)
        ]
    )
    expected = full[indices]
    torch.testing.assert_close(out, expected)
    assert bias is None
    got_grad = torch.autograd.grad(out.sum(), hidden)[0]
    expected_grad = torch.autograd.grad(expected.sum(), hidden)[0]
    torch.testing.assert_close(got_grad, expected_grad)
    assert before == (module.cp_size, module.pg_collection.cp, module.config.linear_cp_mode)


@pytest.mark.parametrize("mode", ["headwise", "chunkwise"])
def test_native_all_gather_wrapper_preserves_other_modes(mode):
    calls = _install_dispatcher_with_spies(native=True)
    module = _fake_gdn_module(linear_cp_mode=mode, static_cp_size=4)
    packed = _fake_packed_seq_params(cp_group=_FakeGroup(2), local_cp_size=2)
    out = GatedDeltaNet.forward(module, "hidden", None, packed_seq_params=packed)
    assert calls == {"orig": 1}
    assert out == ("orig", "hidden")
    assert module.cp_size == 4 and module.config.linear_cp_mode == mode


def test_dispatcher_prefers_dynamic_group_over_static_group():
    """Runtime CP (from packed_seq_params) must win over the module's static
    max-CP group -- e.g. a static CP=8 model running a CP=1 micro-batch must
    not take the all_gather branch just because the static group has size 8."""
    calls = _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode="all_gather", static_cp_size=8)
    psp = _fake_packed_seq_params(cp_group=_FakeGroup(1, rank=0), local_cp_size=1)
    GatedDeltaNet.forward(m, "hs", None, None, psp)
    assert calls == {"orig": 1}


@pytest.mark.parametrize(
    ("mode", "runtime_cp_size"),
    [("headwise", 4), ("chunkwise", 4), ("all_gather", 1)],
)
def test_dispatcher_never_mutates_shared_module_or_config_state(mode, runtime_cp_size):
    """Covers handoff §6.3: self.cp_size / self.pg_collection.cp /
    self.config.linear_cp_mode must be bit-identical before and after, across
    every mode and every runtime CP size (static max CP fixed at 8, so a
    smaller runtime CP can only come from the dynamic packed_seq_params)."""
    _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode=mode, static_cp_size=8)
    psp = _fake_packed_seq_params(cp_group=_FakeGroup(runtime_cp_size, rank=0), local_cp_size=runtime_cp_size)
    before_cp_size = m.cp_size
    before_pg_cp = m.pg_collection.cp
    before_mode = m.config.linear_cp_mode
    GatedDeltaNet.forward(m, "hs", None, None, psp)
    assert m.cp_size == before_cp_size
    assert m.pg_collection.cp is before_pg_cp
    assert m.config.linear_cp_mode == before_mode


# ---------------------------------------------------------------------------
# All-gather guard clauses (checked before any real tensor operation).
# ---------------------------------------------------------------------------
def test_all_gather_fallback_rejects_inference():
    _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode="all_gather", static_cp_size=4)
    psp = _fake_packed_seq_params(cp_group=_FakeGroup(4), local_cp_size=4)
    with pytest.raises(AssertionError, match="inference"):
        GatedDeltaNet.forward(m, "hs", None, object(), psp)


def test_all_gather_fallback_rejects_deterministic_mode():
    _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode="all_gather", static_cp_size=4, deterministic_mode=True)
    psp = _fake_packed_seq_params(cp_group=_FakeGroup(4), local_cp_size=4)
    with pytest.raises(AssertionError, match="deterministic mode"):
        GatedDeltaNet.forward(m, "hs", None, None, psp)


@pytest.mark.parametrize("mode", ["headwise", "chunkwise", "all_gather"])
@pytest.mark.parametrize("variant", ["gated_delta_net", "gdn"])
def test_gdn_modes_reject_contiguous_attention_packing(mode, variant):
    with pytest.raises(ValueError, match="allgather-cp"):
        _validate_linear_cp_mode(
            _args(
                experimental_attention_variant=variant, linear_cp_mode=mode, context_parallel_size=2, allgather_cp=True
            )
        )


def test_default_chunkwise_does_not_restrict_non_gdn_models():
    _validate_linear_cp_mode(
        _args(
            experimental_attention_variant="dsa", context_parallel_size=4, allgather_cp=True, deterministic_mode=True
        )
    )


@pytest.mark.parametrize("variant", ["gated_delta_net", "gdn"])
def test_bridge_validation_uses_provider_attention_variant(variant):
    args = _args(experimental_attention_variant=None, allgather_cp=True, context_parallel_size=2)
    _validate_linear_cp_mode(args)
    provider = SimpleNamespace(
        experimental_attention_variant=variant, linear_cp_mode="chunkwise", context_parallel_size=2
    )
    with pytest.raises(ValueError, match="allgather-cp"):
        _validate_linear_cp_mode(args, provider)


@pytest.mark.parametrize("group,size", [(None, 2), (_FakeGroup(2), None), (_FakeGroup(2), 4)])
def test_dispatcher_rejects_inconsistent_dynamic_metadata(group, size):
    _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode="chunkwise", static_cp_size=8)
    with pytest.raises(ValueError, match="PackedSeqParams"):
        GatedDeltaNet.forward(
            m, "hs", None, packed_seq_params=_fake_packed_seq_params(cp_group=group, local_cp_size=size)
        )


def test_dispatcher_respects_explicit_process_group_collection():
    calls = _install_dispatcher_with_spies()
    m = _fake_gdn_module(linear_cp_mode="all_gather", static_cp_size=8)
    GatedDeltaNet.forward(m, "hs", None, pg_collection=SimpleNamespace(cp=_FakeGroup(1)))
    assert calls == {"orig": 1}


def test_all_gather_still_requires_full_recompute(monkeypatch):
    monkeypatch.setattr(gdn_model, "get_args", lambda: _args(recompute_granularity="selective"), raising=False)
    monkeypatch.setattr(gdn_model._assert_gdn_full_recompute, "_checked", False, raising=False)
    with torch.enable_grad(), pytest.raises(ValueError, match="all_gather.*whole-layer"):
        gdn_model._assert_gdn_full_recompute()
    with torch.no_grad():
        gdn_model._assert_gdn_full_recompute()


# ---------------------------------------------------------------------------
# Dynamic CP group resolution
# ---------------------------------------------------------------------------
def test_resolve_cp_group_prefers_packed_seq_params():
    static = object()
    dynamic = object()
    assert resolve_cp_group(static, None) is static
    assert resolve_cp_group(static, PackedSeqParams(qkv_format="thd")) is static
    assert resolve_cp_group(static, PackedSeqParams(qkv_format="thd", cp_group=dynamic)) is dynamic


# ---------------------------------------------------------------------------
# Construction-time capability gate
# ---------------------------------------------------------------------------
def _gdn_config(**overrides):
    import torch.nn.functional as F
    from megatron.core.transformer.transformer_config import TransformerConfig

    kwargs = dict(
        hidden_size=2048,
        num_layers=1,
        num_attention_heads=16,
        num_query_groups=2,
        normalization="RMSNorm",
        use_cpu_initialization=True,
        activation_func=F.silu,
        bf16=True,
        experimental_attention_variant="gated_delta_net",
        linear_attention_freq=[1],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_config_default_mode_is_chunkwise():
    """Upgrading the image must not silently reroute an existing recipe."""
    assert _gdn_config().linear_cp_mode == "chunkwise"


def test_headwise_config_requires_heads_divisible_by_tp_times_cp():
    # 16 key heads, tp=2, cp=4 -> 16 % 8 == 0: fine.
    _gdn_config(tensor_model_parallel_size=2, context_parallel_size=4, linear_cp_mode="headwise")
    # tp=2, cp=16 -> 16 % 32 != 0: the geometry headwise cannot express.
    with pytest.raises(AssertionError, match="linear_num_key_heads"):
        _gdn_config(tensor_model_parallel_size=2, context_parallel_size=16, linear_cp_mode="headwise")


def test_chunkwise_config_only_requires_heads_divisible_by_tp():
    """Chunkwise mode only requires heads divisible by TP, replacing Relax's temporary head-count rewrite hack."""
    cfg = _gdn_config(tensor_model_parallel_size=2, context_parallel_size=16, linear_cp_mode="chunkwise")
    assert cfg.linear_num_key_heads == 16 and cfg.linear_num_value_heads == 32
    # ... but TP divisibility is still enforced: GDN weights stay TP-sharded.
    with pytest.raises(AssertionError, match="linear_num_key_heads"):
        _gdn_config(
            tensor_model_parallel_size=8,
            context_parallel_size=2,
            linear_cp_mode="chunkwise",
            num_query_groups=8,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
        )


def test_all_gather_config_uses_the_tp_only_head_rule():
    """Explicit all_gather must construct even when heads do not divide
    TP*CP."""
    try:
        cfg = _gdn_config(tensor_model_parallel_size=2, context_parallel_size=16, linear_cp_mode="all_gather")
    except (AssertionError, ValueError) as exc:
        if not hasattr(GatedDeltaNet, "_resolve_thd_cu_seqlens") and all(
            name in str(exc) for name in ("linear_cp_mode", "headwise", "chunkwise")
        ):
            pytest.skip("installed MCore lacks all_gather support; rebuild with the current Relax Megatron patch")
        raise
    assert cfg.linear_num_key_heads == 16 and cfg.linear_num_value_heads == 32


def test_native_all_gather_config_does_not_enable_kda():
    pytest.importorskip("megatron.core.ssm.gated_delta_net.common", reason="requires native GDN-family config")
    with pytest.raises(ValueError, match="linear_cp_mode"):
        _gdn_config(
            experimental_attention_variant="kda",
            linear_num_value_heads=16,
            context_parallel_size=2,
            linear_cp_mode="all_gather",
        )


def test_config_rejects_unresolved_and_unknown_linear_cp_mode():
    """MCore only accepts the three concrete execution modes."""
    for bad in ("auto", "allgather", "chunk", ""):
        with pytest.raises((AssertionError, ValueError), match="linear_cp_mode"):
            _gdn_config(context_parallel_size=2, linear_cp_mode=bad)
        with pytest.raises((AssertionError, ValueError), match="linear_cp_mode"):
            _gdn_config(context_parallel_size=4, tensor_model_parallel_size=2, linear_cp_mode=bad)


def test_gdn_forward_has_no_per_call_mode_override():
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    assert "linear_cp_mode" not in inspect.signature(GatedDeltaNet.forward).parameters
