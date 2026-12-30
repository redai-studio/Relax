# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU unit tests for GLM-5.3-Flash multimodal GRPO (RL) on FSDPTurbo."""

from __future__ import annotations

import importlib
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from relax.backends.fsdp_turbo.model_utils import compute_rollout_log_probs, grpo_microbatch_loss
from relax.backends.fsdp_turbo.models.glm5_next import (
    build_glm5_next_weight_exporter,
    describe_glm5_next_export,
    is_glm5_next_fp32_sync_param,
    resolve_glm5_ce_chunk_rows,
    resolve_glm5_split_sizes,
)
from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, set_sft_model_options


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
        stubs += ["ray", "ray.actor"]
    loaded = ["relax.backends.fsdp_turbo.weight_update", "relax.backends.megatron.sglang"]
    saved = {n: sys.modules.get(n) for n in (*stubs, *loaded)}
    for n in stubs:
        sys.modules[n] = MagicMock()
    try:
        return importlib.import_module("relax.backends.fsdp_turbo.weight_update")
    finally:
        for n, orig in saved.items():
            sys.modules.pop(n, None) if orig is None else sys.modules.__setitem__(n, orig)


def _build_asymmetric_glm5_model() -> nn.Module:
    """Tiny Glm5Next populated directly with asymmetric KDA (4/4/6), mHC, MLA, MoE, and visual."""
    bf16, fp32 = torch.bfloat16, torch.float32
    model = nn.Module()
    model.config = SimpleNamespace(model_type="glm5_next")
    model.lm_head = nn.Linear(4, 6, bias=False).to(bf16)
    model.model = nn.Module()
    model.model.visual = nn.Module()
    model.model.visual.patch_embed = nn.Linear(4, 4, bias=False).to(bf16)
    model.model.visual.patch_embed.weight.requires_grad_(False)
    model.model.language_model = nn.Module()

    l0 = nn.Module()
    l0.attn_hc = nn.Module()
    l0.attn_hc.register_parameter("base", nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=fp32)))
    l0.attn_hc.register_parameter("fn", nn.Parameter(torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=bf16)))
    l0.attn_hc.register_parameter("scale", nn.Parameter(torch.tensor(0.5, dtype=fp32)))
    l0.self_attn = nn.Module()
    l0.self_attn.key_dim, l0.self_attn.value_dim = 4, 6
    l0.self_attn.qkv_proj = nn.Module()
    l0.self_attn.qkv_proj.register_parameter(
        "weight",
        nn.Parameter(torch.cat([torch.full((4, 4), 1.0), torch.full((4, 4), 2.0), torch.full((6, 4), 3.0)]).to(bf16)),
    )
    l0.self_attn.conv1d = nn.Module()
    l0.self_attn.conv1d.register_parameter(
        "weight",
        nn.Parameter(
            torch.cat([torch.full((4, 1, 2), 4.0), torch.full((4, 1, 2), 5.0), torch.full((6, 1, 2), 6.0)]).to(bf16)
        ),
    )
    l0.self_attn.forget_gate = nn.Module()
    l0.self_attn.forget_gate.register_parameter("A_log", nn.Parameter(torch.tensor([-1.125, -2.375], dtype=fp32)))
    l0.self_attn.forget_gate.register_parameter("dt_bias", nn.Parameter(torch.tensor([0.125, -0.625], dtype=fp32)))
    l0.self_attn.forget_gate.f_a_proj = nn.Linear(4, 2, bias=False).to(bf16)
    l0.mlp = nn.Module()
    l0.mlp.gate_up_proj = nn.Module()
    l0.mlp.gate_up_proj.register_parameter(
        "weight", nn.Parameter(torch.cat([torch.full((3, 4), 7.0), torch.full((3, 4), 8.0)]).to(bf16))
    )

    l1 = nn.Module()
    l1.ffn_hc = nn.Module()
    l1.ffn_hc.register_parameter("base", nn.Parameter(torch.tensor([9.0, 10.0, 11.0, 12.0], dtype=fp32)))
    l1.ffn_hc.register_parameter("scale", nn.Parameter(torch.tensor([0.25, 0.5, 0.75], dtype=fp32)))
    l1.self_attn = nn.Module()
    l1.self_attn.q_a_proj = nn.Linear(4, 3, bias=False).to(bf16)
    l1.self_attn.kv_a_proj_with_mqa = nn.Linear(4, 2, bias=False).to(bf16)
    l1.mlp = nn.Module()
    l1.mlp.gate = nn.Module()
    l1.mlp.gate.register_parameter("weight", nn.Parameter(torch.arange(8, dtype=bf16).reshape(2, 4)))
    l1.mlp.gate.register_buffer("e_score_correction_bias", torch.tensor([0.25, -0.25], dtype=fp32))
    l1.mlp.shared_experts = nn.Module()
    l1.mlp.shared_experts.gate_up_proj = nn.Module()
    l1.mlp.shared_experts.gate_up_proj.register_parameter(
        "weight", nn.Parameter(torch.cat([torch.full((3, 4), 13.0), torch.full((3, 4), 14.0)]).to(bf16))
    )
    l1.mlp.experts = nn.Module()
    l1.mlp.experts.register_parameter(
        "gate_up_proj",
        nn.Parameter(
            torch.stack(
                [
                    torch.cat([torch.full((3, 4), 20.0), torch.full((3, 4), 21.0)]),
                    torch.cat([torch.full((3, 4), 30.0), torch.full((3, 4), 31.0)]),
                ]
            ).to(bf16)
        ),
    )
    l1.mlp.experts.register_parameter(
        "down_proj",
        nn.Parameter(torch.stack([torch.full((4, 3), 22.0), torch.full((4, 3), 32.0)]).to(bf16)),
    )

    model.model.language_model.layers = nn.ModuleList([l0, l1])
    return model


def test_glm5_next_weight_export_and_unified_shard_p2p() -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import UnifiedFSDPTurboSource

    model = _build_asymmetric_glm5_model()
    p0, p1 = "model.language_model.layers.0.", "model.language_model.layers.1."
    # Unwrapped model must not over-unwrap into model.model.
    splits = resolve_glm5_split_sizes(model)
    assert splits[p0 + "self_attn.qkv_proj.weight"] == (4, 4, 6)
    assert splits[p0 + "self_attn.conv1d.weight"] == (4, 4, 6)

    wu = _load_weight_update_module()
    wrapper = nn.Module()
    wrapper.model = model
    args = SimpleNamespace(train_backend="fsdp_turbo", qwen_ple_skip_frozen_sync=False, sglang_dtype="bfloat16")
    updater = wu.FSDPTurboUpdateWeight(args, wrapper)

    # Tight 64-byte chunk budget splits chunks while keeping q_a_proj + kv_a_proj_with_mqa atomic.
    exported, chunks_seen = {}, []
    for chunk in wu._iter_weight_chunks(
        updater._named_weights,
        buffer_size_bytes=64,
        device=torch.device("cpu"),
        target_dtype=torch.bfloat16,
        skip_frozen=False,
        skip_experts=True,
        weight_converter=build_glm5_next_weight_exporter(wrapper),
        preserve_fp32_predicate=is_glm5_next_fp32_sync_param,
    ):
        chunks_seen.append([n for n, _ in chunk])
        for n, t in chunk:
            assert n not in exported
            exported[n] = t

    assert len(chunks_seen) > 3
    q_a_key, kv_a_key = p1 + "self_attn.q_a_proj.weight", p1 + "self_attn.kv_a_proj_with_mqa.weight"
    pair_chunks = [ns for ns in chunks_seen if q_a_key in ns or kv_a_key in ns]
    assert len(pair_chunks) == 1 and {q_a_key, kv_a_key} <= set(pair_chunks[0])
    expected_slices = {
        p0 + "self_attn.q_proj.weight": torch.full((4, 4), 1.0, dtype=torch.bfloat16),
        p0 + "self_attn.k_proj.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
        p0 + "self_attn.v_proj.weight": torch.full((6, 4), 3.0, dtype=torch.bfloat16),
        p0 + "self_attn.q_conv1d.weight": torch.full((4, 1, 2), 4.0, dtype=torch.bfloat16),
        p0 + "self_attn.k_conv1d.weight": torch.full((4, 1, 2), 5.0, dtype=torch.bfloat16),
        p0 + "self_attn.v_conv1d.weight": torch.full((6, 1, 2), 6.0, dtype=torch.bfloat16),
        p0 + "mlp.gate_proj.weight": torch.full((3, 4), 7.0, dtype=torch.bfloat16),
        p0 + "mlp.up_proj.weight": torch.full((3, 4), 8.0, dtype=torch.bfloat16),
        p1 + "mlp.shared_experts.gate_proj.weight": torch.full((3, 4), 13.0, dtype=torch.bfloat16),
        p1 + "mlp.shared_experts.up_proj.weight": torch.full((3, 4), 14.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.0.gate_proj.weight": torch.full((3, 4), 20.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.0.up_proj.weight": torch.full((3, 4), 21.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.0.down_proj.weight": torch.full((4, 3), 22.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.gate_proj.weight": torch.full((3, 4), 30.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.up_proj.weight": torch.full((3, 4), 31.0, dtype=torch.bfloat16),
        p1 + "mlp.experts.1.down_proj.weight": torch.full((4, 3), 32.0, dtype=torch.bfloat16),
    }
    for k, expected_t in expected_slices.items():
        torch.testing.assert_close(exported[k], expected_t)
    for fp32_key in (
        p0 + "self_attn.A_log",
        p0 + "self_attn.dt_bias",
        p0 + "hc_attn_base",
        p0 + "hc_attn_scale",
        p1 + "hc_ffn_base",
        p1 + "hc_ffn_scale",
        p1 + "mlp.gate.e_score_correction_bias",
    ):
        assert exported[fp32_key].dtype == torch.float32, fp32_key
    assert exported[p0 + "hc_attn_fn"].dtype == torch.bfloat16

    # skip_frozen=True skips frozen visual while keeping trainable params + router bias buffer.
    exported_r2 = {
        n: t
        for chunk in wu._iter_weight_chunks(
            updater._named_weights,
            buffer_size_bytes=1 << 20,
            device=torch.device("cpu"),
            target_dtype=torch.bfloat16,
            skip_frozen=True,
            skip_experts=True,
            weight_converter=build_glm5_next_weight_exporter(wrapper),
            preserve_fp32_predicate=is_glm5_next_fp32_sync_param,
        )
        for n, t in chunk
    }
    assert "model.visual.patch_embed.weight" not in exported_r2
    assert p1 + "mlp.gate.e_score_correction_bias" in exported_r2

    # Non-GLM models (preserve_fp32_predicate=None) still keep .e_score_correction_bias in FP32.
    non_glm_params = [
        ("model.model.layers.0.mlp.gate.e_score_correction_bias", torch.ones(4, dtype=torch.float32)),
        ("model.model.layers.0.mlp.gate.weight", torch.ones(4, 4, dtype=torch.float32)),
    ]
    non_glm = dict(
        next(
            wu._iter_weight_chunks(
                lambda: iter(non_glm_params),
                1 << 20,
                torch.device("cpu"),
                torch.bfloat16,
                preserve_fp32_predicate=None,
            )
        )
    )
    assert non_glm["model.layers.0.mlp.gate.e_score_correction_bias"].dtype == torch.float32
    assert non_glm["model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16

    # Unified Shard P2P descriptor: KDA splits, conv1d/0D fallback, FP32 wire dtype, atomic MLA, 3D experts.
    source = UnifiedFSDPTurboSource(
        wrapper,
        rank=0,
        world_size=1,
        target_dtype=torch.bfloat16,
        export_descriptor=partial(describe_glm5_next_export, split_sizes=resolve_glm5_split_sizes(wrapper)),
        preserve_fp32_predicate=is_glm5_next_fp32_sync_param,
        named_params_fn=lambda: [(wu._strip_turbo_param_prefix(rn), p) for rn, p in updater._named_weights()],
    )
    bres = source.build(skip_frozen=False)
    assert bres.candidate_specs[p0 + "self_attn.q_proj.weight"] == {"shape": [4, 4], "dtype": "torch.bfloat16"}
    assert bres.candidate_specs[p0 + "self_attn.v_proj.weight"] == {"shape": [6, 4], "dtype": "torch.bfloat16"}
    assert p0 + "self_attn.conv1d.weight" in bres.rejected_raw_reasons
    assert p0 + "attn_hc.scale" in bres.rejected_raw_reasons
    for fp32_key in (
        p0 + "self_attn.A_log",
        p0 + "self_attn.dt_bias",
        p0 + "hc_attn_base",
        p1 + "hc_ffn_base",
        p1 + "hc_ffn_scale",
        p1 + "mlp.gate.e_score_correction_bias",
    ):
        assert bres.candidate_specs[fp32_key]["dtype"] == "torch.float32", fp32_key
    assert any({q_a_key, kv_a_key} <= g for g in bres.atomic_source_groups.values())
    regions_by_key = {r.logical_param: r for r in bres.source_regions}
    for k, expected_t in expected_slices.items():
        if "conv1d" not in k:
            r = regions_by_key[k]
            flat = bres.source_tensors[r.source_param].reshape(-1)
            actual = flat[r.region.storage_offset : r.region.storage_offset + expected_t.numel()].reshape(
                expected_t.shape
            )
            torch.testing.assert_close(actual, expected_t)

    # TP-only/non-EP-aligned GLM-5.3 topologies reject native full-coverage expert sync and
    # consistency-audit baselines up front before pausing or opening engine weight sessions.
    engine_calls: list[str] = []
    updater._call_engines = lambda method, *_a, **_k: engine_calls.append(method)
    updater._resolve_expert_sync_mode = lambda: setattr(updater, "_expert_partition", (0, 1)) or True
    updater._select_shard_p2p_mode = lambda: "native"
    with pytest.raises(ValueError, match="Unified Shard P2P"):
        updater.update_weights()
    assert updater.weight_version == 0
    updater.args.check_shard_p2p_weight_consistency = True
    updater._select_shard_p2p_mode = lambda: "unified"
    with pytest.raises(ValueError, match="check-shard-p2p-weight-consistency"):
        updater.update_weights()
    assert engine_calls == [] and updater.weight_version == 0


def test_glm5_tp_only_dense_only_plan_rejects_pre_write_and_closes_session(monkeypatch) -> None:
    """Both freshly bound and reused dense-only plans reject before any direct/native write,
    leave weight_version unpublished, and close the opened engine update session."""
    from relax.distributed.checkpoint_service.backends.shard_p2p import colocate_driver, fsdp_turbo_source

    wu = _load_weight_update_module()
    model = _build_asymmetric_glm5_model()
    dt_cls = type("_FakeDTensor", (torch.Tensor,), {})
    monkeypatch.setattr(wu, "DTensor", dt_cls)
    experts = model.model.language_model.layers[1].mlp.experts
    for attr in ("gate_up_proj", "down_proj"):
        experts.register_parameter(attr, nn.Parameter(getattr(experts, attr).detach().as_subclass(dt_cls)))
    assert isinstance(experts.gate_up_proj.detach(), dt_cls)

    wrapper = nn.Module()
    wrapper.model = model
    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        qwen_ple_skip_frozen_sync=False,
        sglang_dtype="bfloat16",
        offload_rollout=False,
        update_weight_buffer_size=1 << 20,
        use_shard_p2p_weight_sync=True,
        check_shard_p2p_weight_consistency=False,
    )
    updater = wu.FSDPTurboUpdateWeight(args, wrapper)
    updater.rollout_engines = [object()]
    updater._engine_gpu_counts = [1]
    engine_calls, direct_writes, native_writes = [], [], []
    updater._call_engines = lambda method, *_a, **_k: engine_calls.append(method)
    updater._resolve_expert_sync_mode = lambda: setattr(updater, "_expert_partition", (0, 1)) or True
    updater._select_shard_p2p_mode = lambda: "unified"
    updater._submit_chunk_to_engine = lambda pkts: native_writes.append(pkts) or []
    monkeypatch.setattr(wu, "get_gloo_group", lambda: None)
    monkeypatch.setattr(wu, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(wu.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(wu.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: 1)

    class _FakeSource:
        direct_raw_params = frozenset({"lm_head.weight"})
        cast_specs: dict = {}

        def __init__(self, *_a, **_k) -> None:
            pass

        def build(self, **_k):
            return SimpleNamespace(
                source_regions=(),
                all_logical_params=(),
                candidate_specs={},
                atomic_source_groups={},
                rejected_logical_params=frozenset(),
                cast_specs={},
            )

        def bind_direct_schedule(self, _sched) -> None:
            pass

        def refresh_source_tensors(self):
            direct_writes.append("refresh")
            return {}

    bind_calls = [0]

    class _FakeDriver:
        poisoned = False
        pool = None

        def __init__(self, **_k) -> None:
            self.schedule = None
            self.slot_bytes = 128 << 20

        @property
        def bound(self) -> bool:
            return self.schedule is not None

        def plan_and_bind(self, **_k):
            bind_calls[0] += 1
            self.schedule = object()
            return self.schedule

        def sync_direct_weights(self, **_k) -> None:
            direct_writes.append("sync")

    monkeypatch.setattr(fsdp_turbo_source, "UnifiedFSDPTurboSource", _FakeSource)
    monkeypatch.setattr(colocate_driver, "ShardP2PDriver", _FakeDriver)

    # 1) Fresh bind returning a dense-only plan (routed experts missing from direct_raw_params).
    with pytest.raises(RuntimeError, match="every fused routed expert"):
        updater.update_weights()
    expected_session = [
        "pause_generation",
        "flush_cache",
        "begin_weight_update",
        "flush_cache",
        "end_weight_update",
        "continue_generation",
    ]
    assert engine_calls == expected_session and bind_calls == [1]
    assert direct_writes == [] and native_writes == [] and updater.weight_version == 0
    assert "rollout" not in updater.param_filter.completed
    assert updater._shard_p2p_unified_driver.schedule is None

    # 2) Explicitly pre-bound dense-only plan reuses existing binding (no re-bind) and rejects pre-write.
    engine_calls.clear()
    updater._shard_p2p_unified_source = _FakeSource()
    updater._shard_p2p_unified_driver.schedule = object()
    updater._shard_p2p_unified_has_fallback_experts = False
    with pytest.raises(RuntimeError, match="every fused routed expert"):
        updater.update_weights()
    assert engine_calls == expected_session and bind_calls == [1]
    assert direct_writes == [] and native_writes == [] and updater.weight_version == 0
    assert "rollout" not in updater.param_filter.completed
    assert updater._shard_p2p_unified_driver.schedule is None


def test_dense_replicated_prepare_and_submit_failure_releases_shm_segments(monkeypatch) -> None:
    """Unsent same-node dense replicated packets unlink their /dev/shm segments on submit/prepare
    failure without consuming already-submitted packets owned by the receiver."""
    import base64
    import gc
    import io
    from multiprocessing.reduction import ForkingPickler

    wu = _load_weight_update_module()
    deserialized: list[str] = []

    class _ShmSerializer:
        @staticmethod
        def serialize(obj, output_str: bool = False):
            buf = io.BytesIO()
            ForkingPickler(buf).dump(obj)
            raw = buf.getvalue()
            return base64.b64encode(raw).decode("ascii") if output_str else raw

        @staticmethod
        def deserialize(data):
            obj = ForkingPickler.loads(base64.b64decode(data) if isinstance(data, str) else data)
            deserialized.append(data)
            return obj

    monkeypatch.setattr(wu, "MultiprocessingSerializer", _ShmSerializer)

    # 1) Submit failure after packet 0 releases unsent packets 1..2 while packet 0 remains readable.
    src_tensors = [torch.full((4,), float(i)) for i in range(3)]
    packets = [[wu._serialize_payload({"flattened_tensor": t, "metadata": []}) for _ in range(2)] for t in src_tensors]
    assert all(t.is_shared() for t in src_tensors)
    waited_refs, submitted = [], []

    class _FailingEngine:
        class _Remote:
            @staticmethod
            def remote(*, serialized_named_tensors, load_format):
                if len(submitted) == 1:
                    raise RuntimeError("local Ray submit failed")
                submitted.append(serialized_named_tensors)
                return f"ref-{len(submitted) - 1}"

        update_weights_from_tensor = _Remote()

    upd = wu.FSDPTurboUpdateWeight.__new__(wu.FSDPTurboUpdateWeight)
    upd._ipc_engine = _FailingEngine()
    upd._wait_chunk_refs = lambda refs: waited_refs.extend(refs) or None
    with pytest.raises(RuntimeError, match="local Ray submit failed"):
        upd._submit_chunk_to_engine(packets)
    del src_tensors
    gc.collect()
    assert waited_refs == ["ref-0"] and deserialized == [*packets[1], *packets[2]]
    for unsent in packets[1:]:
        with pytest.raises(RuntimeError, match="unable to open shared memory|No such file"):
            ForkingPickler.loads(base64.b64decode(unsent[0]))
    received = [ForkingPickler.loads(base64.b64decode(slot)) for slot in submitted[0]]
    for slot_data in received:
        torch.testing.assert_close(slot_data["flattened_tensor"], torch.zeros(4))
    del received, slot_data
    gc.collect()
    with pytest.raises(RuntimeError, match="unable to open shared memory|No such file"):
        ForkingPickler.loads(base64.b64decode(submitted[0][0]))

    # 2) Mid-prepare failure (ENOSPC on slot 3 of 4) on dense gather source releases slots 1..2.
    deserialized.clear()
    ser_calls, orig_ser = [0], _ShmSerializer.serialize

    def _flaky_ser(obj, output_str: bool = False):
        ser_calls[0] += 1
        if ser_calls[0] == 3:
            raise OSError("No space left on device")
        return orig_ser(obj, output_str=output_str)

    monkeypatch.setattr(wu.MultiprocessingSerializer, "serialize", staticmethod(_flaky_ser))
    monkeypatch.setattr(
        wu,
        "FlattenedTensorBucket",
        lambda named_tensors: SimpleNamespace(
            get_flattened_tensor=lambda: named_tensors[0][1], get_metadata=lambda: []
        ),
    )
    monkeypatch.setattr(wu.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(
        wu,
        "raise_if_any_rank_failed",
        lambda err, _g, msg: (_ for _ in ()).throw(RuntimeError(f"{msg}: {err}")) if err else None,
    )
    upd._ipc_gather_group, upd._ipc_gather_src = object(), 0
    prep_tensor = torch.ones(4)
    with pytest.raises(RuntimeError, match="No space left on device"):
        upd._prepare_chunk_for_engine(
            [("layers.0.self_attn.q_conv1d.weight", prep_tensor)], torch.device("cpu"), replicated=True
        )
    assert prep_tensor.is_shared() and len(deserialized) == 2
    probe = deserialized[0]
    del prep_tensor
    gc.collect()
    with pytest.raises(RuntimeError, match="unable to open shared memory|No such file"):
        ForkingPickler.loads(base64.b64decode(probe))

    # 3) Dense double-window: chunk 0 ACK failure releases already-prepared chunk 1 packets.
    deserialized.clear()
    monkeypatch.setattr(wu.MultiprocessingSerializer, "serialize", staticmethod(orig_ser))
    monkeypatch.setattr(wu, "get_gloo_group", lambda: None)
    monkeypatch.setattr(wu, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(wu.dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(
        wu, "_iter_weight_chunks", lambda *_a, **_k: iter([[("a", torch.zeros(4))], [("b", torch.ones(4))]])
    )
    m_dense = nn.Module()
    m_dense.p = nn.Parameter(torch.ones(4))
    d_args = SimpleNamespace(
        train_backend="fsdp_turbo",
        qwen_ple_skip_frozen_sync=False,
        sglang_dtype="bfloat16",
        offload_rollout=False,
        update_weight_buffer_size=1 << 20,
        use_shard_p2p_weight_sync=False,
    )
    d_upd = wu.FSDPTurboUpdateWeight(d_args, m_dense)
    dw_received: list[list[str]] = []

    def _dw_remote(*, serialized_named_tensors, **_k):
        dw_received.append(serialized_named_tensors)
        return "ref-0"

    def _dw_finish(_pending):
        for pkt in dw_received:
            slots = [ForkingPickler.loads(base64.b64decode(s)) for s in pkt]
            for s in slots:
                torch.testing.assert_close(s["flattened_tensor"], torch.zeros(4))
            del slots, s
        return "chunk 0 engine load failed"

    d_upd._ipc_engine = SimpleNamespace(update_weights_from_tensor=SimpleNamespace(remote=_dw_remote))
    d_upd._ipc_gather_group, d_upd._ipc_gather_src, d_upd._ipc_same_node = object(), 0, True
    d_upd._call_engines = lambda *_a, **_k: None
    d_upd._resolve_expert_sync_mode = lambda: False
    d_upd._select_shard_p2p_mode = lambda: "native"
    d_upd._finish_chunk = _dw_finish
    d_upd._check_errors = lambda err: (_ for _ in ()).throw(RuntimeError(err)) if err else None
    with pytest.raises(RuntimeError, match="chunk 0 engine load failed"):
        d_upd.update_weights()
    assert len(dw_received) == 1 and len(deserialized) == 4
    gc.collect()
    for probe in (dw_received[0][0], deserialized[0]):
        with pytest.raises(RuntimeError, match="unable to open shared memory|No such file"):
            ForkingPickler.loads(base64.b64decode(probe))


def test_glm5_next_multimodal_grpo_log_probs_loss_parity_and_visual_eval() -> None:
    torch.manual_seed(123)
    temp, cpu = 0.7, torch.device("cpu")

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="glm5_next", image_token_id=9, text_config=SimpleNamespace(eos_token_id=15)
            )
            self.model = nn.Module()
            self.model.visual = nn.Linear(4, 6, bias=False).to(torch.bfloat16)
            self.model.visual.weight.requires_grad_(False)
            self.model.visual.eval()
            self.embed, self.lm_head = nn.Embedding(16, 6), nn.Linear(6, 16, bias=False)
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
            self.forbid_mm_types, self.seen, self.head_shapes = True, [], []
            self.lm_head.register_forward_hook(lambda _m, inp, _o: self.head_shapes.append(tuple(inp[0].shape)))

        def forward(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None, **kw):
            if self.forbid_mm_types:
                assert "mm_token_type_ids" not in kw
            self.seen.append((None if pixel_values is None else pixel_values.dtype, image_grid_thw))
            h = self.embed(input_ids)
            if pixel_values is not None:
                pv = pixel_values.to(self.model.visual.weight.dtype)
                h = h + self.model.visual(pv).float().mean(0, keepdim=True).unsqueeze(0)
            return SimpleNamespace(logits=self.lm_head(h))

    stub = _Stub()
    wrapped = nn.Module()
    wrapped.model, wrapped.forward = stub, stub.forward
    wrapped.train()
    stub.model.visual.eval()

    tokens = [torch.tensor([1, 9, 2, 3, 4, 5]), torch.tensor([2, 9, 6, 7, 8, 10])]
    pixels, grids = [torch.randn(2, 4), torch.randn(3, 4)], [torch.tensor([[1, 2, 2]]), torch.tensor([[1, 2, 3]])]
    rd = {
        "tokens": tokens,
        "total_lengths": [6, 6],
        "response_lengths": [3, 4],
        "loss_masks": [torch.tensor([1.0, 1.0, 1.0]), torch.tensor([1.0, 1.0, 0.0, 1.0])],
        "advantages": [torch.tensor([0.5, 0.5, 0.5]), torch.tensor([-0.4, -0.4, -0.4, -0.4])],
        "rollout_log_probs": [torch.tensor([-2.5, -2.6, -2.7]), torch.tensor([-2.8, -2.9, -3.0, -3.1])],
        "multimodal_train_inputs": [{"pixel_values": pixels[i], "image_grid_thw": grids[i]} for i in range(2)],
    }

    with torch.no_grad():
        ids = torch.stack(tokens)
        dlogits = stub(ids, pixel_values=torch.cat(pixels).to(torch.bfloat16), image_grid_thw=torch.cat(grids)).logits
        dg = torch.log_softmax(dlogits[:, :-1].float() / temp, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        ref_lps = [dg[0, 2:5], dg[1, 1:5]]

    stub.seen.clear()
    stub.head_shapes.clear()
    recomputed = compute_rollout_log_probs(wrapped, rd, microbatches=[[0, 1]], device=cpu, temperature=temp)
    torch.testing.assert_close(recomputed[0], ref_lps[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(recomputed[1], ref_lps[1], atol=1e-5, rtol=1e-5)
    assert stub.model.visual.training is False and stub.head_shapes[-1] == (1, 7, 6)
    assert stub.seen[-1][0] == torch.bfloat16 and torch.equal(stub.seen[-1][1], torch.cat(grids))

    rd["log_probs"] = recomputed
    args = SimpleNamespace(
        use_rollout_logprobs=False,
        use_rollout_entropy=True,
        rollout_temperature=temp,
        eps_clip=0.2,
        eps_clip_high=0.28,
        eps_clip_c=None,
        advantage_estimator="grpo",
        calculate_per_token_loss=True,
        get_mismatch_metrics=True,
    )
    wrapped.zero_grad()
    loss, m = grpo_microbatch_loss(wrapped, args, rd, [0, 1], cpu, step_sample_count=2.0, step_token_count=6.0)
    loss.backward()
    assert stub.model.visual.training is False and {"train_rollout_prob_abs_max", "entropy_loss"} <= m.keys()
    gh_sel, ge_sel = stub.lm_head.weight.grad.detach().clone(), stub.embed.weight.grad.detach().clone()

    set_sft_model_options(stub, SFTModelOptions())
    stub.forbid_mm_types = False
    wrapped.zero_grad()
    dloss, dm = grpo_microbatch_loss(wrapped, args, rd, [0, 1], cpu, step_sample_count=2.0, step_token_count=6.0)
    dloss.backward()
    torch.testing.assert_close(loss.detach(), dloss.detach(), atol=1e-5, rtol=1e-5)
    assert m["entropy_loss"] == pytest.approx(dm["entropy_loss"], abs=1e-5)
    torch.testing.assert_close(gh_sel, stub.lm_head.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ge_sel, stub.embed.weight.grad, atol=1e-5, rtol=1e-5)


def test_glm5_rl_chunk_rows_and_microbatch_cap(monkeypatch) -> None:
    assert resolve_glm5_ce_chunk_rows(SimpleNamespace(sft_chunked_logits=False, log_probs_chunk_size=1024)) == 1024
    assert resolve_glm5_ce_chunk_rows(SimpleNamespace(sft_chunked_logits=False, log_probs_chunk_size=-1)) == 4096
    try:
        from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in ("ray", "sglang", "megatron", "fsdp_turbo", "transfer_queue"):
            pytest.skip(f"Missing optional runtime dependency: {exc.name}")
        raise

    actor = FSDPTurboTrainRayActor.__new__(FSDPTurboTrainRayActor)
    actor.args = SimpleNamespace(loss_type="policy_loss", micro_batch_size=1)
    actor._sft_options, actor._rl_train_packing = SFTModelOptions(force_micro_batch_size_in_rl=True), None
    actor.turbo = SimpleNamespace(
        config=SimpleNamespace(relax_performance=SimpleNamespace(use_packing=False, sft_length_sorted_rounds=False))
    )
    monkeypatch.setattr("torch.distributed.get_world_size", lambda *a, **k: 1)
    monkeypatch.setattr("torch.distributed.all_gather_object", lambda out, obj, **k: out.__setitem__(0, obj))
    monkeypatch.setattr("relax.backends.fsdp_turbo.actor.get_gloo_group", lambda: None)
    assert actor._aligned_microbatches([512, 512, 512], max_tokens=4096) == [[0], [1], [2]]


def _partial_dtensor_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Partial

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        wu = _load_weight_update_module()
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
        local = torch.full((4,), 1024.25 if rank == 0 else -1023.75, dtype=torch.float32)
        dt = DTensor.from_local(local, mesh, (Partial(),), shape=(4,), stride=(1,), run_check=False)
        out = wu._materialize_dtensor_for_sync(dt, torch.device("cpu"), torch.bfloat16, cast=True)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out, torch.full((4,), 0.5, dtype=torch.bfloat16))
    finally:
        dist.destroy_process_group()


def test_partial_dtensor_reduces_in_fp32_before_bf16_cast(tmp_path: Path) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_partial_dtensor_worker, args=(2, str(tmp_path / "gloo_partial")), nprocs=2, join=True)
