# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU/Gloo tests for fusion groups, delta admission factory, and Bridge
projection."""

from __future__ import annotations

import socket
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter
from relax.backends.megatron.weight_update.delta_weight_sync.factory import (
    delta_sync_config,
    validate_fully_async_inference_topology,
)
from relax.backends.megatron.weight_update.delta_weight_sync.projection import (
    McoreParamExport,
    ShardSpec,
    _ProbeGroup,
    build_export_index,
    mcore_hf_delta_entry,
)
from relax.backends.megatron.weight_update.delta_weight_sync.source import BridgeShardSource
from relax.backends.megatron.weight_update.fusion import fusion_groups


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _base_args(**overrides) -> SimpleNamespace:
    fields = dict(
        memory_weight_sync_config={"transport": "nccl_socket"},
        fully_async=True,
        hybrid=False,
        use_megatron_fsdp=False,
        bf16=True,
        sglang_dtype="auto",
        sglang_quantization=None,
        megatron_to_hf_mode="bridge",
        lora_rank=0,
        sglang_speculative_algorithm=None,
        mtp_num_layers=0,
        rollout_external=False,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_attn_dp_size=1,
        rollout_num_gpus_per_engine=2,
        sglang_config=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _resolved_cfg(groups: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(models=[SimpleNamespace(engine_groups=groups, resolve=lambda _a: None)])


def test_fusion_groups_pairs_mla_dsv4_and_declared_groups():
    names = [
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.1.attn.wq_a.weight",
        "model.layers.1.attn.wkv.weight",
        "model.layers.2.compressor.wkv.weight",
        "model.layers.2.compressor.wgate.weight",
        "model.layers.3.custom_a.weight",
        "model.layers.3.custom_b.weight",
        "model.layers.3.standalone.weight",
    ]
    assert fusion_groups(names, extra_fused_groups=((".custom_a.", ".custom_b."),)) == (
        ("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", "model.layers.0.self_attn.q_a_proj.weight"),
        ("model.layers.1.attn.wkv.weight", "model.layers.1.attn.wq_a.weight"),
        ("model.layers.2.compressor.wgate.weight", "model.layers.2.compressor.wkv.weight"),
        ("model.layers.3.custom_a.weight", "model.layers.3.custom_b.weight"),
    )


@pytest.mark.parametrize(
    ("overrides", "quant_cfg", "expected"),
    [
        ({}, None, True),
        ({"memory_weight_sync_config": None}, None, False),
        ({}, {"quant_method": "fp8"}, False),
        ({"use_megatron_fsdp": True}, None, False),
        ({"sglang_dp_size": 2}, None, False),
        ({"sglang_attn_dp_size": 2}, None, False),
        ({"sglang_quantization": "fp8"}, None, False),
        ({"use_shard_p2p_weight_sync": True}, None, False),
        ({"sglang_pp_size": 2, "use_shard_p2p_weight_sync": True}, None, False),
    ],
)
def test_delta_sync_config_cli_admission(overrides, quant_cfg, expected):
    assert (delta_sync_config(_base_args(**overrides), quant_cfg) is not None) is expected


def test_sglang_delta_sync_requested_matches_static_eligibility(monkeypatch):
    import sys
    from types import ModuleType

    from relax.backends.sglang.sglang_engine import _delta_sync_requested

    assert _delta_sync_requested(_base_args(), True) is True
    assert _delta_sync_requested(_base_args(), False) is False
    assert _delta_sync_requested(_base_args(sglang_attn_dp_size=2), True, {"attn_dp_size": 1}) is True
    assert _delta_sync_requested(_base_args(sglang_attn_dp_size=1), True, {"attn_dp_size": 2}) is False
    for overrides in (
        {"fully_async": False},
        {"hybrid": True},
        {"use_megatron_fsdp": True},
        {"lora_rank": 8},
        {"mtp_num_layers": 1},
        {"sglang_attn_dp_size": 2},
        {"megatron_to_hf_mode": "raw"},
    ):
        assert _delta_sync_requested(_base_args(**overrides), True) is False
    stub_device = ModuleType("relax.utils.device")
    monkeypatch.setitem(sys.modules, "relax.utils.device", stub_device)
    monkeypatch.setattr("relax.utils.device", stub_device)
    assert _delta_sync_requested(_base_args(memory_weight_sync_config=None), True) is False
    assert _delta_sync_requested(_base_args(), True) is True
    stub_device.is_npu_available = True
    assert _delta_sync_requested(_base_args(), True) is False


@pytest.mark.parametrize(
    ("overrides", "quant_cfg"),
    [
        ({"sglang_pp_size": 2}, None),
        ({"sglang_pp_size": 2, "megatron_to_hf_mode": "raw"}, None),
        ({"sglang_pp_size": 2}, {"quant_method": "fp8"}),
        ({"sglang_pp_size": 2, "use_megatron_fsdp": True}, None),
        ({"sglang_pp_size": 2, "sglang_dtype": "float16"}, None),
        ({"sglang_pp_size": 2, "lora_rank": 8}, None),
    ],
)
def test_delta_sync_config_cli_pp_fails_fast(overrides, quant_cfg):
    with pytest.raises(ValueError, match="pipeline parallelism"):
        delta_sync_config(_base_args(**overrides), quant_cfg)


def test_delta_sync_config_yaml_overrides_and_effective_tp(tmp_path, monkeypatch):
    import relax.distributed.ray.rollout as rollout_mod

    cfg_path = tmp_path / "delta.json"
    cfg_path.write_text('{"transport": "gloo"}\n', encoding="utf-8")

    bad_pp = SimpleNamespace(worker_type="regular", overrides={"pp_size": 2}, num_gpus_per_engine=4)
    dp_grp = SimpleNamespace(worker_type="regular", overrides={"dp_size": 2}, num_gpus_per_engine=4)
    for groups in ([bad_pp], [dp_grp, bad_pp], [bad_pp, dp_grp]):
        with patch.object(rollout_mod, "_resolve_sglang_config", return_value=_resolved_cfg(groups)):
            with pytest.raises(ValueError, match="pipeline parallelism"):
                delta_sync_config(_base_args(sglang_config="dummy.yaml"), None)

    tp_mismatch = SimpleNamespace(worker_type="regular", overrides={"tp_size": 1}, num_gpus_per_engine=2)
    with patch.object(rollout_mod, "_resolve_sglang_config", return_value=_resolved_cfg([tp_mismatch])):
        with pytest.raises(ValueError, match="tp_size"):
            delta_sync_config(_base_args(sglang_config="dummy.yaml"), None)

    # CLI PP2 overridden to YAML pp_size=1 without explicit tp_size computes effective tp=gpus//1=2 (admitted).
    args = _base_args(
        memory_weight_sync_config=str(cfg_path),
        sglang_pp_size=2,
        sglang_dtype="float16",
        sglang_speculative_algorithm="EAGLE",
        sglang_config="dummy.yaml",
    )
    ok_grp = SimpleNamespace(
        worker_type="regular",
        num_gpus_per_engine=2,
        overrides={"pp_size": 1, "dtype": "bfloat16", "speculative_algorithm": None},
    )
    monkeypatch.setattr(rollout_mod, "_resolve_sglang_config", lambda _a: _resolved_cfg([ok_grp]))
    assert validate_fully_async_inference_topology(args) is not None and delta_sync_config(args, None) is not None

    for reject_override in (
        {"pp_size": 1, "dp_size": 2},
        {"pp_size": 1, "attn_dp_size": 2},
        {"pp_size": 1, "dtype": "float16"},
        {"pp_size": 1, "dtype": "bfloat16", "quantization": "fp8"},
        {"pp_size": 1, "dtype": "bfloat16", "speculative_algorithm": "EAGLE"},
    ):
        grp = SimpleNamespace(worker_type="regular", num_gpus_per_engine=2, overrides=reject_override)
        monkeypatch.setattr(rollout_mod, "_resolve_sglang_config", lambda _a, g=grp: _resolved_cfg([g]))
        assert delta_sync_config(args, None) is None


class _LinearIdentityMapping:
    hf_param = "model.layers.0.linear.weight"
    allow_hf_name_mismatch = is_expert = False
    tp_group = etp_group = ep_group = pp_group = None

    def megatron_to_hf(self, weight, module):
        return {self.hf_param: weight}


class _GatedMLPTP2Mapping:
    hf_param = {"gate": "model.layers.0.mlp.gate_proj.weight", "up": "model.layers.0.mlp.up_proj.weight"}
    allow_hf_name_mismatch = is_expert = False
    etp_group = ep_group = pp_group = None

    def __init__(self, tp_group) -> None:
        self.tp_group = tp_group

    def megatron_to_hf(self, weight, module):
        chunks = torch.chunk(weight, 2, dim=0)
        gate_parts = [torch.full_like(chunks[0], float("nan")) for _ in range(self.tp_group.size())]
        up_parts = [torch.full_like(chunks[1], float("nan")) for _ in range(self.tp_group.size())]
        gate_parts[self.tp_group.rank()], up_parts[self.tp_group.rank()] = chunks[0], chunks[1]
        return {self.hf_param["gate"]: torch.cat(gate_parts, dim=0), self.hf_param["up"]: torch.cat(up_parts, dim=0)}


class PLENGramEmbeddingMapping:
    hf_param = "model.ple.shard_0.weight"
    allow_hf_name_mismatch = is_expert = False
    tp_group = etp_group = ep_group = pp_group = None


def test_build_export_index_skips_frozen_ple_and_tags_trainable_ple(monkeypatch):
    from megatron.core import parallel_state as mpu

    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1)
    try:
        gloo_group = dist.new_group(ranks=[0], backend="gloo")
        monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: gloo_group)
        monkeypatch.setattr(mpu, "get_expert_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(mpu, "get_expert_tensor_parallel_world_size", lambda: 1)

        linear_task = SimpleNamespace(
            global_param_name="decoder.layers.0.linear.weight",
            mapping=_LinearIdentityMapping(),
            megatron_module=SimpleNamespace(config=SimpleNamespace()),
            param_weight=torch.zeros((4, 4), dtype=torch.bfloat16),
        )
        ple_task = SimpleNamespace(
            global_param_name="decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight",
            mapping=PLENGramEmbeddingMapping(),
            megatron_module=SimpleNamespace(config=SimpleNamespace()),
            param_weight=torch.zeros((4, 4), dtype=torch.bfloat16),
        )
        bridge = SimpleNamespace(get_conversion_tasks=lambda _m: [linear_task, ple_task])
        schema = {
            "model.layers.0.linear.weight": ((4, 4), torch.bfloat16),
            "model.ple.shard_0.weight": ((4, 4), torch.bfloat16),
        }

        index_trainable = build_export_index(
            bridge,
            [],
            {},
            metadata_group=gloo_group,
            postprocess=lambda _n, out: out,
            postprocess_preserves_bits=lambda _n, _hf: True,
            native_schema=schema,
        )
        assert [r.megatron_name for r in index_trainable] == [linear_task.global_param_name]
        assert index_trainable[0].slots == [("model.layers.0.linear.weight", (4, 4))]

        index = build_export_index(
            bridge,
            [],
            {},
            metadata_group=gloo_group,
            postprocess=lambda _n, out: out,
            postprocess_preserves_bits=lambda _n, _hf: True,
            native_schema=schema,
            frozen_rows=frozenset({ple_task.global_param_name}),
        )
        assert len(index) == 1 and index[0].megatron_name == "decoder.layers.0.linear.weight"
        assert index[0].slots == [("model.layers.0.linear.weight", (4, 4))]
    finally:
        dist.destroy_process_group()


def test_tp2_gated_mlp_projection_and_real_nan_rejection():
    # TP rank 1 owns rows 2..3 of gate_proj (4,4) and up_proj (4,4) inside local shard (4,4).
    rec = McoreParamExport(
        megatron_name="decoder.layers.0.mlp.linear_fc1.weight",
        param=torch.zeros((4, 4), dtype=torch.bfloat16),
        spec=ShardSpec(full_shape=(4, 4)),
        probe=_GatedMLPTP2Mapping(_ProbeGroup(size=2, rank=1)),
        module=None,
        slots=[("model.layers.0.mlp.gate_proj.weight", (4, 4)), ("model.layers.0.mlp.up_proj.weight", (4, 4))],
    )
    # Local flat 5 -> gate[3,1] (flat 13) = -0.0; local flat 10 -> up[2,2] (flat 10) = 7.5.
    _, _, counts, hf_idx, hf_val = mcore_hf_delta_entry(
        rec, torch.tensor([5, 10], dtype=torch.int64), torch.tensor([-0.0, 7.5], dtype=torch.bfloat16), {}
    )
    assert counts.tolist() == [1, 1] and hf_idx.tolist() == [13, 10]
    assert hf_val[0].view(torch.int16).item() == torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16).item()
    assert hf_val[1].item() == 7.5

    # Real NaN updates are rejected (both immediate raise and batched nan_flag).
    lin = McoreParamExport(
        megatron_name="decoder.layers.0.linear.weight",
        param=torch.zeros((2, 2), dtype=torch.bfloat16),
        spec=ShardSpec(full_shape=(2, 2)),
        probe=_LinearIdentityMapping(),
        module=None,
        slots=[("model.layers.0.linear.weight", (2, 2))],
        local_hf_ranges={"model.layers.0.linear.weight": (0, 4)},
    )
    lidx, lval = torch.tensor([0, 1], dtype=torch.int64), torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="real NaN update"):
        mcore_hf_delta_entry(lin, lidx, lval, {})
    nan_flag = torch.zeros(1, dtype=torch.bool)
    mcore_hf_delta_entry(lin, lidx, lval, {}, nan_flag=nan_flag)
    assert bool(nan_flag.item()) is True


def test_frozen_hf_names_cache_filter_override_and_gemma4_export_hook():
    ple_name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    conv = SimpleNamespace(
        _lookup_task=lambda _n: (ple_name, None), _lookup_mapping=lambda _n: (ple_name, PLENGramEmbeddingMapping())
    )
    seen: list[tuple[bool, tuple[str, ...]]] = []

    class _FakeIter:
        _bridge_converter = conv
        host_ple_sources = {f"module.module.{ple_name}": ple_name}

        def __init__(self) -> None:
            self.param_filter = SimpleNamespace(active=False, patterns=())

        def get_hf_weight_chunks(self, _shards, *, backup_done=None):
            seen.append((self.param_filter.active, tuple(self.param_filter.patterns)))
            yield []

    dcs_filter = SimpleNamespace(active=True, patterns=("ngram_embedding.weight",), should_skip=lambda _n: False)
    it = _FakeIter()
    src = BridgeShardSource(it, param_filter=dcs_filter)
    src.schema = {"model.ple.shard_0.weight": ((4, 4), torch.bfloat16)}
    src.frozen_rows = frozenset({ple_name})
    assert src._collect_frozen_hf_names(None, src.frozen_rows) == frozenset({"model.ple.shard_0.weight"})

    # Empty cached _frozen_hf_names never re-runs _collect_frozen_hf_names.
    src._frozen_hf_names = frozenset()
    src._collect_frozen_hf_names = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("cache miss"))
    assert src.preserved_native_names() == set()

    list(src.native_chunks({}))
    assert seen[-1] == (True, ("ngram_embedding.weight",)) and it.param_filter.patterns == ()
    src.param_filter_override(active=False)
    try:
        list(src.seed({}))
        assert seen[-1] == (False, ("ngram_embedding.weight",))
        list(src.native_chunks({}))
        assert seen[-1] == (False, ("ngram_embedding.weight",))
    finally:
        src.param_filter_override(active=None)
    assert dcs_filter.active is True

    # FIX-07: Gemma4 hf_export_preserves_tensors=True preserves local-view fast path; plain bridges bind no hook.
    class _Gemma4Bridge:
        hf_export_preserves_tensors = True

        def maybe_modify_converted_hf_weight(self, *_a, **_kw):
            return {}

    bc = BridgeConverter.__new__(BridgeConverter)
    bc._model_export_hook = _Gemma4Bridge().maybe_modify_converted_hf_weight
    assert bc.local_hf_postprocess_preserves_bits("m", frozenset({"hf.w"})) is True

    bc_plain = BridgeConverter.__new__(BridgeConverter)
    bc_plain._args = SimpleNamespace(fully_async=True, hybrid=False, bf16=True, memory_weight_sync_config={})
    bc_plain._quantization_config = None
    bc_plain._model_export_hook = None
    bc_plain._bind_model_export_hook(SimpleNamespace(_model_bridge=SimpleNamespace(hf_export_preserves_tensors=False)))
    assert bc_plain._model_export_hook is None


def _aux_module_source_nan_worker(rank: int, port: int, result_q) -> None:
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        gloo = dist.new_group(backend="gloo")
        aux_mod = torch.nn.Module()
        aux_mod.register_parameter("alpha_pre", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)))
        aux_mod.register_parameter("alpha_post", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)))

        class _AuxProbe:
            def __call__(self, tensor, module):
                return {"hf.alpha": torch.cat([tensor, module.alpha_post], dim=0)}

            def megatron_to_hf(self, tensor, module):
                return self(tensor, module)

        rec = McoreParamExport(
            megatron_name="decoder.layers.0.alpha_pre",
            param=aux_mod.alpha_pre,
            spec=ShardSpec(full_shape=(2,), gather_group=gloo, contributes=True),
            probe=_AuxProbe(),
            module=aux_mod,
            slots=[("hf.alpha", (4,))],
            native_full_slots=frozenset({"hf.alpha"}),
            module_sources={"alpha_pre": "k_pre", "alpha_post": "k_post"},
        )
        # Also verify ordinary fusion group with module_sources=None never crashes on None.values().
        wkv_p = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        wgate_p = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))

        class _IdProbe:
            def __init__(self, hf_name: str) -> None:
                self._hf = hf_name

            def megatron_to_hf(self, tensor, _module):
                return {self._hf: tensor}

        fusion_recs = [
            McoreParamExport(
                megatron_name="decoder.layers.0.wkv",
                param=wkv_p,
                spec=ShardSpec(full_shape=(2,), gather_group=gloo, contributes=True),
                probe=_IdProbe("model.layers.0.compressor.wkv.weight"),
                module=torch.nn.Module(),
                slots=[("model.layers.0.compressor.wkv.weight", (2,))],
                module_sources=None,
            ),
            McoreParamExport(
                megatron_name="decoder.layers.0.wgate",
                param=wgate_p,
                spec=ShardSpec(full_shape=(2,), gather_group=gloo, contributes=True),
                probe=_IdProbe("model.layers.0.compressor.wgate.weight"),
                module=torch.nn.Module(),
                slots=[("model.layers.0.compressor.wgate.weight", (2,))],
                module_sources=None,
            ),
        ]
        fsrc = BridgeShardSource(SimpleNamespace(_hf_weight_fusion_groups=()))
        fsrc.schema = {
            "model.layers.0.compressor.wkv.weight": ((2,), torch.bfloat16),
            "model.layers.0.compressor.wgate.weight": ((2,), torch.bfloat16),
        }
        fsrc.index = fusion_recs
        fsrc.keys = ["k_wkv", "k_wgate"]
        fsrc.dtypes = [torch.bfloat16, torch.bfloat16]
        fsrc.output_dtypes = [torch.bfloat16, torch.bfloat16]
        fprev = {"k_wkv": torch.ones(2, dtype=torch.bfloat16), "k_wgate": torch.ones(2, dtype=torch.bfloat16)}
        # Unchanged fusion group with module_sources=None produces 0 chunks without AttributeError.
        assert (
            list(
                fsrc.chunks(
                    fprev,
                    fprev,
                    metadata_group=gloo,
                    device=torch.device("cpu"),
                    max_round_bytes=1 << 20,
                    staging_budget_bytes=1 << 20,
                )
            )
            == []
        )

        src = BridgeShardSource(SimpleNamespace(_hf_weight_fusion_groups=()))
        src.schema = {"hf.alpha": ((4,), torch.bfloat16)}
        src.index = [rec]
        src.keys = ["k_pre"]
        src.dtypes = [torch.bfloat16]
        src.output_dtypes = [torch.bfloat16]

        prev = {"k_pre": torch.ones(2, dtype=torch.bfloat16), "k_post": torch.ones(2, dtype=torch.bfloat16)}
        curr = {
            "k_pre": torch.ones(2, dtype=torch.bfloat16),
            "k_post": torch.tensor([float("nan"), 1.0], dtype=torch.bfloat16)
            if rank == 0
            else torch.ones(2, dtype=torch.bfloat16),
        }
        try:
            list(
                src.chunks(
                    curr,
                    prev,
                    metadata_group=gloo,
                    device=torch.device("cpu"),
                    max_round_bytes=1 << 20,
                    staging_budget_bytes=1 << 20,
                )
            )
            result_q.put((rank, "ok"))
        except Exception as exc:
            result_q.put((rank, f"{type(exc).__name__}: {exc}"))
    finally:
        dist.destroy_process_group()


def test_atomic_group_auxiliary_module_source_single_rank_nan_rejects_all_ranks():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_aux_module_source_nan_worker, args=(r, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    results = dict(q.get(timeout=5) for _ in range(2))
    assert all("ValueError" in results[r] and "Nonfinite" in results[r] for r in range(2)), results


class _OutputLayerMapping:
    allow_hf_name_mismatch = is_expert = False
    tp_group = etp_group = ep_group = pp_group = None

    def __init__(self, hf_name: str, *, require_real_module: bool = False, fail_if_used: bool = False):
        self.hf_param = hf_name
        self._require_real_module = require_real_module
        self._fail_if_used = fail_if_used

    def megatron_to_hf(self, weight, module):
        if self._fail_if_used:
            raise AssertionError("stale fallback mapping must not be used when registry lookup succeeds")
        if self._require_real_module:
            assert isinstance(module, torch.nn.Linear), f"expected real owning module, got {type(module)}"
        return {self.hf_param: weight}


def _pp2_tied_output_layer_worker(rank: int, port: int, result_q) -> None:
    from megatron.core import parallel_state as mpu

    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        gloo = dist.new_group(ranks=[0, 1], backend="gloo")
        tp_groups = [dist.new_group(ranks=[r], backend="gloo") for r in range(2)]
        tp_group = tp_groups[rank]
        mpu.get_pipeline_model_parallel_world_size = lambda: 2
        mpu.get_tensor_model_parallel_group = lambda: tp_group
        mpu.get_tensor_model_parallel_rank = lambda: 0
        mpu.get_data_parallel_rank = lambda with_context_parallel=False: 0
        mpu.get_expert_model_parallel_world_size = lambda: 1
        mpu.get_expert_tensor_parallel_world_size = lambda: 1

        embed = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16) if rank == 0 else None
        out_mod = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16) if rank == 1 else None
        model = [embed] if rank == 0 else [out_mod]

        # Simulate Megatron-Bridge skipping output_layer.weight when tie_word_embeddings=True on PP=2,
        # while BridgeConverter._bridge_task_map (Phase 2 fallback) retains output_layer.weight on PP1.
        embed_task = SimpleNamespace(
            global_param_name="embedding.word_embeddings.weight",
            mapping=_OutputLayerMapping("model.embed_tokens.weight"),
            megatron_module=embed,
            param_weight=embed.weight if embed is not None else None,
        )
        registry = SimpleNamespace(
            megatron_to_hf_lookup=lambda n: (
                _OutputLayerMapping("lm_head.weight", require_real_module=True) if n == "output_layer.weight" else None
            )
        )
        bridge = SimpleNamespace(
            get_conversion_tasks=lambda _m: [embed_task],
            _model_bridge=SimpleNamespace(mapping_registry=lambda: registry),
        )
        extra_local_tasks = (
            {
                "output_layer.weight": SimpleNamespace(
                    global_param_name="output_layer.weight",
                    mapping=_OutputLayerMapping("lm_head.weight", fail_if_used=True),
                    megatron_module=SimpleNamespace(config=SimpleNamespace()),
                    param_weight=out_mod.weight,
                ),
                # F20 regression: trainable PLE only present in extra_local_tasks on PP1 must not
                # append a mismatched placeholder row on PP0.
                "decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight": SimpleNamespace(
                    global_param_name="decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight",
                    mapping=SimpleNamespace(num_shards=2, pp_group=None, megatron_to_hf=lambda *_a: {}),
                    megatron_module=SimpleNamespace(config=SimpleNamespace()),
                    param_weight=torch.zeros((4, 4), dtype=torch.bfloat16),
                ),
            }
            if rank == 1
            else {}
        )
        schema = {
            "model.embed_tokens.weight": ((4, 4), torch.bfloat16),
            "lm_head.weight": ((4, 4), torch.bfloat16),
        }
        index = build_export_index(
            bridge,
            model,
            {},
            metadata_group=gloo,
            postprocess=lambda _n, out: out,
            postprocess_preserves_bits=lambda _n, _hf: True,
            native_schema=schema,
            extra_local_tasks=extra_local_tasks,
        )
        slots_by_name = {rec.megatron_name: rec.slots for rec in index}
        # Verify delta projection works on PP1's output_layer.weight.
        delta_ok = True
        if rank == 1:
            out_rec = next(r for r in index if r.megatron_name == "output_layer.weight")
            assert out_rec.module is out_mod
            slots, _, counts, pos, vals = mcore_hf_delta_entry(
                out_rec,
                torch.tensor([5], dtype=torch.int64),
                torch.tensor([3.0], dtype=torch.bfloat16),
                {},
            )
            delta_ok = (
                slots == [("lm_head.weight", (4, 4))]
                and counts.tolist() == [1]
                and pos.tolist() == [5]
                and vals.tolist() == [3.0]
            )
        result_q.put((rank, slots_by_name, delta_ok))
    finally:
        dist.destroy_process_group()


def test_pp2_tied_embeddings_extra_output_layer_task_projects_lm_head():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_pp2_tied_output_layer_worker, args=(r, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    results = {r: (slots, ok) for r, slots, ok in (q.get(timeout=5) for _ in range(2))}
    expected = {
        "embedding.word_embeddings.weight": [("model.embed_tokens.weight", (4, 4))],
        "output_layer.weight": [("lm_head.weight", (4, 4))],
    }
    for r in range(2):
        assert results[r][0] == expected
        assert results[r][1] is True
