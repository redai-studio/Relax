# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU/Gloo tests for fusion groups, delta admission factory, and Bridge
projection."""

from __future__ import annotations

import socket
from contextlib import closing
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from relax.backends.megatron.weight_update.delta_weight_sync.factory import delta_sync_config
from relax.backends.megatron.weight_update.delta_weight_sync.projection import (
    _ProbeGroup,
    build_export_index,
)
from relax.backends.megatron.weight_update.fusion import fusion_groups


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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
    groups = fusion_groups(names, extra_fused_groups=((".custom_a.", ".custom_b."),))
    assert groups == (
        ("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", "model.layers.0.self_attn.q_a_proj.weight"),
        ("model.layers.1.attn.wkv.weight", "model.layers.1.attn.wq_a.weight"),
        ("model.layers.2.compressor.wgate.weight", "model.layers.2.compressor.wkv.weight"),
        ("model.layers.3.custom_a.weight", "model.layers.3.custom_b.weight"),
    )


def test_delta_sync_config_admission_rules():
    base = SimpleNamespace(
        memory_weight_sync_config={"transport": "nccl_socket"},
        fully_async=True,
        hybrid=False,
        use_megatron_fsdp=False,
        bf16=True,
        sglang_dtype="auto",
        megatron_to_hf_mode="bridge",
        use_lora=False,
        lora_rank=0,
        sglang_speculative_algorithm=None,
        mtp_num_layers=0,
        rollout_external=False,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_config=None,
    )
    assert delta_sync_config(base, None) is not None
    assert delta_sync_config(base, {"quant_method": "fp8"}) is None

    no_cfg = SimpleNamespace(**{**base.__dict__, "memory_weight_sync_config": None})
    assert delta_sync_config(no_cfg, None) is None

    fsdp = SimpleNamespace(**{**base.__dict__, "use_megatron_fsdp": True})
    assert delta_sync_config(fsdp, None) is None

    pp2 = SimpleNamespace(**{**base.__dict__, "sglang_pp_size": 2})
    assert delta_sync_config(pp2, None) is None


class _LinearIdentityMapping:
    hf_param = "model.layers.0.linear.weight"
    allow_hf_name_mismatch = False
    is_expert = False
    tp_group = None
    etp_group = None
    ep_group = None
    pp_group = None

    def megatron_to_hf(self, weight, module):
        return {self.hf_param: weight}


class PLENGramEmbeddingMapping:
    hf_param = "model.ple.shard_0.weight"
    allow_hf_name_mismatch = False
    is_expert = False
    tp_group = None
    etp_group = None
    ep_group = None
    pp_group = None


def test_build_export_index_skips_frozen_ple_and_falls_back_on_trainable_ple(monkeypatch):
    from megatron.core import parallel_state as mpu

    port = _free_port()
    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        gloo_group = dist.new_group(ranks=[0], backend="gloo")
        monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: gloo_group)
        monkeypatch.setattr(mpu, "get_expert_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(mpu, "get_expert_tensor_parallel_world_size", lambda: 1)

        w = torch.zeros((4, 4), dtype=torch.bfloat16)
        ple = torch.zeros((4, 4), dtype=torch.bfloat16)
        linear_task = SimpleNamespace(
            global_param_name="decoder.layers.0.linear.weight",
            mapping=_LinearIdentityMapping(),
            megatron_module=SimpleNamespace(config=SimpleNamespace()),
            param_weight=w,
        )
        ple_task = SimpleNamespace(
            global_param_name="decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight",
            mapping=PLENGramEmbeddingMapping(),
            megatron_module=SimpleNamespace(config=SimpleNamespace()),
            param_weight=ple,
        )
        bridge = SimpleNamespace(get_conversion_tasks=lambda _m: [linear_task, ple_task])
        schema = {
            "model.layers.0.linear.weight": ((4, 4), torch.bfloat16),
            "model.ple.shard_0.weight": ((4, 4), torch.bfloat16),
        }

        # Trainable PLE is tagged with is_ple=True for TP-coordinated shard streaming.
        index_trainable = build_export_index(
            bridge,
            [],
            {},
            metadata_group=gloo_group,
            postprocess=lambda _n, out: out,
            postprocess_preserves_bits=lambda _n, _hf: True,
            native_schema=schema,
        )
        assert [r.megatron_name for r in index_trainable] == [
            "decoder.layers.0.linear.weight",
            "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight",
        ]
        assert index_trainable[0].is_ple is False
        assert index_trainable[1].is_ple is True

        # Frozen PLE in frozen_rows is cleanly skipped while linear parameter is indexed.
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
        assert len(index) == 1
        assert index[0].megatron_name == "decoder.layers.0.linear.weight"
        assert index[0].slots == [("model.layers.0.linear.weight", (4, 4))]
    finally:
        dist.destroy_process_group()


def test_probe_group_basics():
    grp = _ProbeGroup(size=4, rank=2)
    assert grp.size() == 4
    assert grp.rank() == 2


def test_real_nan_update_is_rejected_not_dropped():
    from relax.backends.megatron.weight_update.delta_weight_sync.projection import (
        McoreParamExport,
        ShardSpec,
        mcore_hf_delta_entry,
    )

    param = torch.zeros((2, 2), dtype=torch.bfloat16)
    rec = McoreParamExport(
        megatron_name="decoder.layers.0.linear.weight",
        param=param,
        spec=ShardSpec(full_shape=(2, 2)),
        probe=_LinearIdentityMapping(),
        module=None,
        slots=[("model.layers.0.linear.weight", (2, 2))],
        local_hf_ranges={"model.layers.0.linear.weight": (0, 4)},
    )
    lidx = torch.tensor([0, 1], dtype=torch.int64)
    lval = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="real NaN update"):
        mcore_hf_delta_entry(rec, 0, lidx, lval, {})


def test_collect_frozen_hf_names_independent_of_param_filter_active():
    from relax.backends.megatron.weight_update.delta_weight_sync.source import BridgeShardSource

    ple_name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    conv = SimpleNamespace(
        _lookup_task=lambda _n: (ple_name, None),
        _lookup_mapping=lambda _n: (ple_name, PLENGramEmbeddingMapping()),
    )
    iterator = SimpleNamespace(
        _bridge_converter=conv,
        host_ple_sources={f"module.module.{ple_name}": ple_name},
    )
    # param_filter.active is False during the initial seed step, yet patterns exclude PLE.
    inactive_filter = SimpleNamespace(
        active=False,
        patterns=("per_layer_embedding.ple_embedding.ngram_embedding.weight",),
        should_skip=lambda _n: False,
    )
    src = BridgeShardSource(iterator, param_filter=inactive_filter)
    src.schema = {"model.ple.shard_0.weight": ((4, 4), torch.bfloat16)}
    src.frozen_rows = frozenset({ple_name})
    assert src._collect_frozen_hf_names(None, src.frozen_rows) == frozenset({"model.ple.shard_0.weight"})
    assert src._collect_frozen_hf_names(None) == frozenset({"model.ple.shard_0.weight"})
