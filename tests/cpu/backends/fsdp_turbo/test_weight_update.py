# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Tests for the fsdp_turbo colocated weight-sync dense stream helpers.

The dense stream (``_iter_weight_chunks``) must stay rank-consistent: every
rank walks the same parameters in the same order and applies the same
filters, or the ``full_tensor()`` collectives inside diverge and deadlock.
These tests pin the three filtering contracts that keep the walk aligned -
FP32 master weights cast to the engine dtype before the gather (with chunk
sizing counting the cast bytes, not the master bytes), frozen parameters
dropped only when every rank agrees, and PLE tables never entering the dense
stream - plus the fused-expert name contract, the offload retention gate that
keeps the frozen-weight skip off unless the engines provably keep their
weights across offload cycles, the per-slot padding of expert packets, the
pre-gather preparation-error exchange, and the per-stream timing
accumulator. The expert stream's coverage partition has its own suite in
``test_expert_sync_partition.py``.
"""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from relax.backends.fsdp_turbo import weight_update as wu


if TYPE_CHECKING:
    from pathlib import Path


def _param(name: str, tensor: torch.Tensor, requires_grad: bool = True):
    return name, torch.nn.Parameter(tensor, requires_grad=requires_grad)


def _chunks(params, buffer_size_bytes: int, target_dtype=None, skip_frozen=False, skip_experts=False):
    device = torch.device("cpu")
    chunks = list(
        wu._iter_weight_chunks(
            lambda: iter(params),
            buffer_size_bytes,
            device,
            target_dtype=target_dtype,
            skip_frozen=skip_frozen,
            skip_experts=skip_experts,
        )
    )
    return chunks


def test_dense_stream_casts_fp32_masters_to_engine_dtype_and_counts_cast_bytes():
    # FP32 masters (optimizer state) must reach the engine at the rollout
    # dtype; a missed cast doubles the all-gather volume, and counting the
    # master bytes instead of the cast bytes would mis-split the chunks.
    params = [
        _param(f"model.layers.{i}.self_attn.q_proj.weight", torch.tensor([float(i), 1.5, -2.0])) for i in range(3)
    ]

    chunks = _chunks(params, 15, target_dtype=torch.bfloat16)

    assert [len(chunk) for chunk in chunks] == [2, 1]
    for chunk in chunks:
        for name, tensor in chunk:
            assert tensor.dtype == torch.bfloat16
    # Values survive the cast; names lose the turbo-only "model." prefix.
    assert chunks[0][0][1].float().tolist() == [0.0, 1.5, -2.0]
    assert chunks[0][0][0] == "layers.0.self_attn.q_proj.weight"


def test_dense_stream_keeps_integer_params_at_their_dtype():
    # Buffers-like integer tensors are not floating point: casting them to
    # the engine dtype would corrupt their values. (skip_frozen stays off,
    # so the stream never reads requires_grad on this plain tensor.)
    params = [("model.layers.0.mlp.gate.weight", torch.tensor([1, 2, 3], dtype=torch.int64))]

    chunks = _chunks(params, 1024, target_dtype=torch.bfloat16)

    assert chunks[0][0][1].dtype == torch.int64


def _check_tiled_dense_gather(rank: int, rendezvous: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard
    from torch.distributed.tensor.debug import CommDebugMode

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        expected = torch.arange(35, dtype=torch.float32).reshape(5, 7) / 37
        shard = DTensor.from_local(
            expected.chunk(2)[rank].contiguous(),
            DeviceMesh("cpu", [0, 1]),
            [Shard(0)],
            shape=expected.shape,
            stride=expected.stride(),
            run_check=False,
        )
        with CommDebugMode() as comm:
            chunks = list(
                wu._iter_weight_chunks(
                    lambda: [("model.embed.weight", shard)], 64, torch.device("cpu"), gather_large_to_host=True
                )
            )
        # Gathering 140 bytes with a 64-byte cap requires at least three transfers.
        assert comm.get_total_counts() >= 3
        [[(name, result)]] = chunks
        assert name == "embed.weight"
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_dense_stream_tiles_uneven_row_shards_into_one_host_weight(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_check_tiled_dense_gather, args=((tmp_path / "dense").as_uri(),), nprocs=2)


def test_dense_singleton_can_avoid_a_second_vocab_allocation_before_host_copy() -> None:
    weight = torch.arange(16, dtype=torch.float32)[4:].view(3, 4)
    expected = weight.clone()
    tensors = [("embed.weight", weight)]
    staged = wu._flatten_weight_bucket(tensors, allow_view=True)
    direct = wu._flatten_weight_bucket(tensors, allow_view=False)

    # Only the path that takes a separate host copy may borrow the source storage.
    flat = staged.get_flattened_tensor()
    assert flat.data_ptr() == weight.data_ptr()
    received = wu.FlattenedTensorBucket(flattened_tensor=flat.clone(), metadata=staged.get_metadata())
    weight.zero_()
    for bucket in (received, direct):
        [(name, restored)] = bucket.reconstruct_tensors()
        assert name == "embed.weight"
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)


def test_dense_stream_skip_frozen_drops_frozen_params_only_when_requested():
    # Steady-state RL rounds re-send only trainable weights; the freeze
    # regexes are rank-identical so the collective walk stays aligned.
    frozen = _param("model.layers.0.embed_tokens.weight", torch.zeros(4), requires_grad=False)
    trainable = _param("model.layers.0.self_attn.q_proj.weight", torch.ones(4))

    kept = [name for chunk in _chunks([frozen, trainable], 1024, skip_frozen=True) for name, _ in chunk]
    everything = [name for chunk in _chunks([frozen, trainable], 1024) for name, _ in chunk]

    assert kept == ["layers.0.self_attn.q_proj.weight"]
    assert everything == ["layers.0.embed_tokens.weight", "layers.0.self_attn.q_proj.weight"]


def test_dense_stream_never_yields_ple_tables():
    # PLE tables stream as HF row shards on their own channel; entering the
    # dense stream would double-send them and break the shard accounting.
    ple = _param("model.layers.0.ple.ple_embedding.ngram_embedding.weight", torch.zeros(8, 4))
    dense = _param("model.layers.0.self_attn.q_proj.weight", torch.zeros(4, 4))

    kept = [name for chunk in _chunks([ple, dense], 1024) for name, _ in chunk]

    assert kept == ["layers.0.self_attn.q_proj.weight"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("layers.0.mlp.experts.gate_up_proj", True),
        ("layers.0.mlp.experts.down_proj", True),
        ("layers.0.mlp.experts.gate_up_proj.weight", False),
        ("layers.0.mlp.experts.down_proj.weight", False),
        ("layers.0.mlp.experts.gate_up_proj.lora_A", False),
        ("layers.0.mtp.0.mlp.experts.gate_up_proj", False),
        ("layers.0.mlp.experts.7.gate_proj.weight", False),
        ("layers.0.mlp.experts.7.up_proj.weight", False),
        ("layers.0.mlp.gate_proj.weight", False),
    ],
    ids=[
        "fused-gate-up",
        "fused-down",
        "fused-gate-up-suffixed",
        "fused-down-suffixed",
        "fused-gate-up-lora",
        "mtp-draft-layer",
        "per-expert-gate",
        "per-expert-up",
        "dense-gate",
    ],
)
def test_is_fused_expert_param_matches_fused_markers_and_excludes_mtp(name, expected):
    # The consumer (_iter_local_expert_chunks) accepts expert-stream names by
    # endswith, so the marker check must not be a substring: suffixed names
    # (gate_up_proj.weight, LoRA adapters) would be skipped by the dense
    # stream only to be rejected by the expert stream. MTP draft weights load
    # through SGLang's NEXTN path and per-expert names only exist on the
    # engine side; neither may take the fused expert stream.
    assert wu._is_fused_expert_param(name) is expected


def _mock_ple_collective(monkeypatch):
    # TorchAir can rebind torch.distributed.all_reduce during lazy initialization.
    dist = SimpleNamespace(ReduceOp=wu.dist.ReduceOp, all_reduce=lambda tensor, op=None, group=None: None)
    monkeypatch.setattr(wu, "dist", dist)
    monkeypatch.setattr(wu, "get_gloo_group", lambda: None)


def test_ple_stream_folds_pp_stage_into_tp_rank(monkeypatch):
    # A multi-stage engine group numbers its slots TP*PP, but the shard
    # mapping only depends on the TP position: without folding, every PP
    # stage >= 1 rank falls outside [0, tp_size) and never ships its shards.
    _mock_ple_collective(monkeypatch)
    table = torch.arange(128 * 4, dtype=torch.float32).reshape(128, 4)

    chunks = list(
        wu._iter_ple_weight_chunks(
            lambda: [("model.layers.0.ple.ple_embedding.ngram_embedding.weight", torch.nn.Parameter(table))],
            buffer_size_bytes=1 << 20,
            device=torch.device("cpu"),
            num_shards=4,
            group_rank=5,
            tp_size=4,
            initialized=True,
            dp_attention=False,
        )
    )

    # Rank 5 of a TP=4, PP=2 group is tp rank 1: shard 1 (rows 32..64).
    assert len(chunks) == 1
    name, tensor = chunks[0][0]
    assert name == "layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight"
    torch.testing.assert_close(tensor, table[32:64])


def test_ple_stream_uncovered_rank_sentinel_stays_empty(monkeypatch):
    # GenRM split ranks run the PLE stream with the sentinel group_rank=-1
    # and the initial tp size of 1. Python's modulo would fold -1 back to
    # rank 0 of a 1-way group, routing the whole-table range onto a rank with
    # no engine: it would stream every shard (pinned to device memory just
    # to discard it) and inflate the all-reduced round count for the whole
    # cluster.
    _mock_ple_collective(monkeypatch)

    chunks = list(
        wu._iter_ple_weight_chunks(
            lambda: [
                (
                    "model.layers.0.ple.ple_embedding.ngram_embedding.weight",
                    torch.nn.Parameter(torch.zeros(128, 4)),
                )
            ],
            buffer_size_bytes=1 << 20,
            device=torch.device("cpu"),
            num_shards=4,
            group_rank=-1,
            tp_size=1,
            initialized=True,
            dp_attention=False,
        )
    )

    assert chunks == []


def test_wsync_stage_accumulates_repeated_enters(monkeypatch):
    # Per-stream timing sums repeated enters under one key; a broken
    # accumulator would overwrite instead of add and under-report every
    # multi-chunk stream.
    clock = iter([0.0, 1.0, 1.0, 3.5])
    monkeypatch.setattr(wu.time, "perf_counter", lambda: next(clock))

    timings = {}
    with wu._wsync_stage(timings, "dense_stream_s"):
        pass
    with wu._wsync_stage(timings, "dense_stream_s"):
        pass

    assert timings == {"dense_stream_s": pytest.approx(3.5)}
    with wu._wsync_stage(None, "dense_stream_s"):
        pass
    assert timings == {"dense_stream_s": pytest.approx(3.5)}


def _retention_args(**overrides):
    args = SimpleNamespace(
        offload_rollout=False,
        qwen_ple_skip_frozen_sync=False,
        lora_adapter_mode=False,
        lora_rank=0,
        sglang_enable_weights_cpu_backup=False,
        sglang_config=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"offload_rollout": True}, False),
        ({"offload_rollout": True, "qwen_ple_skip_frozen_sync": True}, True),
        ({"offload_rollout": True, "sglang_enable_weights_cpu_backup": True}, True),
        ({"offload_rollout": True, "lora_adapter_mode": True, "lora_rank": 8}, True),
        ({"offload_rollout": True, "lora_adapter_mode": True}, False),
        ({"offload_rollout": True, "lora_rank": 8}, False),
        ({"offload_rollout": True, "sglang_enable_weights_cpu_backup": True, "sglang_config": "engines.yaml"}, False),
        ({"offload_rollout": True, "lora_adapter_mode": True, "lora_rank": 8, "sglang_config": "engines.yaml"}, False),
        ({"offload_rollout": True, "qwen_ple_skip_frozen_sync": True, "sglang_config": "engines.yaml"}, True),
    ],
    ids=[
        "no-offload",
        "bare-offload",
        "skip-frozen-sync-forces-backup",
        "explicit-cpu-backup",
        "lora-adapter-mode-forces-backup",
        "adapter-mode-without-lora",
        "lora-without-adapter-mode",
        "yaml-overrides-after-cli-mirror",
        "yaml-overrides-lora-mode-forcing",
        "yaml-guarded-by-skip-frozen-sync",
    ],
)
def test_engine_retains_weights_across_offload_matrix(overrides, expected):
    # A wrong True makes the streams skip frozen tensors that the offload
    # dropped (generation then reads un-restored weights); a wrong False
    # only wastes bandwidth re-sending them. --sglang-config overrides apply
    # after the CLI mirror and the LoRA-mode forcing, so a YAML's presence
    # cannot be confirmed - except on the --qwen-ple-skip-frozen-sync path,
    # where the engine config's startup guard rejects a backup-off override.
    assert wu._engine_retains_weights_across_offload(_retention_args(**overrides)) is expected


class _EngineWeightStore:
    """Stands in for the engine's weight loader.

    ``release`` mimics ``release_memory_occupation`` without a weights CPU
    backup: the freed pages cannot be restored on resume.
    """

    def __init__(self):
        self.weights: dict = {}

    def load(self, chunks) -> None:
        for chunk in chunks:
            for name, tensor in chunk:
                self.weights[name] = tensor.detach().clone()

    def release(self) -> None:
        self.weights.clear()


class _SyncModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.Module()
        self.model.layers.embed_tokens = torch.nn.Module()
        self.model.layers.embed_tokens.weight = torch.nn.Parameter(
            torch.tensor([[1.0, -2.0], [3.0, -4.0]]), requires_grad=False
        )
        self.model.layers.self_attn = torch.nn.Module()
        self.model.layers.self_attn.q_proj = torch.nn.Module()
        self.model.layers.self_attn.q_proj.weight = torch.nn.Parameter(torch.full((2, 2), 5.0))


def _updater(overrides) -> wu.FSDPTurboUpdateWeight:
    args = _retention_args(train_backend="fsdp_turbo", **overrides)
    return wu.FSDPTurboUpdateWeight(args, _SyncModel())


def _dense_round(updater) -> list:
    return list(updater._dense_chunks(1024, torch.device("cpu"), skip_experts=False, skip_raw_params=None))


def test_v41_bf16_rollout_preserves_fp32_dense_weights() -> None:
    model = torch.nn.Module()
    model.forward_policy_log_probs = torch.nn.Identity()
    model.model = torch.nn.Module()
    model.model.hc_head_scale = torch.nn.Parameter(torch.tensor([1.001]))
    model.model.attn = torch.nn.Module()
    model.model.attn.attn_sink = torch.nn.Parameter(torch.tensor([-3.003]))
    args = _retention_args(train_backend="fsdp_turbo", sglang_dtype="bfloat16")
    updater = wu.FSDPTurboUpdateWeight(args, model)

    received = dict(pair for chunk in _dense_round(updater) for pair in chunk)

    torch.testing.assert_close(received["hc_head_scale"], model.model.hc_head_scale, rtol=0, atol=0)
    torch.testing.assert_close(received["attn.attn_sink"], model.model.attn.attn_sink, rtol=0, atol=0)


def test_v41_sync_requires_restorable_frozen_tables_and_maps_trainable_experts() -> None:
    model = torch.nn.Module()
    model.forward_policy_log_probs = torch.nn.Identity()
    model.model = _SyncModel()
    expert = torch.nn.Module()
    expert.experts = torch.nn.Module()
    expert.experts.gate_up_proj = torch.nn.Parameter(torch.ones(2, 4, 3))
    model.model.model.layers.ffn = expert
    args = _retention_args(train_backend="fsdp_turbo", offload_rollout=True)
    updater = wu.FSDPTurboUpdateWeight(args, model)
    with pytest.raises(ValueError, match="enable-weights-cpu-backup"):
        list(updater._named_weights())
    args.sglang_enable_weights_cpu_backup = True
    sent = dict(updater._named_weights())
    assert set(sent) == {"model.layers.self_attn.q_proj.weight", "model.layers.mlp.experts.gate_up_proj"}
    assert sent["model.layers.mlp.experts.gate_up_proj"] is expert.experts.gate_up_proj


def test_v41_shard_p2p_falls_back_as_a_pair_for_incomplete_fused_targets() -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p.fsdp_turbo_source import UnifiedFSDPTurboSource
    from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import TargetRegionSpec, build_slot_schedule
    from relax.distributed.checkpoint_service.backends.shard_p2p.topology import EndpointIdentity

    q, kv, out = (f"layers.0.attn.{proj}.weight" for proj in ("wq_a", "wkv", "wo_b"))
    gate, up = (f"layers.0.ffn.shared_experts.{proj}.weight" for proj in ("w1", "w3"))
    compressor = "layers.0.attn.compressor.wkv.weight"
    params = [(name, torch.ones(8, 8)) for name in (q, kv, out, gate, up, compressor)]
    source = UnifiedFSDPTurboSource(
        torch.nn.Module(),
        rank=0,
        target_dtype=torch.bfloat16,
        export_descriptor=wu._v41_export_descriptor,
        named_params_fn=lambda: params,
    )
    result = source.build()
    # The receiver accepts Q and gate but not their partners. Sending either
    # alone would mix direct and native writes to the same fused projection.
    endpoint = EndpointIdentity(rank=0, hostname="node", boot_id="boot", local_rank=0)
    targets = [
        TargetRegionSpec(0, r.logical_param, r.logical_param, r.region, "torch.bfloat16", 8 * 8 * 2)
        for r in result.source_regions
        if r.logical_param not in (kv, up)
    ]
    plan = build_slot_schedule(
        [endpoint],
        [endpoint],
        result.source_regions,
        targets,
        all_logical_params=result.all_logical_params,
        atomic_source_groups=result.atomic_source_groups,
        rejected_logical_params=result.rejected_logical_params,
    )
    assert source.bind_direct_schedule(plan) == {out}
    assert plan.fallback_logical_params == {q, kv, gate, up, compressor}


def test_dense_rounds_restore_frozen_weights_after_unbacked_offload():
    # Two-round regression: offload without a weights CPU backup frees the
    # engine's copy after round 1, so the steady-state skip must stay off
    # or round 2 would generate with un-restored frozen weights.
    updater = _updater({"offload_rollout": True})
    engine = _EngineWeightStore()

    engine.load(_dense_round(updater))
    assert set(engine.weights) == {"layers.embed_tokens.weight", "layers.self_attn.q_proj.weight"}
    updater._frozen_params_synced = True
    engine.release()

    engine.load(_dense_round(updater))

    assert engine.weights["layers.embed_tokens.weight"].tolist() == [[1.0, -2.0], [3.0, -4.0]]
    assert "layers.self_attn.q_proj.weight" in engine.weights


def test_dense_rounds_skip_frozen_weights_while_the_engine_retains_them():
    # With offload off the engine keeps its copy, so round 2 omits the
    # frozen embedding and carries only the trainable projection.
    updater = _updater({})
    engine = _EngineWeightStore()

    engine.load(_dense_round(updater))
    updater._frozen_params_synced = True

    round2 = _dense_round(updater)

    assert [name for chunk in round2 for name, _ in chunk] == ["layers.self_attn.q_proj.weight"]


def test_per_rank_packets_pad_short_slots_with_live_empty_buckets(monkeypatch):
    # A rank that contributed no bucket in this window still occupies a
    # packet slot; the padding must be an empty serialized bucket whose
    # storage stays alive for the slower schedulers that rebuild it. The
    # per-call fake serializer keeps the reuse contract honest: a MagicMock
    # stub returns the same object on every call and would pass the reuse
    # assertions even if every slot re-serialized the empty tensor.
    flat_tensor = torch.arange(8, dtype=torch.float32)
    serialized = []

    def fake_serialize(data):
        serialized.append(data)
        return f"payload-{len(serialized)}"

    class _FakeBucket:
        supports_multi_dtypes = False

        def __init__(self, named_tensors):
            self._named_tensors = named_tensors

        def get_flattened_tensor(self):
            return flat_tensor

        def get_metadata(self):
            return []

    def fake_gather(payload, object_gather_list=None, dst=None, group=None):
        # Rank 0 contributed one bucket; the rank-1 slot stayed empty this
        # window.
        object_gather_list[:] = [list(payload), []]

    monkeypatch.setattr(wu, "FlattenedTensorBucket", _FakeBucket)
    monkeypatch.setattr(wu, "_serialize_payload", fake_serialize)
    monkeypatch.setattr(wu, "raise_if_any_rank_failed", lambda error, group, message: None)
    monkeypatch.setattr(wu.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(wu.dist, "gather_object", fake_gather)
    updater = _updater({})
    updater._ipc_engine, updater._ipc_gather_group, updater._ipc_gather_src = object(), object(), 0

    packets, keepalive = updater._prepare_chunk_for_engine(
        [("model.experts.0.weight", flat_tensor)], torch.device("cpu"), stage="expert"
    )

    assert packets == [["payload-1", "payload-2"]]
    # One fresh serialization for the contributing rank's bucket and one for
    # the padded empty bucket.
    assert len(serialized) == 2
    padded = serialized[1]["flattened_tensor"]
    assert padded.dtype == torch.uint8 and padded.numel() == 0
    assert any(data is serialized[1] for data in keepalive)


def test_preparation_error_exchange_raises_when_any_rank_failed(monkeypatch):
    # A single-rank pinned-allocation or serialization failure must reach
    # every rank of the IPC group as the same RuntimeError, so all of them
    # leave the collective path together and the unified error check reports
    # the cause; the happy path only pays the 4-byte all_reduce and gathers
    # no objects at all.
    world = [None, None]
    gathers = []

    def fake_all_reduce(tensor, op=None, group=None):
        if any(error is not None for error in world):
            tensor.fill_(1)

    def fake_all_gather_object(gather_list, obj, group=None):
        gathers.append(obj)
        gather_list[:] = world

    monkeypatch.setattr(wu.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(wu.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: len(world))
    group = object()

    wu.raise_if_any_rank_failed(None, group, "Weight payload preparation failed")
    assert gathers == []

    world[1] = "RuntimeError: pin memory alloc failed"
    with pytest.raises(RuntimeError, match="Weight payload preparation failed.*pin memory alloc failed"):
        wu.raise_if_any_rank_failed(None, group, "Weight payload preparation failed")
    assert gathers == [None]
