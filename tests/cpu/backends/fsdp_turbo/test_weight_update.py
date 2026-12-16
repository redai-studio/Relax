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
keeps the frozen-weight skip off unless the engines provably keep their weights
across offload cycles, the per-slot expert packet routing, the pre-gather
preparation-error exchange, and the per-stream timing accumulator.
"""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


torch = pytest.importorskip("torch")


_SGLANG_STUBS = [
    "sglang",
    "sglang.srt",
    "sglang.srt.utils",
    "sglang.srt.utils.patch_torch",
    "sglang.srt.weight_sync",
    "sglang.srt.weight_sync.tensor_bucket",
]


def _load_module():
    # The weight-sync module pulls its IPC bucket/serializer types from
    # sglang through relax.backends.megatron.sglang; stub that chain so the
    # module loads on CPU-only environments, then drop the loaded modules
    # from sys.modules so later imports see the real sglang bindings.
    saved = {name: sys.modules.get(name) for name in _SGLANG_STUBS}
    for name in _SGLANG_STUBS:
        sys.modules[name] = MagicMock()
    loaded = [
        "relax.backends.fsdp_turbo.weight_update",
        "relax.backends.megatron.sglang",
    ]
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


wu = _load_module()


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
        ("layers.0.mlp.experts.gate_up_proj.weight", True),
        ("layers.0.mlp.experts.down_proj.weight", True),
        ("layers.0.mtp.0.mlp.experts.gate_up_proj.weight", False),
        ("layers.0.mlp.experts.7.gate_proj.weight", False),
        ("layers.0.mlp.experts.7.up_proj.weight", False),
        ("layers.0.mlp.gate_proj.weight", False),
    ],
    ids=["fused-gate-up", "fused-down", "mtp-draft-layer", "per-expert-gate", "per-expert-up", "dense-gate"],
)
def test_is_fused_expert_param_matches_fused_markers_and_excludes_mtp(name, expected):
    # MTP draft weights load through SGLang's NEXTN path and per-expert
    # names only exist on the engine side; neither may take the fused
    # expert stream.
    assert wu._is_fused_expert_param(name) is expected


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


def _updater(overrides) -> "wu.FSDPTurboUpdateWeight":
    args = _retention_args(train_backend="fsdp_turbo", **overrides)
    return wu.FSDPTurboUpdateWeight(args, _SyncModel())


def _dense_round(updater) -> list:
    return list(
        wu._iter_weight_chunks(
            updater._named_weights, 1024, torch.device("cpu"), skip_frozen=updater._skip_frozen_params()
        )
    )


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


def test_expert_packets_fan_out_to_every_slot_when_train_ep_shards():
    # Two-GPU layout with train EP=2 and engine TP=2/EP=1: every worker
    # deserializes only its own slot and needs every expert, so both EP
    # groups' per-slot buckets must reach both slots. Bucket-major routing
    # (the old assembly) delivers rank r's bucket only to slot r and leaves
    # the other half of each worker's experts stale.
    rank0 = [["r0.b0.s0", "r0.b0.s1"], ["r0.b1.s0", "r0.b1.s1"]]
    rank1 = [["r1.b0.s0", "r1.b0.s1"]]

    packets, keepalive = wu._assemble_per_rank_packets([rank0, rank1], True, torch.device("cpu"))

    assert packets == [
        ["r0.b0.s0", "r0.b0.s1"],
        ["r0.b1.s0", "r0.b1.s1"],
        ["r1.b0.s0", "r1.b0.s1"],
    ]
    for slot in range(2):
        received = [packet[slot] for packet in packets]
        assert any(name.startswith("r0.") for name in received)
        assert any(name.startswith("r1.") for name in received)
    assert keepalive == []


def test_expert_packets_keep_per_slot_routing_for_identical_replicas():
    # Train EP=1: every rank contributes identical full-expert buckets, so
    # each slot's stream already covers the whole expert set and bucket-major
    # routing stays correct without the fan-out volume.
    rank0 = ["r0.b0", "r0.b1"]
    rank1 = ["r1.b0", "r1.b1"]

    packets, keepalive = wu._assemble_per_rank_packets([rank0, rank1], False, torch.device("cpu"))

    assert packets == [["r0.b0", "r1.b0"], ["r0.b1", "r1.b1"]]
    assert keepalive == []


def test_per_rank_packets_pad_short_slots_with_live_empty_buckets(monkeypatch):
    # A rank that contributed no bucket in this window still occupies a
    # packet slot; the padding must be an empty serialized bucket whose
    # storage stays alive for the slower schedulers that rebuild it. The
    # per-call fake serializer keeps the reuse contract honest: a MagicMock
    # stub returns the same object on every call and would pass the reuse
    # assertions even if every slot re-serialized the empty tensor.
    serialized = []

    def fake_serialize(data):
        serialized.append(data)
        return f"empty-{len(serialized)}"

    monkeypatch.setattr(wu, "_serialize_payload", fake_serialize)
    rank0 = ["r0.b0", "r0.b1"]
    rank1 = []

    packets, keepalive = wu._assemble_per_rank_packets([rank0, rank1], False, torch.device("cpu"))

    assert [packet[0] for packet in packets] == ["r0.b0", "r0.b1"]
    assert packets[0][1] == packets[1][1] == "empty-1"
    assert len(serialized) == 1
    assert len(keepalive) == 1 and keepalive[0]["flattened_tensor"].dtype == torch.uint8


def test_broadcast_expert_buckets_copy_to_host_before_per_slot_serialization(monkeypatch):
    # Broadcast hands serializations of the same flattened tensor to every
    # engine slot; serializing the device tensor per slot instead leaks NPU
    # IPC handles (a handle opened by multiple slots never releases the
    # sender's storage), so the stream must flatten once, copy into a
    # pinned host buffer, and serialize that copy for each slot.
    flat_tensor = torch.arange(8, dtype=torch.float32)
    host_copies = []
    real_empty = torch.empty

    def fake_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            # CPU-only environments have no pinned allocator; record the
            # request and allocate plain host storage instead.
            kwargs["pin_memory"] = False
            tensor = real_empty(*args, **kwargs)
            host_copies.append(tensor)
            return tensor
        return real_empty(*args, **kwargs)

    class _FakeBucket:
        supports_multi_dtypes = False

        def __init__(self, named_tensors):
            self._named_tensors = named_tensors

        def get_flattened_tensor(self):
            return flat_tensor

        def get_metadata(self):
            return []

    serialized = []

    def fake_serialize(tensor_data):
        serialized.append(tensor_data["flattened_tensor"])
        return f"payload-{len(serialized)}"

    def fake_gather(payload, object_gather_list=None, dst=None, group=None):
        object_gather_list[:] = [payload] * len(object_gather_list)

    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(wu, "FlattenedTensorBucket", _FakeBucket)
    monkeypatch.setattr(wu, "_serialize_payload", fake_serialize)
    monkeypatch.setattr(wu, "raise_if_any_rank_failed", lambda error, group, message: None)
    monkeypatch.setattr(wu.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(wu.dist, "gather_object", fake_gather)
    updater = _updater({})
    updater._ipc_engine, updater._ipc_gather_group, updater._ipc_gather_src = object(), object(), 0

    packets, keepalive = updater._prepare_chunk_for_engine(
        [("model.experts.0.weight", flat_tensor)], torch.device("cpu"), stage="expert", broadcast=True
    )

    assert len(host_copies) == 1
    assert serialized == [host_copies[0], host_copies[0]]
    assert all(tensor is not flat_tensor for tensor in serialized)
    # One gathered bucket per simulated group rank, each carrying its own
    # serialization for both engine slots.
    assert packets == [["payload-1", "payload-2"], ["payload-1", "payload-2"]]
    assert keepalive[0]["flattened_tensor"] is host_copies[0]


def test_expert_ipc_coverage_rejects_groups_missing_ep_shards(monkeypatch):
    # The IPC gather only spans this rank's engine group; with train EP=4
    # sharded across two engines the group's ranks cover two EP coordinates,
    # so the broadcast fan-out would replay half the expert set. The
    # validation must fail the run instead of letting both engines keep the
    # shards outside their group stale.
    info = wu._ExpertShardInfo(ep_dim=3, num_local=4, gid_start=0, ep_size=4)
    starts = [0, 4]

    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: len(starts))
    monkeypatch.setattr(
        wu.dist,
        "all_gather_object",
        lambda gather_list, obj, group=None: gather_list.__setitem__(slice(None), list(starts)),
    )
    updater = _updater({})
    updater._ipc_engine, updater._ipc_gather_group = object(), object()

    with pytest.raises(RuntimeError, match="span all 4 training EP shards"):
        updater._validate_expert_ipc_coverage(info)


def test_expert_ipc_coverage_skips_ranks_without_an_engine_group(monkeypatch):
    # Placeholder engine slots (fsdp_turbo --sglang-config) and GenRM
    # colocation leave some training ranks outside every engine IPC group;
    # passing that None into the collectives would target the WORLD group
    # and deadlock the first expert round. Those ranks must skip the check -
    # a short group still fails them through the per-chunk error check.
    def fail(*args, **kwargs):
        raise AssertionError("ranks without an engine group must not enter the collectives")

    monkeypatch.setattr(wu.dist, "get_world_size", fail)
    monkeypatch.setattr(wu.dist, "all_gather_object", fail)
    updater = _updater({})
    assert updater._ipc_gather_group is None and updater._ipc_engine is None
    info = wu._ExpertShardInfo(ep_dim=3, num_local=4, gid_start=0, ep_size=4)

    updater._validate_expert_ipc_coverage(info)


def test_expert_ipc_coverage_accepts_groups_spanning_the_ep_mesh(monkeypatch):
    # Four distinct gid_starts for ep_size=4 - mesh coordinates replicated
    # across DP ranks dedupe to one - cover the full mesh and pass.
    info = wu._ExpertShardInfo(ep_dim=3, num_local=4, gid_start=8, ep_size=4)
    starts = [0, 4, 8, 12]

    monkeypatch.setattr(wu.dist, "get_world_size", lambda group=None: len(starts))
    monkeypatch.setattr(
        wu.dist,
        "all_gather_object",
        lambda gather_list, obj, group=None: gather_list.__setitem__(slice(None), list(starts)),
    )
    updater = _updater({})
    updater._ipc_engine, updater._ipc_gather_group = object(), object()

    updater._validate_expert_ipc_coverage(info)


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
