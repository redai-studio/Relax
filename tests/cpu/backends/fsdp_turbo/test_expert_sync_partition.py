# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Per-expert sync coverage: the EFS-gather path and the full-coverage
partition.

EP=256 regression: an engine's IPC gather group held 16 of the 256 EP ranks, so
the per-expert stream delivered 32 of 512 experts per engine and the rest
stayed at checkpoint-initial weights while training kept updating them —
train/rollout logprob divergence grew monotonically from an exact step 1. The
modulo-partition repair still diverged: the engine's per-expert update path
hands slot i to engine worker i and applies only that worker's own contiguous
EP block, so strided gids were silently dropped (EP16-vs-EP256 A/B,
2026-12-16: identical 70 IPC chunks per sync, only the gid layout differed).
These tests pin the partition contract: with the gather group unable to span
a whole EP group, each gather rank streams the contiguous expert block its
engine slot maps to, and the blocks tile every global expert exactly once.
"""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from torch.distributed.device_mesh import DeviceMesh  # noqa: E402
from torch.distributed.tensor import DTensor  # noqa: E402
from torch.distributed.tensor.placement_types import Shard  # noqa: E402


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


def _updater_args() -> SimpleNamespace:
    # WeightSyncFilter reads these in the updater constructor; the expert
    # stream itself needs no further args.
    return SimpleNamespace(train_backend="fsdp_turbo", qwen_ple_skip_frozen_sync=False)


@pytest.fixture()
def expert_stream_iter():
    return wu._iter_local_expert_chunks


@pytest.fixture()
def gloo_world(tmp_path):
    if dist.is_initialized():
        dist.destroy_process_group()
    store = dist.FileStore(str(tmp_path / "gloo_filestore"), world_size=1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _fused_expert_params(dtype=torch.float64):
    """One layer's fused routed experts as EP-sharded DTensor parameters."""
    generator = torch.Generator().manual_seed(0)
    w13_data = torch.randn(8, 4, 6, dtype=dtype, generator=generator)  # [E, 2I, H]
    w2_data = torch.randn(8, 6, 4, dtype=dtype, generator=generator)  # [E, H, I]
    mesh = DeviceMesh("cpu", [0])

    def param(data, name):
        dtensor = DTensor.from_local(data, mesh, [Shard(0)], shape=data.shape, stride=data.stride(), run_check=False)
        return torch.nn.Parameter(dtensor), name

    w13, w13_name = param(w13_data, "model.layers.3.mlp.experts.gate_up_proj")
    w2, w2_name = param(w2_data, "model.layers.3.mlp.experts.down_proj")
    params = [(w13_name, w13), (w2_name, w2)]
    return params, w13_data, w2_data


def _expert_model_on_mesh(mesh, num_experts, dtype=torch.float32):
    """A module whose fused-expert DTensor parameters shard on the given mesh.

    Each mesh coordinate owns its contiguous expert rows (``Shard(0)``
    semantics), mirroring how the training mesh shards the routed experts.
    """
    generator = torch.Generator().manual_seed(0)
    w13_data = torch.randn(num_experts, 4, 6, dtype=dtype, generator=generator)  # [E, 2I, H]
    w2_data = torch.randn(num_experts, 6, 4, dtype=dtype, generator=generator)  # [E, H, I]
    rows = num_experts // mesh.size()
    start = mesh.get_coordinate()[0] * rows

    def param(data, name):
        dtensor = DTensor.from_local(
            data[start : start + rows].contiguous(),
            mesh,
            [Shard(0)],
            shape=data.shape,
            stride=data.stride(),
            run_check=False,
        )
        return torch.nn.Parameter(dtensor), name

    w13, w13_name = param(w13_data, "model.layers.3.mlp.experts.gate_up_proj")
    w2, w2_name = param(w2_data, "model.layers.3.mlp.experts.down_proj")
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.layers = torch.nn.ModuleDict({"3": torch.nn.Module()})
    layer = root.model.layers["3"]
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Module()
    layer.mlp.experts.gate_up_proj = w13
    layer.mlp.experts.down_proj = w2
    return root


def _expert_model(dtype=torch.float32):
    """A module whose named_parameters carry the fused-expert DTensor
    markers."""
    return _expert_model_on_mesh(DeviceMesh("cpu", [0]), 8, dtype=dtype)


def test_full_coverage_partition_streams_the_engine_slot_block(gloo_world, expert_stream_iter):
    """Partition (1, 4) over 8 experts streams the contiguous block {2, 3}.

    The engine's per-expert update path hands slot i to engine worker i and
    applies only that worker's own contiguous EP block, so each gather rank
    must stream exactly that block — a strided assignment would be silently
    dropped by the engine.
    """
    params, w13_data, w2_data = _fused_expert_params()

    chunks = list(
        expert_stream_iter(
            lambda: list(params),
            buffer_size_bytes=10**9,
            device=torch.device("cpu"),
            target_dtype=torch.float32,
            expert_partition=(1, 4),
        )
    )

    names = [name for chunk in chunks for name, _ in chunk]
    assert names == [
        "layers.3.mlp.experts.2.gate_proj.weight",
        "layers.3.mlp.experts.2.up_proj.weight",
        "layers.3.mlp.experts.3.gate_proj.weight",
        "layers.3.mlp.experts.3.up_proj.weight",
        "layers.3.mlp.experts.2.down_proj.weight",
        "layers.3.mlp.experts.3.down_proj.weight",
    ]
    tensors = {name: tensor for chunk in chunks for name, tensor in chunk}
    torch.testing.assert_close(tensors["layers.3.mlp.experts.2.gate_proj.weight"], w13_data[2, :2].to(torch.float32))
    torch.testing.assert_close(tensors["layers.3.mlp.experts.3.up_proj.weight"], w13_data[3, 2:].to(torch.float32))
    torch.testing.assert_close(tensors["layers.3.mlp.experts.3.down_proj.weight"], w2_data[3].to(torch.float32))


def test_full_coverage_partitions_tile_the_expert_dim_exactly_once(gloo_world, expert_stream_iter):
    params, _w13_data, _w2_data = _fused_expert_params(dtype=torch.float32)

    seen: list[str] = []
    partition_gids: list[set[int]] = []
    for group_rank in range(4):
        gids: set[int] = set()
        for chunk in expert_stream_iter(
            lambda: list(params),
            buffer_size_bytes=100,  # force chunk splits through the partition path
            device=torch.device("cpu"),
            expert_partition=(group_rank, 4),
        ):
            seen.extend(name for name, _ in chunk)
            gids.update(int(name.split(".")[4]) for name, _ in chunk)
        partition_gids.append(gids)

    expected = [
        f"layers.3.mlp.experts.{gid}.{part}.weight"
        for gid in range(8)
        for part in ("gate_proj", "up_proj", "down_proj")
    ]
    assert len(seen) == len(set(seen)) == len(expected) == 24
    assert sorted(seen) == sorted(expected)
    # Contiguous engine-slot blocks: partition r owns {r*block, ..., (r+1)*block - 1}.
    assert partition_gids == [{2 * rank, 2 * rank + 1} for rank in range(4)]


def test_full_coverage_partition_rejects_uneven_expert_count(gloo_world, expert_stream_iter):
    generator = torch.Generator().manual_seed(0)
    w13_data = torch.randn(7, 4, 6, dtype=torch.float32, generator=generator)  # [E, 2I, H]
    w2_data = torch.randn(7, 6, 4, dtype=torch.float32, generator=generator)  # [E, H, I]
    mesh = DeviceMesh("cpu", [0])

    def param(data, name):
        dtensor = DTensor.from_local(data, mesh, [Shard(0)], shape=data.shape, stride=data.stride(), run_check=False)
        return torch.nn.Parameter(dtensor), name

    w13, w13_name = param(w13_data, "model.layers.3.mlp.experts.gate_up_proj")
    w2, w2_name = param(w2_data, "model.layers.3.mlp.experts.down_proj")
    params = [(w13_name, w13), (w2_name, w2)]

    with pytest.raises(ValueError, match="divide"):
        list(
            expert_stream_iter(
                lambda: list(params),
                buffer_size_bytes=10**9,
                device=torch.device("cpu"),
                expert_partition=(3, 4),
            )
        )


def test_ep_group_aligned_layout_streams_all_local_experts(gloo_world, expert_stream_iter):
    params, w13_data, _w2_data = _fused_expert_params(dtype=torch.float32)

    chunks = list(
        expert_stream_iter(
            lambda: list(params),
            buffer_size_bytes=10**9,
            device=torch.device("cpu"),
        )
    )

    names = [name for chunk in chunks for name, _ in chunk]
    assert len(names) == 24  # 8 experts x (gate, up, down)
    gids = {int(name.split(".")[4]) for name in names}
    assert gids == set(range(8))
    tensors = {name: tensor for chunk in chunks for name, tensor in chunk}
    torch.testing.assert_close(tensors["layers.3.mlp.experts.3.gate_proj.weight"], w13_data[3, :2])


def test_uncovered_rank_joins_expert_stream_without_engine(gloo_world, monkeypatch):
    """A rank colocated with a GenRM engine resolves the expert stream, not an
    error.

    GenRM split bundles (rollout + genrm GPUs sum to the actor budget) leave
    training ranks without any colocated rollout engine. The expert stream's
    gathers are mesh-wide collectives, so such a rank must still take the
    covered ranks' branch and only skip submission. Regression: it used to
    raise "per-expert sync cannot cover the engines: rollout engines are not
    colocated for IPC weight sync" and kill the job at the first weight sync.
    """
    monkeypatch.setattr(wu, "get_gloo_group", lambda: dist.group.WORLD)
    updater = wu.FSDPTurboUpdateWeight(_updater_args(), _expert_model())

    assert updater._resolve_expert_sync_mode() is True
    # Single-rank world: no covered rank is infeasible, so the uncovered rank
    # joins the EFS-dim branch instead of the dummy full-coverage partition.
    assert updater._expert_partition is None


def _resolve_stream_worker(local_rank, num_experts, rendezvous, expected):
    """Resolve the expert sync mode on one rank of a 3-rank GenRM split bundle.

    One rollout engine covers the first two GPU slots (gather group of 2); the
    remaining slot hosts a GenRM engine, so its rank stays uncovered. The EP
    group spans all three ranks (full-coverage territory for the negotiation).
    """
    dist.init_process_group(backend="gloo", init_method=rendezvous, rank=local_rank, world_size=3)
    try:
        wu.get_gloo_group = lambda: dist.group.WORLD
        mesh = DeviceMesh("cpu", [0, 1, 2])
        updater = wu.FSDPTurboUpdateWeight(_updater_args(), _expert_model_on_mesh(mesh, num_experts))
        ipc_group = dist.new_group(ranks=[0, 1], backend="gloo")
        if local_rank < 2:
            updater._ipc_gather_group = ipc_group
        if expected == "raises":
            with pytest.raises(ValueError, match="divide"):
                updater._resolve_expert_sync_mode()
            return
        assert updater._resolve_expert_sync_mode() is True
        if local_rank < 2:
            assert updater._expert_partition == (local_rank, 2)
        else:
            assert updater._expert_partition == (0, 1)
    finally:
        dist.destroy_process_group()


def test_genrm_split_negotiation_partitions_covered_and_uncovered_ranks(tmp_path):
    """A 3-rank GenRM split bundle negotiates the full-coverage partition.

    The EP group (all 3 ranks) does not match the engine gather group (2
    ranks), so the stream takes full coverage: covered ranks stream their
    engine slot's contiguous block while the uncovered rank joins the same
    collectives under the dummy partition instead of failing the sync.
    """
    mp.spawn(
        _resolve_stream_worker,
        args=(6, (tmp_path / "split-auto").as_uri(), "streams"),
        nprocs=3,
        join=True,
    )


def test_genrm_split_uneven_expert_count_raises_on_every_rank(tmp_path):
    """3 experts over a 2-rank gather group fail divisibility everywhere at
    once.

    Only the covered ranks can detect the mismatch, but the negotiated verdict
    makes every rank — the uncovered one included — raise before any mesh-wide
    collective, instead of the covered ranks dying while the uncovered ones
    wait forever in the dense stream.
    """
    mp.spawn(
        _resolve_stream_worker,
        args=(3, (tmp_path / "split-uneven").as_uri(), "raises"),
        nprocs=3,
        join=True,
    )
