# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Per-expert sync coverage: the EFS-gather path and the full-coverage
partition.

EP=256 regression: an engine's IPC gather group held 16 of the 256 EP ranks, so
the per-expert stream delivered 32 of 512 experts per engine and the rest
stayed at checkpoint-initial weights while training kept updating them —
train/rollout logprob divergence grew monotonically from an exact step 1. The
modulo-partition repair still diverged: the engine's per-expert update path
hands slot i to engine worker i and applies only that worker's own contiguous
EP block, so strided gids were silently dropped. These tests pin the partition
contract: with the gather group unable to span a whole EP group, each gather
rank streams the contiguous expert block its engine slot maps to, and the
blocks tile every global expert exactly once. Coverage also follows the
engine's resolved expert parallelism (SGLang defaults to ep_size=1, where every
worker holds a TP slice of all experts): an engine that shards experts across
the whole gather group keeps the EFS-gather stream, any other sharding falls
back to full coverage with every rank of a MoE TP sub-group streaming the block
its shared expert shard owns, and a non-static layout (EPLB, redundant experts,
a non-trivial init_expert_location, ...) is rejected outright.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Shard

from relax.backends.fsdp_turbo import weight_update as wu


def _updater_args() -> SimpleNamespace:
    # WeightSyncFilter reads these in the updater constructor; the expert
    # stream itself needs no further args.
    return SimpleNamespace(train_backend="fsdp_turbo", qwen_ple_skip_frozen_sync=False)


def _engine_layout(ep: int, tp: int = 2, **overrides) -> dict:
    """A resolved engine layout as ``get_expert_weight_sync_layout`` reports
    it, with the given expert parallelism."""
    config = {
        "tp_size": tp,
        "ep_size": ep,
        "pp_size": 1,
        "moe_dp_size": 1,
        "enable_eplb": False,
        "ep_num_redundant_experts": 0,
        "init_expert_location": "trivial",
        "ep_join_mode": None,
        "elastic_ep_backend": None,
    }
    config.update(overrides)
    return config


def _capture_engine_stream(monkeypatch=None) -> list[list[tuple[str, torch.Tensor]]]:
    """Record the expert stream's chunks at the engine submission boundary.

    The recorder delegates to the real ``_prepare_chunk_for_engine`` instead of
    replacing it: every test rank runs unmounted (``_ipc_engine`` is None), so
    the real implementation must take its no-engine early exit — deleting that
    guard would run these ranks into the IPC gather/pin machinery, not into the
    recorder — and the delegation asserts the real result stays empty instead
    of papering over it.
    """
    captured: list[list[tuple[str, torch.Tensor]]] = []
    real_prepare = wu.FSDPTurboUpdateWeight._prepare_chunk_for_engine

    def recording_prepare(self, chunk, device, **kwargs):
        captured.append(list(chunk))
        result = real_prepare(self, chunk, device, **kwargs)
        assert result == ([], [])
        return result

    if monkeypatch is not None:
        monkeypatch.setattr(wu.FSDPTurboUpdateWeight, "_prepare_chunk_for_engine", recording_prepare)
    else:
        # mp.spawn workers run outside the monkeypatch fixture's lifetime.
        wu.FSDPTurboUpdateWeight._prepare_chunk_for_engine = recording_prepare
    return captured


def _streamed_gids(captured: list[list[tuple[str, torch.Tensor]]]) -> list[int]:
    """The unique expert ids this rank streamed, in ascending order."""
    return sorted({int(name.split(".")[4]) for chunk in captured for name, _ in chunk})


def _assert_first_value(captured: list[list[tuple[str, torch.Tensor]]], num_experts: int) -> None:
    """Spot-check the first streamed expert against the seeded reference."""
    gids = _streamed_gids(captured)
    generator = torch.Generator().manual_seed(0)
    w13_data = torch.randn(num_experts, 4, 6, dtype=torch.float32, generator=generator)  # [E, 2I, H]
    tensors = {name: tensor for chunk in captured for name, tensor in chunk}
    torch.testing.assert_close(tensors[f"layers.3.mlp.experts.{gids[0]}.gate_proj.weight"], w13_data[gids[0], :2])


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


def test_ep_group_rank_order_mismatch_is_rejected(monkeypatch):
    # The EFS gather delivers the EP axis in mesh order, and engine slot i
    # applies the contiguous expert block of the worker at mesh slot i. When
    # the gather group's slot order does not follow the mesh axis, slot i
    # would apply rank j's expert block - a set-equality check would accept
    # the crossed group and silently misroute every block.
    from torch.distributed.tensor.placement_types import Replicate

    mesh = SimpleNamespace(
        ndim=2,
        mesh=torch.tensor([[2, 3], [0, 1]]),
        size=lambda dim: 2,
        get_coordinate=lambda: (0, 0),
    )
    tensor = SimpleNamespace(device_mesh=mesh, placements=(Shard(0), Replicate()), shape=(4,))
    monkeypatch.setattr(wu.dist, "get_process_group_ranks", lambda group: [0, 2])

    feasible, reason = wu._expert_local_geometry(tensor, object())

    assert feasible is False
    assert "do not match" in reason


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


def test_ep_local_buckets_keep_each_projection_whole_across_byte_limit(gloo_world, expert_stream_iter) -> None:
    params, gate_up, down = _fused_expert_params(dtype=torch.float32)
    # Each projection exceeds this limit. The engine rewrites the complete
    # packed allocation and must never see a partial projection.
    w13, w2 = expert_stream_iter(
        lambda: iter(params), 64, torch.device("cpu"), target_dtype=torch.bfloat16, whole_projection=True
    )
    for expert in range(8):
        prefix = f"layers.3.mlp.experts.{expert}"
        assert w13[2 * expert][0] == f"{prefix}.gate_proj.weight"
        assert w13[2 * expert + 1][0] == f"{prefix}.up_proj.weight"
        assert w2[expert][0] == f"{prefix}.down_proj.weight"
    actual_gate_up = torch.stack([row for _, row in w13]).view_as(gate_up)
    torch.testing.assert_close(actual_gate_up, gate_up.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(torch.stack([row for _, row in w2]), down.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("second", [{"enable_weights_cpu_backup": True}, {"enable_weights_cpu_backup": False}, {}])
def test_v41_yaml_weight_sync_requires_backup_on_every_policy_engine(
    gloo_world, monkeypatch: pytest.MonkeyPatch, second: dict[str, bool]
) -> None:
    monkeypatch.setattr(wu, "get_gloo_group", lambda: dist.group.WORLD)
    monkeypatch.setattr(wu.ray, "get", lambda refs: refs)
    args = _updater_args()
    args.offload_rollout = True
    args.sglang_config = "engines.yaml"
    args.sglang_enable_weights_cpu_backup = True
    model = _expert_model()
    model.forward_policy_log_probs = torch.nn.Identity()
    updater = wu.FSDPTurboUpdateWeight(args, model)

    def engine(info: dict[str, bool]) -> SimpleNamespace:
        report = SimpleNamespace(remote=lambda: (_engine_layout(1, tp=1), info))
        return SimpleNamespace(get_server_info_layout=report)

    updater.rollout_engines = [engine({"enable_weights_cpu_backup": True}), engine(second)]
    if second.get("enable_weights_cpu_backup"):
        assert updater._resolve_expert_sync_mode() is True
    else:
        with pytest.raises(ValueError, match="enable-weights-cpu-backup"):
            updater._resolve_expert_sync_mode()


def test_uncovered_rank_joins_expert_stream_without_engine(gloo_world, monkeypatch):
    """A rank colocated with a GenRM engine runs the expert stream, not an
    error, and submits nothing.

    GenRM split bundles (rollout + genrm GPUs sum to the actor budget) leave
    training ranks without any colocated rollout engine. The expert stream's
    gathers are mesh-wide collectives, so such a rank must still walk the
    covered ranks' branch — resolve the negotiated mode and stream chunks that
    are then discarded instead of submitted. Regression: it used to raise "per-
    expert sync cannot cover the engines: rollout engines are not colocated for
    IPC weight sync" and kill the job at the first weight sync.
    """
    monkeypatch.setattr(wu, "get_gloo_group", lambda: dist.group.WORLD)
    captured = _capture_engine_stream(monkeypatch)
    updater = wu.FSDPTurboUpdateWeight(_updater_args(), _expert_model())

    assert updater._resolve_expert_sync_mode() is True
    num_chunks = updater._sync_local_expert_chunks(torch.device("cpu"), 10**9)

    names = [name for chunk in captured for name, _ in chunk]
    gids = set(_streamed_gids(captured))
    assert num_chunks > 0
    assert len(names) == 24  # 8 experts x (gate, up, down)
    assert gids == set(range(8))
    _assert_first_value(captured, 8)


def _resolve_stream_worker(local_rank, num_experts, rendezvous, expected, engine_ep=2):
    """Resolve and run the expert stream on one rank of a 3-rank GenRM split
    bundle.

    One rollout engine covers the first two GPU slots (gather group of 2); the
    remaining slot hosts a GenRM engine, so its rank stays uncovered. The EP
    group spans all three ranks, so the covered ranks negotiate the full-
    coverage partition and the uncovered rank joins the same collectives; the
    engine's resolved expert parallelism decides which block each rank streams.
    """
    dist.init_process_group(backend="gloo", init_method=rendezvous, rank=local_rank, world_size=3)
    try:
        wu.get_gloo_group = lambda: dist.group.WORLD
        wu._query_engine_layouts = lambda engines, group: ([_engine_layout(engine_ep, tp=2)], [{}])
        captured = _capture_engine_stream()
        mesh = DeviceMesh("cpu", [0, 1, 2])
        updater = wu.FSDPTurboUpdateWeight(_updater_args(), _expert_model_on_mesh(mesh, num_experts))
        ipc_group = dist.new_group(ranks=[0, 1], backend="gloo")
        if local_rank < 2:
            updater._ipc_gather_group = ipc_group
            updater._ipc_engine_index = 0
        if expected == "raises":
            with pytest.raises(ValueError, match="divide"):
                updater._resolve_expert_sync_mode()
            return
        assert updater._resolve_expert_sync_mode() is True
        # Run the negotiated stream end to end: covered and uncovered ranks
        # must agree on the same mesh-wide full_tensor() collectives or the
        # gather deadlocks.
        num_chunks = updater._sync_local_expert_chunks(torch.device("cpu"), 10**9)
        gids = _streamed_gids(captured)
        assert num_chunks > 0
        if engine_ep == 1:
            # TP-only engine: every worker holds a slice of all experts, so
            # every rank streams the full set.
            assert gids == list(range(num_experts))
        elif local_rank < 2:
            # The engine shards experts across the gather group: each covered
            # rank streams its slot's contiguous expert block.
            assert gids == list(range(3 * local_rank, 3 * local_rank + 3))
        else:
            # Uncovered rank: dummy partition streams everything; all rows
            # are discarded at submission.
            assert gids == list(range(num_experts))
        _assert_first_value(captured, num_experts)
    finally:
        dist.destroy_process_group()


def test_genrm_split_streams_the_negotiated_expert_partition(tmp_path):
    """A 3-rank GenRM split bundle streams the full-coverage partition.

    The EP group (all 3 ranks) does not match the engine gather group (2
    ranks), so the stream takes full coverage: covered ranks stream their
    engine slot's contiguous block while the uncovered rank joins the same
    collectives under the dummy partition instead of failing the sync.
    """
    mp.spawn(
        _resolve_stream_worker,
        args=(6, (tmp_path / "split-ep2").as_uri(), "streams"),
        nprocs=3,
        join=True,
    )


def test_genrm_split_uneven_expert_count_raises_on_every_rank(tmp_path):
    """3 experts over 2 engine expert shards fail divisibility everywhere at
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


def test_engine_tp_only_layout_streams_every_expert_to_every_slot(tmp_path):
    """A TP-only engine (ep_size=1, the SGLang default) gets the full set from
    every rank.

    Every worker holds a TP slice of all experts, so one rank's EFS-gathered
    block covers only a fraction of each worker's parameters; the stream must
    widen to the full set on every rank — covered and uncovered alike — or the
    stale majority would silently keep checkpoint-initial weights.
    """
    mp.spawn(
        _resolve_stream_worker,
        args=(6, (tmp_path / "split-tp-only").as_uri(), "streams", 1),
        nprocs=3,
        join=True,
    )


def _aligned_worker(local_rank, num_experts, rendezvous, engine_ep):
    """Resolve and run the expert stream on one of two ranks whose EP group
    equals the engine gather group."""
    dist.init_process_group(backend="gloo", init_method=rendezvous, rank=local_rank, world_size=2)
    try:
        wu.get_gloo_group = lambda: dist.group.WORLD
        wu._query_engine_layouts = lambda engines, group: ([_engine_layout(engine_ep, tp=2)], [{}])
        captured = _capture_engine_stream()
        mesh = DeviceMesh("cpu", [0, 1])
        updater = wu.FSDPTurboUpdateWeight(_updater_args(), _expert_model_on_mesh(mesh, num_experts))
        updater._ipc_gather_group = dist.group.WORLD
        updater._ipc_engine_index = 0
        assert updater._resolve_expert_sync_mode() is True
        num_chunks = updater._sync_local_expert_chunks(torch.device("cpu"), 10**9)
        gids = _streamed_gids(captured)
        assert num_chunks > 0
        if engine_ep == 2:
            # The engine shards experts across the whole gather group: the
            # EFS gather delivers each rank's own EP group once.
            assert gids == [3 * local_rank + i for i in range(3)]
        else:
            # TP-only engine: the EFS blocks cannot cover the workers, so
            # both ranks fall back to the full set.
            assert gids == list(range(num_experts))
        _assert_first_value(captured, num_experts)
    finally:
        dist.destroy_process_group()


def test_ep_group_aligned_engine_sharding_keeps_local_expert_stream(tmp_path):
    """ep_size == group_size keeps the EFS-gather stream end to end."""
    mp.spawn(
        _aligned_worker,
        args=(6, (tmp_path / "aligned-ep").as_uri(), 2),
        nprocs=2,
        join=True,
    )


def test_ep_group_aligned_tp_only_engine_falls_back_to_full_coverage(tmp_path):
    """An aligned EP group with a TP-only engine (ep_size=1) streams the full
    set from both ranks."""
    mp.spawn(
        _aligned_worker,
        args=(6, (tmp_path / "aligned-tp-only").as_uri(), 1),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize(
    "override",
    [pytest.param({"enable_eplb": True}, id="eplb"), pytest.param({"dwdp_size": 2}, id="dwdp")],
)
def test_non_static_engine_layout_is_rejected(gloo_world, monkeypatch, override):
    """A non-static resolved layout (e.g. EPLB, dwdp > 1) is rejected before
    streaming.

    EPLB remaps physical experts at runtime and dwdp shards weights across
    data-parallel workers, so the static slot-to-block mapping the partition
    relies on no longer holds; the failure must raise on every rank instead of
    silently streaming experts to the wrong workers.
    """
    monkeypatch.setattr(wu, "get_gloo_group", lambda: dist.group.WORLD)
    monkeypatch.setattr(
        wu, "_query_engine_layouts", lambda engines, group: ([_engine_layout(1, tp=1, **override)], [{}])
    )
    updater = wu.FSDPTurboUpdateWeight(_updater_args(), _expert_model())
    updater._ipc_gather_group = dist.group.WORLD
    updater._ipc_engine_index = 0

    with pytest.raises(ValueError, match="static engine expert layout"):
        updater._resolve_expert_sync_mode()
