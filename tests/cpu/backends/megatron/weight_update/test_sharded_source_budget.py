# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from relax.backends.megatron.weight_update.sharded_source import BridgeShardSource


def test_native_full_seed_refreshes_the_sparse_directory_when_geometry_changes():
    source = BridgeShardSource(SimpleNamespace(get_hf_weight_chunks=lambda weights: iter([list(weights.items())])))
    original = {"hf.weight": torch.zeros((2, 4), dtype=torch.bfloat16)}
    assert list(source.seed(original)) == [list(original.items())]
    assert source.schema == {"hf.weight": ((2, 4), torch.bfloat16)}
    existing_index = [object()]
    source.index = existing_index

    list(source.seed({"hf.weight": torch.ones((2, 4), dtype=torch.bfloat16)}))
    assert source.index is existing_index
    list(source.seed({"hf.weight": torch.ones((4, 2), dtype=torch.bfloat16)}))
    assert source.index is None
    assert source.schema == {"hf.weight": ((4, 2), torch.bfloat16)}


@pytest.mark.parametrize("shape", [(2, 4), (4, 2)])
def test_native_full_seed_rejects_duplicate_slots(shape):
    native = [("hf.weight", torch.zeros((2, 4))), ("hf.weight", torch.zeros(shape))]
    source = BridgeShardSource(SimpleNamespace(get_hf_weight_chunks=lambda _: iter([native])))
    with pytest.raises(ValueError, match="Duplicate native FULL slot hf.weight"):
        list(source.seed({}))


def _streamed_rows(rank, rendezvous):
    from relax.backends.megatron.weight_update.projection import McoreParamExport, ShardSpec
    from relax.backends.megatron.weight_update.shard_snapshot import CudaShardInputs
    from relax.backends.megatron.weight_update.streamed_row_projection import StreamedRowTable

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        group = dist.group.WORLD
        slots = [("a", (5, 3)), ("b", (5, 3)), ("c", (2, 3))]
        table = StreamedRowTable(tuple(slots), (6, 3), group, 2, rank)
        old = torch.arange(18, dtype=torch.bfloat16).reshape(3, 6).t()
        new = old.clone()
        # Native SUM with zeros normalizes signed zero. A genuine new NaN is a verl mask sentinel.
        new[rank, 2] = -0.0
        new[2, 1] = float("nan")
        new[3, 2] = 27 + rank
        new[5, 1] = 23 + rank
        source = BridgeShardSource(None)
        source.index = [
            McoreParamExport(
                "table", new, ShardSpec((6, 3), gather_group=group), None, None, slots, streamed_rows=table
            )
        ]
        source.keys, source.dtypes, source.output_dtypes = ["table"], [new.dtype], [new.dtype]
        source.schema = {name: (shape, new.dtype) for name, shape in slots}

        def native(tensor):
            full = tensor.new_zeros(12, 3)
            full[rank * 6 : (rank + 1) * 6].copy_(tensor)
            dist.all_reduce(full, group=group)
            return dict(zip((n for n, _ in slots), full.split([5, 5, 2]), strict=True))

        oracle = native(new)
        for budget in (128, 424):
            baseline = native(old)
            wire = source.chunks(
                CudaShardInputs({"table": new}, torch.device("cpu")),
                CudaShardInputs({"table": old}, torch.device("cpu")),
                full_names=set(),
                metadata_group=group,
                device="cpu",
                max_round_bytes=1024,
                staging_budget_bytes=1024,
                gpu_budget_bytes=budget,
            )
            names = []
            for batch in wire:
                for entry in batch:
                    names.append(entry.name)
                    if budget == 424 and entry.name == "b":
                        # b starts one row before the TP boundary.
                        assert (entry.positions < 3).any() and (entry.positions >= 3).any()
                    baseline[entry.name].view(-1)[entry.positions.long()] = entry.values
            if rank == 0:
                # Six changed words fit at 424 B: even b, which crosses TP owners,
                # is installed once. At 128 B each one-word source window is full.
                if budget == 424:
                    assert names == ["a", "b", "c"]
                else:
                    assert names.count("a") > 1 and names.count("b") > 1
                old_native = torch.arange(18, dtype=old.dtype).reshape(3, 6).t()
                for name, expected in oracle.items():
                    nan = torch.isnan(expected)
                    assert torch.equal(baseline[name][~nan].view(torch.int16), expected[~nan].view(torch.int16))
                assert baseline["a"][2, 1] == old_native[2, 1]
                assert baseline["b"][3, 1] == old_native[2, 1]
            stats = source.metrics["streamed_rows"]
            assert 0 < stats["tp_sum_input_bytes"] < 2 * new.nbytes
            if budget == 424:
                assert stats["slot_batches"] == 3 < stats["changed_windows"]
        # Frozen rows are absent from both delta inputs. Reading even one window
        # would raise; both ranks must skip the same sparse collectives.
        source.frozen_rows = {"table"}
        assert not list(
            source.chunks(
                {},
                {},
                full_names=set(),
                metadata_group=group,
                device="cpu",
                max_round_bytes=128,
                staging_budget_bytes=128,
            )
        )
        assert source.metrics["streamed_rows"]["windows"] == 0
    finally:
        dist.destroy_process_group()


def test_streamed_row_projection_matches_native_tp_sum_across_uneven_hf_and_owner_boundaries(tmp_path):
    torch.multiprocessing.start_processes(
        _streamed_rows, args=((tmp_path / "rows").as_uri(),), nprocs=2, join=True, start_method="fork"
    )


def _projection_failures(rank, rendezvous):
    from relax.backends.megatron.weight_update.projection import McoreParamExport, ShardSpec

    timeout = timedelta(seconds=10)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timeout)
    try:
        meta = dist.group.WORLD
        data = dist.new_group([0, 1], timeout=timeout)
        source = BridgeShardSource(None)
        source.index = []
        keys = [f"weight_{i}" for i in range(32)]
        previous = {}
        current = {}

        def projection(name):
            def project(tensor, _):
                full = tensor.new_full((2,), float("nan"))
                full[rank] = tensor[0]
                return {name: full}

            return project

        for i, key in enumerate(keys):
            # One row is owned exclusively by rank 0 (a PP placeholder on rank 1).
            owned = rank == 0 or i != 0
            param = torch.zeros(1, dtype=torch.bfloat16) if owned else None
            if owned:
                current[key] = torch.tensor([1 + rank], dtype=torch.bfloat16)
                previous[key] = param
            source.index.append(
                McoreParamExport(
                    key,
                    param,
                    ShardSpec((1,), gather_group=data, contributes=owned),
                    SimpleNamespace(megatron_to_hf=projection(key)),
                    None,
                    [(key, (2,))],
                )
            )
        source.keys = [key if (rank == 0 or i != 0) else None for i, key in enumerate(keys)]
        source.dtypes = source.output_dtypes = [torch.bfloat16] * len(keys)

        def publish(shards):
            return list(
                source.chunks(
                    shards,
                    previous,
                    full_names=set(),
                    metadata_group=meta,
                    device="cpu",
                    max_round_bytes=48,
                    staging_budget_bytes=48,
                )
            )

        missing = dict(current)
        if rank == 1:
            del missing[keys[-1]]
        with pytest.raises(RuntimeError, match="projection before sparse gather failed.*weight_31"):
            publish(missing)

        def broken(*args):
            raise ValueError("rejected native projection")

        if rank == 1:
            source.index[-1].probe.megatron_to_hf = broken
        with pytest.raises(RuntimeError, match="projection before sparse gather failed.*rejected native projection"):
            publish(current)
        if rank == 1:
            source.index[-1].probe.megatron_to_hf = projection(keys[-1])
        chunks = publish(current)
        stats = source.metrics["groups"][0]
        assert stats["rows"] == 32 and stats["ranks"] == [0, 1] and stats["peak_root_padded_bytes"] <= 48
        assert stats["local_gather_index_bytes"] == stats["local_index_bytes"] == (32 - rank) * 4
        if rank == 0:
            rows = [
                (entry.name, i, v)
                for chunk in chunks
                for entry in chunk
                for i, v in zip(entry.positions.tolist(), entry.values.tolist(), strict=True)
            ]
            assert rows == [(k, r, r + 1) for n, k in enumerate(keys) for r in range(1 if n == 0 else 2)]
        else:
            assert all(chunk == [] for chunk in chunks)
    finally:
        dist.destroy_process_group()


def test_one_bad_rank_votes_before_any_sparse_gather_and_peers_can_publish_again(tmp_path):
    torch.multiprocessing.start_processes(
        _projection_failures, args=((tmp_path / "projection-vote").as_uri(),), nprocs=2, start_method="fork"
    )


def _atomic_native_groups(rank, rendezvous):
    from relax.backends.megatron.weight_update.projection import McoreParamExport, ShardSpec

    timeout = timedelta(seconds=15)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timeout)
    try:
        meta = dist.group.WORLD
        tp = dist.new_group([0, 1], timeout=timeout)
        q = "model.layers.0.self_attn.q_a_proj.weight"
        kv = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
        source = BridgeShardSource(None)
        source.index, source.keys = [], []
        current, previous, calls = {}, {}, {}

        def projection(key):
            def project(tensor, _):
                calls[key] = calls.get(key, 0) + 1
                if key == "mixed":
                    first, second = [tensor.new_full((2,), float("nan")) for _ in range(2)]
                    first[rank], second[rank] = tensor[0], tensor[1]
                    return {q: first, "ordinary": second}
                return {kv if key == "peer" else key: tensor}

            return project

        for i in range(34):
            key = "mixed" if i == 0 else "peer" if i == 33 else f"ordinary_{i}"
            owned = key != "peer" or rank == 1
            old = torch.tensor([1 + rank, 0] if key == "mixed" else [7, 9], dtype=torch.bfloat16)
            new = old.clone()
            if key == "mixed":
                new[0], new[1] = 3 if rank == 0 else 2, 11 + rank
            if owned:
                current[key], previous[key] = new, old
            slots = [(q, (2,)), ("ordinary", (2,))] if key == "mixed" else [(kv if key == "peer" else key, (2,))]
            source.index.append(
                McoreParamExport(
                    key,
                    new if owned else None,
                    ShardSpec((2,), gather_group=tp if key == "mixed" else meta, contributes=owned),
                    SimpleNamespace(megatron_to_hf=projection(key)),
                    None,
                    slots,
                )
            )
            source.keys.append(key if owned else None)
            source.schema.update({name: (shape, torch.bfloat16) for name, shape in slots})
        source.dtypes = source.output_dtypes = [torch.bfloat16] * len(source.index)

        def publish(**options):
            return list(
                source.chunks(
                    current,
                    previous,
                    full_names=set(),
                    metadata_group=meta,
                    device="cpu",
                    max_round_bytes=128,
                    staging_budget_bytes=128,
                    **options,
                )
            )

        chunks = publish()
        if rank == 0:
            atomic = [chunk for chunk in chunks if chunk[0].atomic]
            assert len(atomic) == 1 and {entry.name for entry in atomic[0]} == {q, kv}
            expected = {q: [3, 2], kv: [7, 9]}
            for entry in atomic[0]:
                assert entry.positions is None and entry.shape == (2,)
                assert torch.equal(
                    entry.values.view(torch.int16), torch.tensor(expected[entry.name]).bfloat16().view(torch.int16)
                )
            sparse = [entry for chunk in chunks for entry in chunk if not entry.atomic]
            assert {entry.name for entry in sparse} == {"ordinary"}
            restored = torch.zeros(2, dtype=torch.bfloat16)
            for entry in sparse:
                restored[entry.positions.long()] = entry.values
            assert restored.tolist() == [11, 12]
        else:
            assert all(chunk == [] for chunk in chunks)
        # Mixed has current/confirmed sparse probes and one dense replay;
        # the unchanged peer is projected once, all ordinary rows stay untouched.
        assert calls == ({"mixed": 3} if rank == 0 else {"mixed": 3, "peer": 1})

        with pytest.raises(RuntimeError, match="native group admission failed.*wire frame budget"):
            publish(atomic_group_limit_bytes=7)
        with pytest.raises(RuntimeError, match="native group admission failed.*GPU workspace budget"):
            publish(gpu_budget_bytes=32)
        if rank == 1:
            current["mixed"][0] = float("nan")
        with pytest.raises(ValueError, match="Nonfinite changed source"):
            publish()
        if rank == 1:
            current["mixed"][0] = 2
            current["peer"][0] = previous["peer"][0] = float("nan")
        with pytest.raises(RuntimeError, match="native group projection failed.*Nonfinite native group source"):
            publish()
        if rank == 1:
            current["peer"][0] = previous["peer"][0] = 7

            def missing_word(tensor, _):
                return {kv: torch.stack((tensor[0], tensor.new_tensor(float("nan"))))}

            source.index[-1].probe.megatron_to_hf = missing_word
        with pytest.raises(RuntimeError, match="native group completeness failed.*Incomplete native group member"):
            publish()
    finally:
        dist.destroy_process_group()


def test_dependency_groups_replay_only_current_members_across_batches_and_source_groups(tmp_path):
    # Source grouping is under test; the tiny mapping fixture only supplies a
    # known HF layout. Projection, dirty agreement, gather and replay are real.
    torch.multiprocessing.start_processes(
        _atomic_native_groups, args=((tmp_path / "native-groups").as_uri(),), nprocs=2, start_method="fork"
    )


def test_sparse_ack_prefetch_borrows_bounded_views_and_fences_reuse(monkeypatch, tmp_path):
    from contextlib import nullcontext

    from relax.backends.megatron.weight_update import shard_snapshot
    from relax.backends.megatron.weight_update.projection import McoreParamExport, ShardSpec

    events = []

    class Stream:
        def wait_stream(self, other):
            events.append((self, "wait", other))

        def record_event(self):
            return object()

        def wait_event(self, event):
            events.append((self, "ready", event))

    compute, copies = Stream(), Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: compute)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: copies)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    # CPU tensors exercise real copying/projection; fake streams only record
    # required ordering, not physical CUDA overlap or DMA correctness.
    slab = torch.arange(40, dtype=torch.bfloat16)
    host = {str(i): slab[i * 4 : i * 4 + 4] for i in range(5)}
    host["large"] = slab[20:40]
    bank = SimpleNamespace(by_address={slab.data_ptr(): slab.view(torch.uint8)})
    previous = shard_snapshot.CudaShardInputs(host, torch.device("cpu"), 16, bank=bank)
    source = BridgeShardSource(None)
    source.keys = list(host)
    source.dtypes = source.output_dtypes = [torch.bfloat16] * len(host)
    source.index = [
        McoreParamExport(
            key,
            value,
            ShardSpec(tuple(value.shape)),
            SimpleNamespace(megatron_to_hf=lambda tensor, _, key=key: {key: tensor}),
            None,
            [(key, tuple(value.shape))],
        )
        for key, value in host.items()
    ]
    current = {key: value + 100 for key, value in host.items()}
    visited, addresses, static = [], [], {}
    with source._prefetch_rows(range(len(host)), previous, True, static=static) as rows:
        for i in rows:
            static["lease"] = i
            key = source.keys[i]
            active = previous.active.get(key)
            assert (active is None) == (key == "large")
            if active is not None:
                assert source._local(previous, key, "cpu").data_ptr() == active.data_ptr()
                assert torch.equal(active, host[key])
                addresses.append(active.data_ptr())
            _, counts, indices, values = source._project_local(i, current, previous, "cpu", True)
            assert counts.tolist() == [host[key].numel()]
            assert indices.tolist() == list(range(host[key].numel()))
            assert torch.equal(values, current[key])
            visited.append(i)
    assert visited == list(range(len(host))) and len(set(addresses)) == 2
    assert not static
    assert not previous.active and all(slot.numel() <= 16 for slot in previous._slots if slot is not None)
    assert sum(event[:2] == (copies, "wait") for event in events) == 5
    with pytest.raises(RuntimeError, match="projection failed"):
        with source._prefetch_rows(range(3), previous, True, static=static) as rows:
            next(rows)
            static["lease"] = object()
            raise RuntimeError("projection failed")
    assert not static and not previous.active and events[-1] == (copies, "wait", compute)
    previous.join_prefetch(compute)
    assert events[-1] == (compute, "wait", copies)
    # Unpinned host inputs and a disabled prefetch slot retain ordinary reads.
    for limit in (0, 16):
        fallback = shard_snapshot.CudaShardInputs(host, torch.device("cpu"), limit)
        with source._prefetch_rows(range(2), fallback, True) as rows:
            for i in rows:
                assert not fallback.active
                assert source._local(fallback, source.keys[i], "cpu").data_ptr() == host[source.keys[i]].data_ptr()
    dist.init_process_group("gloo", init_method=(tmp_path / "prefetch").as_uri(), rank=0, world_size=1)
    try:
        source.schema = {key: (tuple(value.shape), value.dtype) for key, value in host.items()}
        chunks = list(
            source.chunks(
                current,
                previous,
                full_names=set(),
                metadata_group=dist.group.WORLD,
                device="cpu",
                max_round_bytes=4096,
                staging_budget_bytes=4096,
            )
        )
        assert [entry.name for chunk in chunks for entry in chunk] == list(host)
        assert all(torch.equal(entry.values, current[entry.name]) for chunk in chunks for entry in chunk)
        assert source.metrics["static_nonzero_rows"] == 0  # ordinary CPU fallback
        assert source.metrics["groups"][0]["rows"] == len(host)
    finally:
        dist.destroy_process_group()


def test_static_copy_group_matches_projection_with_empty_nan_and_overlapping_ranges(monkeypatch):
    from relax.backends.megatron.weight_update.projection import McoreParamExport, ShardSpec

    source = BridgeShardSource(None)
    source.keys = ["empty", "mixed", "nan"]
    before = {key: torch.ones(12, dtype=torch.bfloat16) for key in source.keys}
    current = {key: value.clone() for key, value in before.items()}
    current["mixed"][[0, 5, 6, 7, 11]] = torch.tensor([-0.0, float("inf"), 3, 0, 5]).bfloat16()
    before["mixed"][2] = current["mixed"][2] = float("nan")
    current["nan"].copy_(current["mixed"])
    current["nan"][11] = float("nan")
    ranges = {"gate": (0, 6), "up": (6, 12), "overlap": (3, 9)}
    source.dtypes = source.output_dtypes = [torch.bfloat16] * 3
    source.index = [
        McoreParamExport(
            key,
            current[key],
            ShardSpec((12,)),
            None,
            None,
            [(name, (6,)) for name in ("other_expert", "up", "overlap", "gate")],
            local_hf_ranges=ranges,
        )
        for key in source.keys
    ]
    expected = [source._project_local(i, current, before, "cpu", True) for i in range(3)]
    previous = SimpleNamespace(active=before, device=torch.device("cpu"))
    group = [SimpleNamespace(name=i, src_rank=0) for i in range(3)]
    reads, cpu = [], torch.Tensor.cpu

    def count_read(tensor, *args, **kwargs):
        reads.append(tensor.numel())
        return cpu(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", count_read)
        static = source._static_masks(group, current, previous)
    assert len(reads) == 1 and set(static) == {0, 1}

    def no_dynamic_nonzero(*args, **kwargs):
        pytest.fail("eligible copy-group rows must not read dynamic nonzero counts")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "nonzero", no_dynamic_nonzero)
        actual = [source._project_local(i, current, before, "cpu", True, static=static[i]) for i in (0, 1)]
    actual.append(source._project_local(2, current, before, "cpu", True, static=static.get(2)))
    for result, reference in zip(actual, expected, strict=True):
        assert result[0] == reference[0]
        for value, want in zip(result[1:], reference[1:], strict=True):
            assert torch.equal(value.view(torch.int16), want.view(torch.int16))
