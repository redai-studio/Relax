# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GPU-free execution of SGLang scheduler/weight-updater memory lifecycle methods.

Imports the installed scheduler and manager directly; only hardware and
collective boundaries are substituted in the single-process cases. Turbo NPU
communication sleep-backend cases skip automatically unless the installed
SGLang provides ``make_sleep_comm_backend``.
"""

from types import SimpleNamespace

import pytest
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import weight_updater


@pytest.fixture
def npu_comm_backend():
    if not hasattr(weight_updater, "make_sleep_comm_backend"):
        pytest.skip("Requires the SGLang FSDP Turbo NPU communication sleep backend")


@pytest.fixture
def lifecycle(monkeypatch):
    npu_comm = hasattr(weight_updater, "make_sleep_comm_backend")
    tp_consensus = (
        not npu_comm and not weight_updater.SchedulerWeightUpdaterManager.__dataclass_fields__["tp_cpu_group"].init
    )
    events = []
    ranks = SimpleNamespace(local_busy=False, peer_busy=False, votes=[])

    class Manager(weight_updater.SchedulerWeightUpdaterManager):
        def _sleep_comm_backend(self):
            return None

    updater = object.__new__(Manager)
    updater.offload_tags = set()
    scheduler = object.__new__(Scheduler)
    updater.scheduler = None
    updater.tp_cpu_group = object()
    updater.draft_worker = None
    scheduler.weight_updater = updater
    if tp_consensus or npu_comm:
        scheduler.pause_state = SimpleNamespace(paused=False)
    else:
        scheduler._engine_paused = False
    scheduler.uocr_runtime = None
    scheduler.invariant_checker = SimpleNamespace(run=lambda *_: None)
    scheduler.gc_freezer = SimpleNamespace(on_cache_reset=lambda: None)
    scheduler.draft_worker = None
    scheduler.waiting_queue = []
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.is_fully_idle = lambda **_: True

    def clear_pool():
        assert "kv_cache" not in updater.offload_tags
        events.append("clear_pool")

    def pause(tag):
        assert (tag in updater.offload_tags) == (not tp_consensus and not npu_comm)
        events.append(f"pause:{tag}")

    scheduler.tree_cache = SimpleNamespace(reset=clear_pool)
    scheduler.req_to_token_pool = SimpleNamespace(clear=clear_pool, reset_aux_cache_allocator=clear_pool)
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(clear=clear_pool)
    scheduler.grammar_manager = SimpleNamespace(clear=clear_pool)
    scheduler.metrics_reporter = SimpleNamespace(reset_metrics=clear_pool, is_stats_logging_rank=False)
    monkeypatch.setattr(scheduler_module.current_platform, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(weight_updater, "_export_static_state", lambda _: events.append("export_static_state"))
    if npu_comm:
        monkeypatch.setattr(weight_updater, "control_request_all_gather_object", lambda value: [value])
        monkeypatch.setattr(weight_updater, "control_request_barrier", lambda: events.append("barrier"))
        monkeypatch.setattr(
            weight_updater, "resolve_release_tags", lambda tags: list(tags or ["kv_cache", "weights", "cuda_graph"])
        )
    else:

        def all_reduce(busy, *, op, group):
            assert op == weight_updater.torch.distributed.ReduceOp.MAX and group is updater.tp_cpu_group
            assert busy.tolist() == [int(ranks.local_busy)]
            ranks.votes.append(busy.item())
            if ranks.peer_busy:
                busy.fill_(1)

        def barrier(group):
            assert group is updater.tp_cpu_group
            events.append("barrier")

        monkeypatch.setattr(weight_updater.torch.distributed, "barrier", barrier)
        monkeypatch.setattr(weight_updater.torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(
        weight_updater.torch,
        "get_device_module",
        lambda: SimpleNamespace(synchronize=lambda: events.append("synchronize")),
    )
    updater.flush_cache = scheduler.flush_cache
    updater.is_fully_idle = lambda **_: not ranks.local_busy
    updater.memory_saver_adapter = SimpleNamespace(pause=pause)
    updater._assert_weight_cache_inactive = lambda _: None
    updater.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=object()))
    return SimpleNamespace(
        scheduler=scheduler, updater=updater, events=events, tp_consensus=tp_consensus, npu_comm=npu_comm, ranks=ranks
    )


def test_qwen38_flush_skips_unmapped_kv_pools(lifecycle):
    lifecycle.updater.offload_tags.add("kv_cache")
    assert lifecycle.scheduler.flush_cache()
    assert lifecycle.scheduler.flush_cache()
    assert lifecycle.events == []


def test_qwen38_live_flush_clears_pools_and_busy_flush_preserves_them(lifecycle):
    assert lifecycle.scheduler.flush_cache(empty_cache=False)
    assert lifecycle.events == ["clear_pool"] * 6
    lifecycle.events.clear()
    lifecycle.scheduler.is_fully_idle = lambda **_kwargs: False
    assert not lifecycle.scheduler.flush_cache()
    assert lifecycle.events == []


@pytest.mark.parametrize("tags", [["kv_cache"], None, []])
def test_qwen38_release_flushes_before_marking_and_unmapping_kv(lifecycle, tags):
    result = lifecycle.updater.release_memory_occupation(SimpleNamespace(tags=tags))
    expected = ["clear_pool"] * 6
    # Both NPU backends must finish the cache reset before TMS unmaps KV.
    expected.extend(["empty_cache", "synchronize", "pause:kv_cache"])
    if not tags:
        expected.extend(["export_static_state", "barrier", "pause:weights", "pause:cuda_graph"])
    expected.append("synchronize")
    if lifecycle.tp_consensus:
        assert result.success and lifecycle.ranks.votes == [0]
    if lifecycle.tp_consensus or lifecycle.npu_comm:
        expected.append("barrier")
    assert lifecycle.events == expected
    assert lifecycle.updater.offload_tags == set(tags or ["kv_cache", "weights", "cuda_graph"])
    before = list(lifecycle.events)
    assert lifecycle.scheduler.flush_cache()
    assert lifecycle.events == before


def test_qwen38_failed_flush_does_not_publish_offload_state_or_unmap(lifecycle):
    lifecycle.updater.flush_cache = lambda **_: False
    request = SimpleNamespace(tags=["kv_cache"])
    if lifecycle.npu_comm:
        result = lifecycle.updater.release_memory_occupation(request)
        assert not result.success
        assert result.message == "Cache flush failed"
    else:
        with pytest.raises(AssertionError, match="Cache flush failed"):
            lifecycle.updater.release_memory_occupation(request)
    assert lifecycle.updater.offload_tags == set()
    assert lifecycle.events == []


def test_qwen38_weights_only_release_does_not_touch_kv_pools(lifecycle):
    lifecycle.updater.release_memory_occupation(SimpleNamespace(tags=["weights"]))
    expected = ["export_static_state", "barrier", "pause:weights", "synchronize"]
    if lifecycle.tp_consensus or lifecycle.npu_comm:
        expected.append("barrier")
    assert lifecycle.events == expected
    assert lifecycle.updater.offload_tags == {"weights"}
    assert lifecycle.scheduler.flush_cache()


def test_qwen38_busy_rank_prevents_release(lifecycle):
    request = SimpleNamespace(tags=None)
    lifecycle.ranks.local_busy = True
    if lifecycle.npu_comm:
        assert not lifecycle.updater.release_memory_occupation(request).success
    elif lifecycle.tp_consensus:
        assert not lifecycle.updater.release_memory_occupation(request).success
        lifecycle.ranks.local_busy = False
        lifecycle.ranks.peer_busy = True
        assert not lifecycle.updater.release_memory_occupation(request).success
        assert lifecycle.ranks.votes == [1, 0]
    else:
        with pytest.raises(AssertionError, match="idle"):
            lifecycle.updater.release_memory_occupation(request)
    assert not lifecycle.updater.offload_tags
    assert lifecycle.events == []


def test_qwen38_pause_failure_stops_release_and_preserves_completed_tags(lifecycle):
    updater = lifecycle.updater
    pause = updater.memory_saver_adapter.pause

    def fail_weights(tag):
        if tag == "weights":
            raise RuntimeError("weight pause failed")
        pause(tag)

    updater.memory_saver_adapter.pause = fail_weights
    request = SimpleNamespace(tags=None)
    with pytest.raises(RuntimeError, match="weight pause failed"):
        updater.release_memory_occupation(request)
    assert lifecycle.events[-3:] == ["pause:kv_cache", "export_static_state", "barrier"]
    if lifecycle.tp_consensus or lifecycle.npu_comm:
        assert updater.offload_tags == {"kv_cache"}
        updater.memory_saver_adapter.pause = pause
        lifecycle.events.clear()
        assert updater.release_memory_occupation(request).success
        assert lifecycle.events == [
            "export_static_state",
            "barrier",
            "pause:weights",
            "pause:cuda_graph",
            "synchronize",
            "barrier",
        ]
        assert updater.offload_tags == {"kv_cache", "weights", "cuda_graph"}


class _FakeCommBackend:
    """Fails the first resume so the retry path is exercised."""

    tag = "comm"
    resume_requires = ("kv_cache",)
    handles_cuda_graph = False

    def __init__(self):
        self.resume_calls = 0

    def unsupported_reason(self):
        return None

    def agree(self, _decision):
        return True

    def resume(self):
        self.resume_calls += 1
        if self.resume_calls == 1:
            raise RuntimeError("transient communication resume failure")


@pytest.fixture
def resume_lifecycle(monkeypatch, npu_comm_backend):
    monkeypatch.setattr(weight_updater, "control_request_all_gather_object", lambda value: [value])
    events = []
    backend = _FakeCommBackend()

    class _Manager(weight_updater.SchedulerWeightUpdaterManager):
        def _sleep_comm_backend(self):
            return backend

    # Real manager, real module globals, tag resolution and response type; only
    # the hardware side (backend and memory saver) is faked.
    updater = object.__new__(_Manager)
    updater.offload_tags = {"kv_cache", "comm"}
    updater.scheduler = None
    updater.memory_saver_adapter = SimpleNamespace(
        resume=lambda tag: events.append(f"resume:{tag}"),
        pause=lambda tag: events.append(f"pause:{tag}"),
    )
    return SimpleNamespace(
        updater=updater,
        backend=backend,
        events=events,
        request_type=ResumeMemoryOccupationReqInput,
    )


def test_qwen38_resume_retry_rebuilds_communication_domains(resume_lifecycle):
    request = resume_lifecycle.request_type(tags=["kv_cache"])

    first = resume_lifecycle.updater.resume_memory_occupation(request)
    assert first.success is False
    assert resume_lifecycle.backend.resume_calls == 1
    assert resume_lifecycle.updater.offload_tags == {"comm"}

    second = resume_lifecycle.updater.resume_memory_occupation(request)
    assert second.success is True
    assert resume_lifecycle.backend.resume_calls == 2
    assert resume_lifecycle.updater.offload_tags == set()


@pytest.mark.parametrize("local_failure", [False, True])
def test_qwen38_restore_failure_blocks_collective_rebuild(resume_lifecycle, local_failure):
    state = resume_lifecycle
    decisions = []

    def agree(decision):
        decisions.append(decision)
        return True if len(decisions) == 1 else False

    state.backend.agree = agree
    if local_failure:

        def fail_restore(tag):
            raise RuntimeError("injected KV restore OOM")

        state.updater.memory_saver_adapter.resume = fail_restore
    result = state.updater.resume_memory_occupation(state.request_type(tags=["kv_cache"]))
    assert not result.success
    assert decisions == [True, not local_failure]
    assert state.backend.resume_calls == 0
    assert "comm" in state.updater.offload_tags


def test_partial_comm_release_retry_runs_backend_again(npu_comm_backend, lifecycle, monkeypatch):
    class Backend:
        tag = "comm"
        handles_cuda_graph = False

        def __init__(self):
            self.calls = 0

        def unsupported_reason(self):
            return None

        def agree(self, decision):
            return decision

        def release(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("group B destroy failed after group A")

    backend = Backend()
    monkeypatch.setattr(
        weight_updater, "get_parallel", lambda: SimpleNamespace(tp_group=SimpleNamespace(cpu_group=None))
    )
    monkeypatch.setattr(weight_updater, "make_sleep_comm_backend", lambda **kwargs: backend)
    lifecycle.updater = weight_updater.SchedulerWeightUpdaterManager(
        tp_worker=SimpleNamespace(),
        draft_worker=None,
        memory_saver_adapter=SimpleNamespace(),
        flush_cache=lambda **kwargs: True,
        is_fully_idle=lambda **kwargs: True,
    )
    assert not hasattr(lifecycle.updater, "__dict__")
    request = SimpleNamespace(tags=["comm"])
    assert not lifecycle.updater.release_memory_occupation(request).success
    assert "comm" in lifecycle.updater.offload_tags
    assert lifecycle.updater.release_memory_occupation(request).success
    assert backend.calls == 2
    assert lifecycle.updater.release_memory_occupation(request).success
    assert backend.calls == 2


def _weights_failure_worker(rank, rendezvous, full):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:

        def gather(value):
            values = [None, None]
            dist.all_gather_object(values, value, group=dist.group.WORLD)
            return values

        class Backend:
            tag = "comm"
            handles_cuda_graph = False
            resume_requires = {"weights", "kv_cache"}

            def unsupported_reason(self):
                return None

            def agree(self, decision):
                return all(gather(decision))

            def resume(self):
                raise AssertionError("must not rebuild after failed weights restore")

        class Manager(weight_updater.SchedulerWeightUpdaterManager):
            def _sleep_comm_backend(self):
                return Backend() if full else None

        updater = object.__new__(Manager)
        updater.offload_tags = {"weights", "kv_cache", "comm"} if full else {"weights"}
        updater.scheduler = None
        updater.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=object()))
        updater.stashed_model_static_state = object()
        updater._assert_weight_cache_inactive = lambda _: None

        def resume(tag):
            if rank == 1 and tag == "weights":
                raise RuntimeError("injected rank 1 weights OOM")

        updater.memory_saver_adapter = SimpleNamespace(resume=resume)
        with (
            patch.object(weight_updater, "control_request_all_gather_object", gather),
            patch.object(weight_updater, "control_request_barrier", lambda: dist.barrier(group=dist.group.WORLD)),
            patch.object(weight_updater, "_import_static_state", lambda *args: None),
        ):
            tags = ["weights", "kv_cache", "comm"] if full else ["weights"]
            result = updater.resume_memory_occupation(ResumeMemoryOccupationReqInput(tags=tags))
        if result.success or "Weights restore failed" not in result.message:
            raise AssertionError(f"rank {rank}: {result}")
        if "weights" not in updater.offload_tags:
            raise AssertionError("failed weight restore must remain retryable")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("full", [False, True], ids=["weights-only", "full-resume"])
def test_weights_failure_returns_on_both_real_gloo_ranks(npu_comm_backend, tmp_path, full):
    import torch.multiprocessing as mp

    mp.spawn(_weights_failure_worker, args=(str(tmp_path / "rendezvous"), full), nprocs=2, join=True)


def _kv_retry_worker(rank, rendezvous, explicit):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=25)
    )
    try:

        def gather(value):
            values = [None, None]
            dist.all_gather_object(values, value, group=dist.group.WORLD)
            return values

        class Backend:
            tag = "comm"
            handles_cuda_graph = True
            resume_requires = {"kv_cache"}
            calls = 0

            def unsupported_reason(self):
                return None

            def agree(self, decision):
                return all(gather(decision))

            def resume(self):
                self.calls += 1

        backend = Backend()
        fail = [True]

        def resume(tag):
            if rank == 1 and tag == "kv_cache" and fail[0]:
                fail[0] = False
                raise RuntimeError("KV restore fails once on rank 1")

        with (
            patch.object(
                weight_updater,
                "get_parallel",
                lambda: SimpleNamespace(tp_group=SimpleNamespace(cpu_group=dist.group.WORLD)),
            ),
            patch.object(weight_updater, "make_sleep_comm_backend", lambda **kwargs: backend),
            patch.object(weight_updater, "control_request_all_gather_object", gather),
        ):
            updater = weight_updater.SchedulerWeightUpdaterManager(
                tp_worker=SimpleNamespace(),
                draft_worker=None,
                memory_saver_adapter=SimpleNamespace(resume=resume),
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
                offload_tags={"kv_cache", "cuda_graph", "comm"},
            )
            tags = ["kv_cache", "cuda_graph"] if explicit else None
            request = ResumeMemoryOccupationReqInput(tags=tags)
            if updater.resume_memory_occupation(request).success:
                raise AssertionError("first restore must fail on both ranks")
            result = updater.resume_memory_occupation(request)
            if not result.success or updater.offload_tags or backend.calls != 1:
                raise AssertionError(f"rank {rank}: {result}, {updater.offload_tags}, {backend.calls}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("explicit", [False, True], ids=["tagless", "explicit-tags"])
def test_production_manager_kv_retry_agrees_on_both_ranks(npu_comm_backend, tmp_path, explicit):
    import torch.multiprocessing as mp

    mp.spawn(_kv_retry_worker, args=(str(tmp_path / "kv-retry"), explicit), nprocs=2, join=True)
def _backend_resume_failure_worker(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        def gather(value):
            values = [None, None]
            dist.all_gather_object(values, value, group=dist.group.WORLD)
            return values

        class Backend:
            tag = "comm"
            handles_cuda_graph = True
            resume_requires = {"kv_cache"}

            def __init__(self):
                self.fail_once = rank == 1
                self.committed = False

            def unsupported_reason(self):
                return None

            def agree(self, decision):
                return all(gather(decision))

            def resume(self):
                if self.fail_once:
                    self.fail_once = False
                    raise RuntimeError("injected backend.resume failure on rank 1")

            def commit_resume(self):
                self.committed = True

        backend = Backend()
        with (
            patch.object(
                weight_updater,
                "get_parallel",
                lambda: SimpleNamespace(
                    tp_group=SimpleNamespace(cpu_group=dist.group.WORLD)
                ),
            ),
            patch.object(
                weight_updater,
                "make_sleep_comm_backend",
                lambda **kwargs: backend,
            ),
            patch.object(weight_updater, "control_request_all_gather_object", gather),
        ):
            updater = weight_updater.SchedulerWeightUpdaterManager(
                tp_worker=SimpleNamespace(),
                draft_worker=None,
                memory_saver_adapter=SimpleNamespace(
                    resume=lambda tag: None, pause=lambda tag: None
                ),
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
                offload_tags={"kv_cache", "cuda_graph", "comm"},
            )
            request = ResumeMemoryOccupationReqInput(
                tags=["kv_cache", "cuda_graph"]
            )
            first = updater.resume_memory_occupation(request)
            first_states = gather(
                (first.success, tuple(sorted(updater.offload_tags)), backend.committed)
            )
            expected_failure = (False, ("comm", "cuda_graph"), False)
            if first_states != [expected_failure, expected_failure]:
                raise AssertionError(
                    f"rank {rank}: divergent first resume {first_states}"
                )

            second = updater.resume_memory_occupation(request)
            second_states = gather(
                (second.success, tuple(sorted(updater.offload_tags)), backend.committed)
            )
            if second_states != [(True, (), True), (True, (), True)]:
                raise AssertionError(
                    f"rank {rank}: divergent retry {second_states}"
                )
    finally:
        dist.destroy_process_group()


def test_backend_resume_failure_returns_on_both_ranks(npu_comm_backend, tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(
        _backend_resume_failure_worker,
        args=(str(tmp_path / "backend-resume-failure"),),
        nprocs=2,
        join=True,
    )
