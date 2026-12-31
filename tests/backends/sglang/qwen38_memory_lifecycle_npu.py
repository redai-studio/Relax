# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""NPU-only SGLang memory lifecycle regression cases."""

from types import SimpleNamespace

import pytest
from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput
from sglang.srt.managers.scheduler_components import weight_updater


@pytest.fixture
def npu_comm_backend():
    if not hasattr(weight_updater, "make_sleep_comm_backend"):
        pytest.skip("Requires the SGLang FSDP Turbo NPU communication sleep backend")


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
                lambda: SimpleNamespace(tp_group=SimpleNamespace(cpu_group=dist.group.WORLD)),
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
                memory_saver_adapter=SimpleNamespace(resume=lambda tag: None, pause=lambda tag: None),
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
                offload_tags={"kv_cache", "cuda_graph", "comm"},
            )
            request = ResumeMemoryOccupationReqInput(tags=["kv_cache", "cuda_graph"])
            first = updater.resume_memory_occupation(request)
            first_states = gather((first.success, tuple(sorted(updater.offload_tags)), backend.committed))
            expected_failure = (False, ("comm", "cuda_graph"), False)
            if first_states != [expected_failure, expected_failure]:
                raise AssertionError(f"rank {rank}: divergent first resume {first_states}")

            second = updater.resume_memory_occupation(request)
            second_states = gather((second.success, tuple(sorted(updater.offload_tags)), backend.committed))
            if second_states != [(True, (), True), (True, (), True)]:
                raise AssertionError(f"rank {rank}: divergent retry {second_states}")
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
