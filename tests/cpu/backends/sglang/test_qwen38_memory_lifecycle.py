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
