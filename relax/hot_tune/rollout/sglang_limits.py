# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Idle-boundary controls for a fixed SGLang scheduler and its preallocated resources."""

from __future__ import annotations

import hmac
import json
import logging
from typing import TYPE_CHECKING, Any

from relax.hot_tune.rollout import read_update_token

from .targets import SCHEDULER_FIELDS


if TYPE_CHECKING:
    from pathlib import Path

    import httpx


# SetInternalStateReq accepts numbers only. Zero restores the launch setting.
_POLICIES = ("fcfs", "lpm")
_WIRE = {name: f"relax_autotune_{name}" for name in SCHEDULER_FIELDS}
_WIRE["max_running_requests"] = "relax_autotune_running_limit"


def _signature(token: str, fields: dict) -> str:
    return hmac.digest(token.encode(), json.dumps(fields, sort_keys=True).encode(), "sha256").hex()


def _encode(settings: dict) -> dict:
    fields = {}
    for key, value in settings.items():
        if key == "schedule_policy" and value is not None:
            value = _POLICIES.index(value) + 1
        fields[_WIRE[key]] = 0 if value is None else value
    return fields


async def set_scheduler(
    client: httpx.AsyncClient, endpoint: str, settings: dict, *, directory: Path, headers: dict[str, str] | None
) -> None:
    fields = _encode(settings)
    reply = await client.post(
        f"{endpoint}/set_internal_state",
        headers=headers,
        json={"rid": _signature(read_update_token(directory), fields), "server_args": fields},
    )
    reply.raise_for_status()
    if reply.json() != [True]:
        raise RuntimeError(f"SGLang did not acknowledge {settings} at an idle boundary")


class SchedulerSettings:
    def __init__(self, scheduler: Any, initial: int, benchmark: bool):
        from sglang.srt.managers.scheduler import get_parallel

        self.scheduler = scheduler
        self.benchmark = benchmark
        self.runner = scheduler.tp_worker.model_runner
        self.capacity = min(
            scheduler.max_running_requests, self.runner.req_to_token_pool.size, get_parallel().pp_max_micro_batch_size
        )
        if not 0 < initial <= self.capacity:
            raise ValueError(f"Initial scheduling limit {initial} exceeds request capacity {self.capacity}")
        self.chunk_capacity = scheduler.chunked_prefill_size
        self.graph_limit = None
        self.graph_skips = 0
        graph = self.runner.decode_cuda_graph_runner
        if benchmark and graph is not None:
            self._guard_graph(graph)
        self.apply({"max_running_requests": initial})
        self.initial = self.read()

    def _guard_graph(self, graph):
        can_run = graph.can_run_graph

        def allowed(batch):
            eligible = can_run(batch)
            if eligible and self.graph_limit is not None and batch.batch_size > self.graph_limit:
                self.graph_skips += 1
                return False
            return eligible

        graph.can_run_graph = allowed

    def capture_batches(self):
        graph = self.runner.decode_cuda_graph_runner
        return list(graph.capture_bs) if graph is not None else []

    def read(self) -> dict:
        from sglang.srt.managers.scheduler import get_schedule

        s = self.scheduler
        values = {"max_running_requests": s.max_running_requests}
        if self.benchmark:
            values.update(
                schedule_policy=s.policy.policy.value,
                prefill_max_requests=get_schedule().prefill_max_requests,
                chunked_prefill_size=s.chunked_prefill_size,
                cuda_graph_max_bs_decode=self.graph_limit,
            )
        return values

    def prepare(self, fields):
        from sglang.srt.managers.schedule_policy import SchedulePolicy

        s = self.scheduler
        values = {}
        for name, key in _WIRE.items():
            if key not in fields:
                continue
            value = fields[key]
            if type(value) is not int or value < 0 or name not in self.initial:
                raise ValueError(f"Unsupported scheduler update {name}={value}")
            if value == 0:
                value = self.initial[name]
            elif name == "schedule_policy":
                value = _POLICIES[value - 1]
            values[name] = value
        if len(values) != len(fields):
            raise ValueError(f"Unknown scheduler fields {list(fields)}")
        if len(values) > 1 and set(values) != {"max_running_requests", "chunked_prefill_size"}:
            raise ValueError(f"Invalid scheduler combination {values}")
        if values.get("max_running_requests", 0) > self.capacity:
            raise ValueError(f"Cannot exceed request capacity {self.capacity}")
        if "chunked_prefill_size" in values:
            size = values["chunked_prefill_size"]
            align = s.truncation_align_size
            if (
                not self.chunk_capacity
                or not size
                or not 0 < size <= self.chunk_capacity
                or size % s.page_size
                or (align is not None and size < align)
                or s.dynamic_chunk_sizer is not None
            ):
                raise ValueError(
                    f"Invalid chunk size {size} for fixed capacity {self.chunk_capacity}, "
                    f"page size {s.page_size}, truncation alignment {align}"
                )
        limit = values.get("cuda_graph_max_bs_decode")
        if limit is not None and limit not in self.capture_batches():
            raise ValueError(f"Decode replay limit {limit} must be a captured batch size")
        policy = None
        if "schedule_policy" in values:
            if s.enable_priority_scheduling and values["schedule_policy"] == "lpm":
                raise ValueError("LPM does not support priority scheduling")
            policy = SchedulePolicy(
                values["schedule_policy"],
                s.tree_cache,
                s.enable_hierarchical_cache,
                s.enable_priority_scheduling,
                s.schedule_low_priority_values_first,
            )
            if policy.policy.value != values["schedule_policy"]:
                raise ValueError(f"Cache does not support {values['schedule_policy']}")
        return values, policy

    def apply(self, values, policy=None):
        from sglang.srt.managers.scheduler import get_context

        s = self.scheduler
        overrides = {
            k: v for k, v in values.items() if k in ("schedule_policy", "chunked_prefill_size", "prefill_max_requests")
        }
        if "max_running_requests" in values:
            overrides["pp_max_micro_batch_size"] = values["max_running_requests"]
        get_context().override("relax.hot_tune", **overrides)
        if "max_running_requests" in values:
            s.max_running_requests = values["max_running_requests"]
        if "chunked_prefill_size" in values:
            s.chunked_prefill_size = values["chunked_prefill_size"]
        if policy is not None:
            s.schedule_policy = values["schedule_policy"]
            s.policy = policy
        if "cuda_graph_max_bs_decode" in values:
            self.graph_limit = values["cuda_graph_max_bs_decode"]


def install_running_limit(initial: int, directory: Path, benchmark: bool, overrides: tuple) -> None:
    from sglang.srt.managers.io_struct import SetInternalStateReqOutput
    from sglang.srt.managers.scheduler import Scheduler

    from .sglang_methods import _gather

    token = read_update_token(directory)
    init = Scheduler.__init__
    get_state = Scheduler.get_internal_state
    set_state = Scheduler.set_internal_state

    def initialize(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        self.relax_settings = SchedulerSettings(self, initial, benchmark)
        for name, value in overrides:
            self.relax_settings.apply(*self.relax_settings.prepare(_encode({name: value})))

    def read(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = get_state(self, *args, **kwargs)
        knobs = self.relax_settings
        result.internal_state.update(
            relax_autotune_running_capacity=knobs.capacity,
            relax_autotune_capture_bs=knobs.capture_batches(),
            relax_autotune_graph_skips=knobs.graph_skips,
            relax_autotune_settings=knobs.read(),
            relax_autotune_initial=knobs.initial,
        )
        return result

    def update(self: Any, request: Any) -> Any:
        fields = request.server_args
        if not any(key in fields for key in _WIRE.values()):
            return set_state(self, request)
        accepted = isinstance(request.rid, str) and hmac.compare_digest(
            request.rid.encode(), _signature(token, fields).encode()
        )
        knobs = self.relax_settings
        prepared = None
        if accepted:
            try:
                values, policy = knobs.prepare(fields)
                current = knobs.read()
                # A rejected update may be retried with the previous settings while requests are live.
                unchanged = all(current[k] == v for k, v in values.items())
                if unchanged or self.is_fully_idle():
                    prepared = values, policy
            except Exception:
                logging.exception("Failed to prepare scheduler update %s", fields)
        votes = _gather(self.tp_cpu_group, prepared[0] if prepared else None)
        if not prepared or any(vote != prepared[0] for vote in votes):
            return SetInternalStateReqOutput(updated=False)
        try:
            if not unchanged:
                knobs.apply(*prepared)
            actual = knobs.read()
            verified = all(actual[k] == v for k, v in prepared[0].items())
        except Exception:
            logging.exception("Failed to apply scheduler update %s", fields)
            verified = False
        return SetInternalStateReqOutput(updated=all(_gather(self.tp_cpu_group, verified)))

    Scheduler.__init__ = initialize
    Scheduler.get_internal_state = read
    Scheduler.set_internal_state = update


def run_scheduler_with_running_limit(
    *args: Any,
    initial: int,
    directory: Path,
    benchmark: bool = False,
    overrides: tuple = (),
    scheduler_entrypoint: Any = None,
    **kwargs: Any,
) -> Any:
    from sglang.srt.managers.scheduler import run_scheduler_process

    install_running_limit(initial, directory, benchmark, overrides)
    return (scheduler_entrypoint or run_scheduler_process)(*args, **kwargs)
