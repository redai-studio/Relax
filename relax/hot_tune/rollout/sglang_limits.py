# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in SGLang scheduler limit backed by a preallocated request pool."""

from __future__ import annotations

import hmac
from pathlib import Path
from typing import TYPE_CHECKING, Any

from relax.hot_tune.rollout import read_update_token


if TYPE_CHECKING:
    import httpx


def _signature(token: str, limit: int) -> str:
    return hmac.digest(token.encode(), f"relax-autotune-running-limit:{limit}".encode(), "sha256").hex()


async def set_running_limit(
    client: httpx.AsyncClient, endpoint: str, limit: int, *, directory: Path, headers: dict[str, str] | None
) -> None:
    reply = await client.post(
        f"{endpoint}/set_internal_state",
        headers=headers,
        json={
            "rid": _signature(read_update_token(directory), limit),
            "server_args": {"relax_autotune_running_limit": limit},
        },
    )
    reply.raise_for_status()
    if reply.json() != [True]:
        raise RuntimeError("SGLang did not acknowledge the running limit at an idle boundary")


def install_running_limit(initial: int, directory: Path) -> None:
    from sglang.srt.managers.io_struct import SetInternalStateReqOutput
    from sglang.srt.managers.scheduler import Scheduler, get_context, get_parallel

    from .sglang_methods import _gather

    token = read_update_token(directory)
    init = Scheduler.__init__
    get_state = Scheduler.get_internal_state
    set_state = Scheduler.set_internal_state

    def apply_limit(self: Any, limit: int) -> None:
        # The prefill admission budget also uses this context field at PP=1.
        get_context().override("relax.autotune_running_limit", pp_max_micro_batch_size=limit)
        self.max_running_requests = limit

    def initialize(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        runner = self.tp_worker.model_runner
        graph = runner.decode_cuda_graph_runner
        self.relax_running_capacity = min(
            self.max_running_requests, runner.req_to_token_pool.size, get_parallel().pp_max_micro_batch_size
        )
        self.relax_capture_bs = list(graph.capture_bs) if graph is not None else []
        if not 0 < initial <= self.relax_running_capacity:
            raise ValueError("Initial scheduling limit exceeds the allocated SGLang request pool")
        apply_limit(self, initial)

    def read(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = get_state(self, *args, **kwargs)
        result.internal_state["relax_autotune_running_capacity"] = self.relax_running_capacity
        result.internal_state["relax_autotune_capture_bs"] = self.relax_capture_bs
        return result

    def update(self: Any, request: Any) -> Any:
        fields = request.server_args
        if "relax_autotune_running_limit" not in fields:
            return set_state(self, request)
        limit = fields["relax_autotune_running_limit"]
        accepted = (
            len(fields) == 1
            and type(limit) is int
            and 0 < limit <= self.relax_running_capacity
            and isinstance(request.rid, str)
            and hmac.compare_digest(request.rid.encode(), _signature(token, limit).encode())
            and (limit == self.max_running_requests or self.is_fully_idle())
        )
        votes = _gather(self.tp_cpu_group, (accepted, limit))
        accepted = all(ok and value == limit for ok, value in votes)
        if accepted:
            apply_limit(self, limit)
        return SetInternalStateReqOutput(updated=accepted)

    Scheduler.__init__ = initialize
    Scheduler.get_internal_state = read
    Scheduler.set_internal_state = update


def run_scheduler_with_running_limit(
    *args: Any, initial: int, directory: Path, scheduler_entrypoint: Any = None, **kwargs: Any
) -> Any:
    from sglang.srt.managers.scheduler import run_scheduler_process

    install_running_limit(initial, directory)
    return (scheduler_entrypoint or run_scheduler_process)(*args, **kwargs)
