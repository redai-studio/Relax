# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Serialize shared-GPU handoffs without duplicating role residency state."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import ray


async def _call_role_owner(owner: Any, method: str) -> None:
    await getattr(owner, method).remote()


@ray.remote(num_cpus=0, num_gpus=0)
class PhaseCoordinator:
    """Coordinate role owners; each Manager retains its admission ledger.

    ``initial_phase`` must describe the startup layout already established by
    the caller. Roles in other phases must have completed their initial
    offload. A failed transition deliberately blocks subsequent handoffs until
    recovery reconstructs the coordinator from confirmed Manager state.
    """

    def __init__(
        self,
        phases: Mapping[str, tuple[Any, ...]],
        initial_phase: str,
        call: Callable[[Any, str], Awaitable[None]] = _call_role_owner,
        *,
        independent_owner: Any = None,
    ) -> None:
        self._phases = dict(phases)
        self._phase = initial_phase
        self._call = call
        self._lock = asyncio.Lock()
        self._failure: BaseException | None = None
        self._independent_owner = independent_owner
        self._round_completed: bool | None = None
        self._training_ready = False
        self._round_lock = asyncio.Lock()

    async def begin_round(self) -> None:
        if self._independent_owner is None:
            async with self._round_lock:
                if self._round_completed is False:
                    raise RuntimeError("Shared rollout has an unfinished generation round")
                self._round_completed = False
                self._training_ready = False
                await self.switch("inference")

    def complete_round(self) -> None:
        self._round_completed = True

    async def offload(self) -> None:
        if self._independent_owner is not None:
            await self._independent_owner.pool_call.remote("offload")
            return
        async with self._round_lock:
            if self._round_completed is False:
                raise RuntimeError("Cannot release shared rollout GPUs before generation and scoring complete")
            await self.switch("startup")
            self._training_ready = self._round_completed is True

    async def get_status(self) -> str:
        if self._independent_owner is not None:
            return await self._independent_owner.pool_call.remote("get_status")
        return "offload" if self._training_ready else "onload"

    async def switch(self, phase: str) -> None:
        if phase not in self._phases:
            raise ValueError(f"Unknown phase: {phase}")
        async with self._lock:
            if self._failure is not None:
                if phase == "startup" and not self._phases[phase]:
                    # Failed onload may have changed residency without advancing
                    # the phase. Teardown must retry every possible owner, while
                    # generation remains blocked until the task is rebuilt.
                    seen = set()
                    for name, owners in self._phases.items():
                        if name == "resident":
                            continue
                        for owner in owners:
                            if id(owner) not in seen:
                                seen.add(id(owner))
                                await self._call(owner, "offload")
                    return
                raise RuntimeError("Shared GPU handoff requires recovery") from self._failure
            if phase == self._phase:
                return
            transition = asyncio.create_task(self._switch(phase))
            cancelled = False
            while not transition.done():
                try:
                    await asyncio.shield(transition)
                except asyncio.CancelledError:
                    cancelled = True
            transition.result()
            if cancelled:
                raise asyncio.CancelledError

    async def _switch(self, phase: str) -> None:
        try:
            # Each offload closes admission, drains permits and confirms release.
            # Never activate any next-phase owner before all releases succeed.
            for owner in self._phases[self._phase]:
                await self._call(owner, "offload")
            for owner in self._phases[phase]:
                await self._call(owner, "onload")
        except BaseException as exc:
            self._failure = exc
            raise
        self._phase = phase
