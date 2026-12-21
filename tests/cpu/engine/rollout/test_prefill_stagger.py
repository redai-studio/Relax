# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU async tests for P1-F GRPO leader-follower prefill staggering."""

from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from relax.engine.rollout.prefill_stagger import (
    GroupPrefillCoordinator,
    PrefillStaggerConfig,
    StaggerRole,
    bind_stagger_role,
    get_active_stagger_role,
    is_eligible_for_prefill_stagger,
    reset_stagger_role,
)


@dataclass
class _DummySample:
    prompt: str
    prompt_token_ids: list[int] | None = None
    response_length: int = 0
    status: str = "PENDING"


class TestPrefillStagger(unittest.IsolatedAsyncioTestCase):
    def test_eligibility_guards(self) -> None:
        cfg = PrefillStaggerConfig(enabled=True, min_prompt_tokens=4)
        group = [_DummySample(prompt="hello", prompt_token_ids=[1, 2, 3, 4, 5]) for _ in range(4)]
        self.assertTrue(is_eligible_for_prefill_stagger(cfg, group, evaluation=False))
        # Evaluation disabled
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, group, evaluation=True))
        # Single-item group disabled
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, group[:1]))
        # Heterogeneous prompts rejected
        hetero = [group[0], _DummySample(prompt="other", prompt_token_ids=[9, 8, 7, 6])]
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, hetero))
        # Partial resume (response_length > 0) rejected
        resumed = [group[0], _DummySample(prompt="hello", prompt_token_ids=[1, 2, 3, 4, 5], response_length=12)]
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, resumed))
        # Short prompt below min_prompt_tokens rejected
        short = [_DummySample(prompt="hi", prompt_token_ids=[1, 2]) for _ in range(4)]
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, short))
        # Custom generator path (args-level or sample-level) rejected
        custom_args = type("Args", (), {"custom_generate_function_path": "pkg.mod.fn"})()
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, group, args=custom_args))
        custom_sample = _DummySample(prompt="hello", prompt_token_ids=[1, 2, 3, 4, 5])
        custom_sample.generate_function_path = "pkg.mod.fn"  # type: ignore[attr-defined]
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, [group[0], custom_sample]))
        # Multi-engine without manual routing rejected; manual routing or single-engine allowed
        multi_engine_args = type("Args", (), {"rollout_num_gpus": 16, "rollout_num_gpus_per_engine": 8})()
        self.assertFalse(
            is_eligible_for_prefill_stagger(cfg, group, args=multi_engine_args, routing_policies=("cache_aware",))
        )
        self.assertTrue(
            is_eligible_for_prefill_stagger(cfg, group, args=multi_engine_args, routing_policies=("manual",))
        )
        single_engine_args = type("Args", (), {"rollout_num_gpus": 8, "rollout_num_gpus_per_engine": 8})()
        self.assertTrue(
            is_eligible_for_prefill_stagger(cfg, group, args=single_engine_args, routing_policies=("cache_aware",))
        )

    async def test_prefix_ready_releases_followers_without_waiting_for_decode(self) -> None:
        cfg = PrefillStaggerConfig(enabled=True, stagger_timeout_s=2.0, pre_dispatch_timeout_s=2.0)
        coord = GroupPrefillCoordinator(cfg)
        decode_gate = asyncio.Event()
        events: list[str] = []

        async def leader() -> None:
            events.append("leader_dispatch")
            coord.mark_leader_dispatched()
            await asyncio.sleep(0.02)
            events.append("prefix_ready")
            coord.mark_prefix_ready()
            # Decode continues much longer than follower start.
            await decode_gate.wait()
            coord.mark_leader_finished()

        async def follower(slot: int) -> str:
            reason = await coord.wait_for_leader()
            events.append(f"follower_{slot}_start")
            return reason

        leader_task = asyncio.create_task(leader())
        follower_tasks = [asyncio.create_task(follower(i)) for i in range(1, 4)]

        reasons = await asyncio.gather(*follower_tasks)
        self.assertEqual(reasons, ["prefix_ready"] * 3)
        self.assertFalse(leader_task.done())
        decode_gate.set()
        await leader_task
        self.assertEqual(events[:2], ["leader_dispatch", "prefix_ready"])

    async def test_stagger_timer_starts_at_leader_dispatch_not_creation(self) -> None:
        cfg = PrefillStaggerConfig(enabled=True, stagger_timeout_s=0.05, pre_dispatch_timeout_s=1.0)
        coord = GroupPrefillCoordinator(cfg)

        async def leader() -> None:
            # Leader spends 0.08s (> stagger_timeout_s) queuing before dispatch.
            await asyncio.sleep(0.08)
            coord.mark_leader_dispatched()
            await asyncio.sleep(0.2)
            coord.mark_leader_finished()

        t0 = asyncio.get_running_loop().time()
        lt = asyncio.create_task(leader())
        reason = await coord.wait_for_leader()
        elapsed = asyncio.get_running_loop().time() - t0
        self.assertEqual(reason, "stagger_timeout")
        # Must wait ~0.08s pre-dispatch + ~0.05s stagger = ~0.13s, not 0.05s total.
        self.assertGreaterEqual(elapsed, 0.11)
        lt.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await lt

    async def test_pre_dispatch_watchdog_releases_stalled_leader(self) -> None:
        cfg = PrefillStaggerConfig(enabled=True, stagger_timeout_s=1.0, pre_dispatch_timeout_s=0.04)
        coord = GroupPrefillCoordinator(cfg)
        reason = await coord.wait_for_leader()
        self.assertEqual(reason, "pre_dispatch_watchdog")

    async def test_leader_failure_immediately_wakes_followers(self) -> None:
        cfg = PrefillStaggerConfig(enabled=True, stagger_timeout_s=5.0, pre_dispatch_timeout_s=5.0)
        coord = GroupPrefillCoordinator(cfg)

        async def failing_leader() -> None:
            await asyncio.sleep(0.01)
            coord.mark_leader_finished(failed=True)

        lt = asyncio.create_task(failing_leader())
        reason = await asyncio.wait_for(coord.wait_for_leader(), timeout=0.5)
        await lt
        self.assertEqual(reason, "leader_failed")

    async def test_no_deadlock_with_permit_size_one_and_preserves_slot_seeds(self) -> None:
        """Followers wait BEFORE acquiring semaphore so concurrency=1 never
        deadlocks."""
        cfg = PrefillStaggerConfig(enabled=True, stagger_timeout_s=0.03, pre_dispatch_timeout_s=1.0)
        coord = GroupPrefillCoordinator(cfg)
        sem = asyncio.BoundedSemaphore(1)
        dispatch_order: list[int] = []
        observed_seeds: dict[int, int] = {}

        async def simulated_dispatch(slot: int, seed: int) -> tuple[int, int]:
            role = get_active_stagger_role()
            assert role is not None
            if not role.is_leader:
                await role.coordinator.wait_for_leader()
            try:
                async with sem:
                    if role.is_leader:
                        role.coordinator.mark_leader_dispatched()
                    dispatch_order.append(slot)
                    await asyncio.sleep(0.01)
                    observed_seeds[slot] = seed
                    return slot, seed
            finally:
                if role.is_leader:
                    role.coordinator.mark_leader_finished()

        async def run_slot(slot: int, seed: int) -> tuple[int, int]:
            tok = bind_stagger_role(StaggerRole(coordinator=coord, is_leader=(slot == 0), slot=slot))
            try:
                return await simulated_dispatch(slot, seed)
            finally:
                reset_stagger_role(tok)

        tasks = [asyncio.create_task(run_slot(slot, 1000 + slot)) for slot in range(8)]
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=2.0)
        self.assertEqual(dispatch_order[0], 0)
        self.assertEqual(len(results), 8)
        self.assertEqual(observed_seeds, {slot: 1000 + slot for slot in range(8)})
        summary = coord.summary()
        self.assertTrue(summary["leader_dispatched"])
        self.assertEqual(summary["followers_waited"], 7)


if __name__ == "__main__":
    unittest.main()
