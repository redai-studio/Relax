# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU async tests for P1-F GRPO leader-follower prefill staggering."""

from __future__ import annotations

import asyncio
import unittest
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from relax.engine.rollout.prefill_stagger import (
    GroupPrefillCoordinator,
    PrefillStaggerConfig,
    is_eligible_for_prefill_stagger,
)


@dataclass
class _DummySample:
    prompt: str
    prompt_token_ids: list[int] | None = None
    response_length: int = 0
    status: str = "PENDING"
    generate_function_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    multimodal_inputs: dict[str, Any] | None = None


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
        # Short prompt below min_prompt_tokens rejected (direct IDs & metadata preencoded IDs)
        short = [_DummySample(prompt="hi", prompt_token_ids=[1, 2]) for _ in range(4)]
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, short))
        meta_short = [_DummySample(prompt="hi", metadata={"prompt_token_ids": [1, 2]}) for _ in range(4)]
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, meta_short))
        meta_long = [_DummySample(prompt="long", metadata={"prompt_token_ids": [1, 2, 3, 4, 5]}) for _ in range(4)]
        self.assertTrue(is_eligible_for_prefill_stagger(cfg, meta_long))
        # Unknown prompt length when min_prompt_tokens > 0 is rejected unless tokenizer resolves it
        unknown = [_DummySample(prompt="one two three four five") for _ in range(4)]
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, unknown))
        fake_tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: text.split())
        self.assertTrue(is_eligible_for_prefill_stagger(cfg, unknown, tokenizer=fake_tok))
        # Unexpanded multimodal groups with short text prompts must not be dropped by text-only min_prompt_tokens
        mm_cfg = PrefillStaggerConfig(enabled=True, min_prompt_tokens=512)
        mm_group = [_DummySample(prompt="<image> describe", multimodal_inputs={"images": ["img_0"]}) for _ in range(4)]
        self.assertTrue(is_eligible_for_prefill_stagger(mm_cfg, mm_group, tokenizer=fake_tok))
        # Custom generator path (args-level or sample-level) rejected
        custom_args = SimpleNamespace(custom_generate_function_path="pkg.mod.fn")
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, group, args=custom_args))
        custom_sample = _DummySample(
            prompt="hello",
            prompt_token_ids=[1, 2, 3, 4, 5],
            generate_function_path="pkg.mod.fn",
        )
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, [group[0], custom_sample]))
        # Multi-engine / PD disaggregation checks prefill-stage manual affinity
        multi_engine_args = SimpleNamespace(rollout_num_gpus=16, rollout_num_gpus_per_engine=8)
        self.assertFalse(
            is_eligible_for_prefill_stagger(cfg, group, args=multi_engine_args, routing_policies=("cache_aware",))
        )
        self.assertTrue(
            is_eligible_for_prefill_stagger(cfg, group, args=multi_engine_args, routing_policies=("manual",))
        )
        pd_args = SimpleNamespace(prefill_num_servers=2, rollout_num_gpus=16, rollout_num_gpus_per_engine=8)
        self.assertFalse(
            is_eligible_for_prefill_stagger(cfg, group, args=pd_args, routing_policies=("round_robin", "manual"))
        )
        self.assertTrue(
            is_eligible_for_prefill_stagger(cfg, group, args=pd_args, routing_policies=("manual", "round_robin"))
        )
        ext_args = SimpleNamespace(rollout_external_engine_addrs=["127.0.0.1:8000", "127.0.0.1:8001"])
        self.assertFalse(is_eligible_for_prefill_stagger(cfg, group, args=ext_args, routing_policies=("round_robin",)))
        single_engine_args = SimpleNamespace(rollout_num_gpus=8, rollout_num_gpus_per_engine=8)
        self.assertTrue(
            is_eligible_for_prefill_stagger(cfg, group, args=single_engine_args, routing_policies=("cache_aware",))
        )

    async def test_stagger_timer_starts_at_leader_dispatch_not_creation(self) -> None:
        cfg = PrefillStaggerConfig(enabled=True, stagger_timeout_s=0.06, pre_dispatch_timeout_s=1.0)
        loop = asyncio.get_running_loop()
        coord = GroupPrefillCoordinator(cfg, clock=loop.time)
        dispatched_at_box: list[float] = []

        async def leader() -> None:
            # Leader spends 0.08s (> stagger_timeout_s) queuing before dispatch.
            await asyncio.sleep(0.08)
            dispatched_at_box.append(loop.time())
            coord.mark_leader_dispatched()
            await asyncio.sleep(0.2)
            coord.mark_leader_finished()

        lt = asyncio.create_task(leader())
        reason = await coord.wait_for_leader()
        woke_at = loop.time()
        self.assertEqual(reason, "stagger_timeout")
        # Directly verify wait AFTER leader_dispatched_at rather than total elapsed time.
        self.assertEqual(len(dispatched_at_box), 1)
        post_dispatch_wait = woke_at - dispatched_at_box[0]
        self.assertGreaterEqual(post_dispatch_wait, 0.05)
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

    async def test_production_group_dispatcher_no_deadlock_preserves_seeds_and_short_circuits_when_disabled(
        self,
    ) -> None:
        """Exercise real sglang_rollout.generate_and_rm_group and
        _dispatch_generate."""
        sglang_rollout = pytest.importorskip("relax.engine.rollout.sglang_rollout", exc_type=ModuleNotFoundError)
        from relax.utils.types import Sample

        dispatch_order: list[int] = []
        leader_in_post = asyncio.Event()
        release_leader = asyncio.Event()

        async def fake_post(args: Any, state: Any, url: str, payload: dict[str, Any], headers: Any, evaluation: bool):
            seed = payload["sampling_params"]["sampling_seed"]
            slot = seed - 1000
            dispatch_order.append(slot)
            if slot == 0:
                leader_in_post.set()
                await release_leader.wait()
            else:
                await asyncio.sleep(0.005)
            return {
                "text": f"resp-{slot}",
                "output_ids": [42],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [[-0.2, 42, None]],
                },
            }

        args = SimpleNamespace(
            use_opd=False,
            ci_test=False,
            sglang_router_ip="localhost",
            sglang_router_port=80,
            sglang_router_policy="manual",
            prefill_num_servers=None,
            rollout_num_gpus=8,
            rollout_num_gpus_per_engine=8,
            rollout_group_prefill_stagger=True,
            rollout_group_prefill_stagger_timeout=0.5,
            rollout_group_prefill_pre_dispatch_timeout=1.0,
            rollout_group_prefill_min_prompt_tokens=4,
            sglang_enable_deterministic_inference=True,
            use_rollout_routing_replay=False,
            use_rollout_indexer_replay=False,
            use_rollout_mm_embedding_replay=False,
            use_rollout_sampling_replay=False,
            lora_rank=0,
            lora_adapter_mode=False,
            sglang_speculative_algorithm=None,
            advantage_estimator="grpo",
            train_backend="megatron",
            custom_generate_function_path=None,
            partial_rollout=False,
            mask_offpolicy_in_partial_rollout=False,
            group_rm=False,
            use_dynamic_batch_size=False,
            rollout_top_logprobs_num=0,
            rm_type=None,
        )
        state = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda *_a, **_kw: [1, 2, 3, 4, 5]),
            processor=None,
            opd_manager=None,
            aborted=False,
            semaphore=asyncio.BoundedSemaphore(2),
            dp_rank_context=nullcontext,
            group_sampling_seeds=[1000 + i for i in range(4)],
            partial_genrm=None,
        )
        group = [
            Sample(index=i, group_index=7, prompt="shared prompt", prompt_token_ids=[1, 2, 3, 4, 5]) for i in range(4)
        ]

        async def passthrough_score(_args: Any, _state: Any, rows: list[Sample], *_rest: Any) -> list[Sample]:
            return rows

        async def fake_rm(_args: Any, _sample: Sample, **_kwargs: Any) -> float:
            return 1.0

        with (
            patch.object(sglang_rollout, "GenerateState", return_value=state),
            patch.object(sglang_rollout, "_post_generation", side_effect=fake_post),
            patch.object(sglang_rollout, "async_rm", side_effect=fake_rm),
            patch.object(sglang_rollout, "_score_generated_group", side_effect=passthrough_score),
        ):
            group_task = asyncio.create_task(
                sglang_rollout.generate_and_rm_group(args, group, {"max_new_tokens": 8}, evaluation=False)
            )
            await asyncio.wait_for(leader_in_post.wait(), timeout=1.0)
            # Yield so followers reach wait_for_leader() while leader is parked in fake_post.
            await asyncio.sleep(0.02)
            # Second permit must still be free because waiting followers do not hold the semaphore.
            await asyncio.wait_for(state.semaphore.acquire(), timeout=0.05)
            state.semaphore.release()
            release_leader.set()
            results = await asyncio.wait_for(group_task, timeout=3.0)

        self.assertEqual(len(results), 4)
        self.assertEqual(dispatch_order[0], 0)
        # Bind each result sample position directly to its expected deterministic seed.
        self.assertEqual([r.response for r in results], [f"resp-{i}" for i in range(4)])
        stagger_meta = results[0].metadata.get("_prefill_stagger")
        self.assertIsNotNone(stagger_meta)
        self.assertTrue(stagger_meta["leader_dispatched"])
        self.assertEqual(stagger_meta["followers_waited"], 3)

        # Disabled path must short-circuit without touching args.sglang_router_policy.
        minimal_args = SimpleNamespace(
            use_opd=False,
            sglang_enable_deterministic_inference=False,
            group_rm=False,
            use_dynamic_batch_size=False,
            custom_generate_function_path=None,
            partial_rollout=False,
            mask_offpolicy_in_partial_rollout=False,
        )
        minimal_state = SimpleNamespace(opd_manager=None, aborted=False, partial_genrm=None)
        minimal_group = [Sample(index=i, group_index=1, prompt="p") for i in range(2)]
        mock_gen = AsyncMock(side_effect=lambda _a, sample, _p, evaluation=False: sample)
        with (
            patch.object(sglang_rollout, "GenerateState", return_value=minimal_state),
            patch.object(sglang_rollout, "generate_and_rm", side_effect=mock_gen),
            patch.object(sglang_rollout, "_score_generated_group", side_effect=passthrough_score),
        ):
            out = await sglang_rollout.generate_and_rm_group(minimal_args, minimal_group, {}, evaluation=False)
        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
