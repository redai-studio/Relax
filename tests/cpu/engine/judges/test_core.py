"""Contracts and cancellation behavior independent of vendors, Ray and GPU."""

from __future__ import annotations

import asyncio
import dataclasses
import unittest

from relax.engine.judges import (
    BridgeRuntime,
    EvaluationContext,
    GroupOutcome,
    GroupRequest,
    JudgeContractError,
    JudgeOutcome,
    JudgeProviderTimeoutError,
    JudgeRequest,
    ProviderRegistry,
    canonical_json,
)


def request(candidate_id="a", **kwargs):
    return JudgeRequest("run", "group", candidate_id, "business-route", "third-agent", "{}", **kwargs)


def group(size=2):
    return GroupRequest("run", "group", tuple(request(str(index)) for index in range(size)), size)


class EchoProvider:
    def __init__(self):
        self.closed = 0

    async def evaluate(self, value, context):
        return JudgeOutcome(value.fingerprint, "completed", canonical_json({"answer": value.candidate_id}))

    async def close(self):
        self.closed += 1


def provider_factory(config):
    config["changed"] = True
    return EchoProvider()


class ReversePolicy:
    def __init__(self):
        self.calls = 0
        self.seen = None

    async def aggregate(self, value, outcomes, context):
        self.calls += 1
        self.seen = [item.report["answer"] for item in outcomes]
        return GroupOutcome(
            "accepted",
            tuple({"candidate_id": item.candidate_id, "payload": {"score": 0.5}} for item in reversed(value.requests)),
        )


class ContractTests(unittest.TestCase):
    def test_request_identity_includes_provider_revision_and_payload(self):
        base = request()
        for field, value in (
            ("provider_revision", "v2"),
            ("provider_id", "replacement"),
            ("route", "other"),
            ("payload_json", '{"query":"different"}'),
            ("candidate_id", "other"),
        ):
            self.assertNotEqual(base.fingerprint, dataclasses.replace(base, **{field: value}).fingerprint)
        payload = request().payload
        payload["new"] = 1
        self.assertEqual(request().payload, {})

    def test_noncanonical_or_nonfinite_json_rejected(self):
        for value in ('{"x": NaN}', '{"x":1,"x":2}', "[1]", '{ "x": 1 }'):
            with self.assertRaises(JudgeContractError):
                dataclasses.replace(request(), payload_json=value)
        with self.assertRaises(JudgeContractError):
            GroupOutcome("accepted", ({"candidate_id": "a", "payload": {"score": float("nan")}},))

    def test_group_cardinality_identity_and_duplicates(self):
        for requests, expected in (
            ((request(),), 2),
            ((request(), request()), 2),
            ((dataclasses.replace(request(), group_id="other"),), 1),
        ):
            with self.assertRaises(JudgeContractError):
                GroupRequest("run", "group", requests, expected)

    def test_incomplete_has_reason_and_rejected_has_no_results(self):
        with self.assertRaises(JudgeContractError):
            JudgeOutcome(request().fingerprint, "incomplete")
        with self.assertRaises(JudgeContractError):
            GroupOutcome("rejected", ({"candidate_id": "a", "payload": {}},), "timeout")

    def test_registry_accepts_new_trusted_factory_without_core_change(self):
        registry = ProviderRegistry()
        registry.register_path("new-provider", __name__ + ".provider_factory")
        config = {"version": 2}
        self.assertIsInstance(registry.create("new-provider", config), EchoProvider)
        self.assertEqual(config, {"version": 2})
        with self.assertRaises(ValueError):
            registry.register("new-provider", provider_factory)
        with self.assertRaises(ValueError):
            registry.create("unregistered")
        with self.assertRaises(ValueError):
            registry.register_path("unsafe", "os.system('anything')")


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_results_match_request_order(self):
        provider, policy = EchoProvider(), ReversePolicy()
        runtime = BridgeRuntime({"third-agent": provider}, policy, 2)
        result = await runtime.evaluate(group(3), EvaluationContext({"business": "opaque"}))
        self.assertEqual([item["candidate_id"] for item in result.results], ["0", "1", "2"])
        self.assertEqual(policy.seen, ["0", "1", "2"])
        await runtime.close()
        await runtime.close()
        self.assertEqual(provider.closed, 1)
        with self.assertRaises(RuntimeError):
            await runtime.evaluate(group())

    async def test_provider_outcome_wrong_fingerprint_is_fatal(self):
        class Wrong(EchoProvider):
            async def evaluate(self, value, context):
                return JudgeOutcome("wrong-request", "completed")

        runtime = BridgeRuntime({"third-agent": Wrong()}, ReversePolicy(), 2)
        with self.assertRaises(JudgeContractError):
            await runtime.evaluate(group())
        await runtime.close()

    async def test_incomplete_rejects_whole_group_after_sibling_drain_without_policy(self):
        started, drained = asyncio.Event(), asyncio.Event()
        calls = []

        class Incomplete:
            async def evaluate(self, value, context):
                calls.append(value.candidate_id)
                if value.candidate_id == "0":
                    await started.wait()
                    return JudgeOutcome(value.fingerprint, "incomplete", reason="known_timeout")
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    drained.set()

        policy = ReversePolicy()
        runtime = BridgeRuntime({"third-agent": Incomplete()}, policy, 2)
        result = await runtime.evaluate(group())
        self.assertEqual(result, GroupOutcome("rejected", reason="known_timeout"))
        self.assertTrue(drained.is_set())
        self.assertEqual(policy.calls, 0)
        self.assertEqual(len(calls), 2)
        await runtime.close()

    async def test_cleanup_fatal_wins_over_incomplete(self):
        started = asyncio.Event()

        class Mixed:
            async def evaluate(self, value, context):
                if value.candidate_id == "0":
                    await started.wait()
                    return JudgeOutcome(value.fingerprint, "incomplete", reason="known_failure")
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    raise RuntimeError("cleanup_failed")

        runtime = BridgeRuntime({"third-agent": Mixed()}, ReversePolicy(), 2)
        with self.assertRaisesRegex(RuntimeError, "cleanup_failed"):
            await runtime.evaluate(group())
        await runtime.close()

    async def test_provider_timeout_drains_call_without_scoring(self):
        drained = asyncio.Event()

        class Slow(EchoProvider):
            async def evaluate(self, value, context):
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    drained.set()

        policy = ReversePolicy()
        runtime = BridgeRuntime({"third-agent": Slow()}, policy, 1, provider_timeout_seconds=0.05)
        with self.assertRaises(JudgeProviderTimeoutError):
            await asyncio.wait_for(runtime.evaluate(group(1)), timeout=2)
        self.assertTrue(drained.is_set())
        self.assertEqual(policy.calls, 0)
        await runtime.close()

    async def test_preserves_initial_fatal_error_when_other_candidate_cleanup_fails(self):
        sibling_started = asyncio.Event()

        class Broken(EchoProvider):
            async def evaluate(self, value, context):
                if value.candidate_id == "1":
                    await sibling_started.wait()
                    raise ValueError("first_provider_error")
                sibling_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    raise RuntimeError("second_cleanup_error")

        runtime = BridgeRuntime({"third-agent": Broken()}, ReversePolicy(), 2)
        with self.assertRaisesRegex(ValueError, "first_provider_error"):
            await asyncio.wait_for(runtime.evaluate(group()), timeout=2)
        await runtime.close()

    async def test_provider_self_cancellation_fails_fast_and_drains_siblings(self):
        started, drained = asyncio.Event(), asyncio.Event()

        class SelfCancelled:
            async def evaluate(self, value, context):
                if value.candidate_id == "0":
                    await started.wait()
                    raise asyncio.CancelledError
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    drained.set()

        runtime = BridgeRuntime({"third-agent": SelfCancelled()}, ReversePolicy(), 2)
        with self.assertRaisesRegex(JudgeContractError, "provider cancelled"):
            await asyncio.wait_for(runtime.evaluate(group()), timeout=1)
        self.assertTrue(drained.is_set())
        await runtime.close()

    async def test_unknown_exception_not_converted_to_rejection(self):
        class Broken:
            async def evaluate(self, value, context):
                raise LookupError("unexpected_vendor_problem")

        runtime = BridgeRuntime({"third-agent": Broken()}, ReversePolicy(), 2)
        with self.assertRaises(LookupError):
            await runtime.evaluate(group())
        await runtime.close()

    async def test_repeated_caller_cancellation_waits_for_cleanup(self):
        started, cleaning, release, drained = (asyncio.Event() for _ in range(4))

        class Slow:
            async def evaluate(self, value, context):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaning.set()
                    await release.wait()
                    drained.set()

        runtime = BridgeRuntime({"third-agent": Slow()}, ReversePolicy(), 1)
        task = asyncio.create_task(runtime.evaluate(group(1)))
        await started.wait()
        task.cancel()
        await cleaning.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(drained.is_set())
        await runtime.close()

    async def test_repeated_cancellation_drains_group_policy(self):
        started, cleaning, release, drained = (asyncio.Event() for _ in range(4))

        class SlowPolicy:
            async def aggregate(self, value, outcomes, context):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaning.set()
                    await release.wait()
                    drained.set()

        runtime = BridgeRuntime({"third-agent": EchoProvider()}, SlowPolicy(), 1)
        task = asyncio.create_task(runtime.evaluate(group(1)))
        await started.wait()
        task.cancel()
        await cleaning.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(drained.is_set())
        await runtime.close()

    async def test_close_cancels_active_work_and_closes_provider_once(self):
        started, drained = asyncio.Event(), asyncio.Event()

        class Slow(EchoProvider):
            async def evaluate(self, value, context):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    drained.set()

        provider = Slow()
        runtime = BridgeRuntime({"third-agent": provider}, ReversePolicy(), 1)
        task = asyncio.create_task(runtime.evaluate(group(2)))
        await started.wait()
        await runtime.close()
        self.assertTrue(drained.is_set())
        with self.assertRaises(asyncio.CancelledError):
            await task
        await runtime.close()
        self.assertEqual(provider.closed, 1)

    async def test_policy_missing_duplicate_or_unknown_candidates_is_fatal(self):
        for ids in (("0",), ("0", "0"), ("0", "unknown")):

            class InvalidPolicy:
                async def aggregate(self, value, outcomes, context):
                    return GroupOutcome("accepted", tuple({"candidate_id": item, "payload": {}} for item in ids))

            runtime = BridgeRuntime({"third-agent": EchoProvider()}, InvalidPolicy(), 2)
            with self.assertRaises(JudgeContractError):
                await runtime.evaluate(group())
            await runtime.close()

    async def test_global_candidate_concurrency_applies_across_groups(self):
        active, peak = 0, 0

        class Count(EchoProvider):
            async def evaluate(self, value, context):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    await asyncio.sleep(0.005)
                    return await super().evaluate(value, context)
                finally:
                    active -= 1

        runtime = BridgeRuntime({"third-agent": Count()}, ReversePolicy(), 2, group_concurrency=3)
        await asyncio.gather(*(runtime.evaluate(group(3)) for _ in range(3)))
        self.assertEqual(peak, 2)
        await runtime.close()


if __name__ == "__main__":
    unittest.main()
