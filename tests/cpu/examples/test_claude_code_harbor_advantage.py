# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""SC recipe filtering through the real resident pipeline, without Ray or
GPUs."""

from __future__ import annotations

import asyncio
import pickle
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from examples.claude_code_harbor.advantage import advantage_func, score_centering_advantage
from relax.agentic.pipeline import GroupExport, SampleExport, SessionExport
from relax.agentic.pipeline.reward import RewardDomain
from relax.agentic.pipeline.runtime import RuntimeDomain, _SessionShardBinding
from relax.agentic.profile import TRACE_KEY
from relax.utils.types import Sample
from tests.cpu.components.test_agentic_streaming_handoff import _args as _conversion_args
from tests.cpu.components.test_agentic_streaming_handoff import _samples
from tests.cpu.test_agentic_rollout import _runtime_args


def _metadata(rewards):
    return [
        {f"context-{export}": {"outcome_reward": reward} for export in range(2 if member == 0 else 1)}
        for member, reward in enumerate(rewards)
    ]


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_sc_returns_zero_advantages_for_uniform_reward_groups(reward):
    metadata = _metadata([reward] * 8)
    assert score_centering_advantage(metadata) == [
        {"context-0": 0.0, "context-1": 0.0},
        *[{"context-0": 0.0} for _ in range(7)],
    ]
    assert advantage_func(metadata) is None


def test_sc_centers_logical_sessions_without_std_normalization():
    result = score_centering_advantage(_metadata([1.0] + [0.0] * 7))
    assert result == [
        {"context-0": 0.875, "context-1": 0.875},
        *[{"context-0": -0.125} for _ in range(7)],
    ]
    # Retain the existing GRPO interface and its distinct normalization.
    grpo = advantage_func(_metadata([1.0] + [0.0] * 7))
    assert grpo[0]["context-0"] > 2.6


@pytest.mark.asyncio
async def test_dynamic_filter_group_metrics_reset_between_reports():
    args = _runtime_args(agentic_custom_advantage_path="examples.claude_code_harbor.advantage.advantage_func")
    reward = RewardDomain(args, "train", group_filter=lambda samples: samples[0].metadata["keep"])

    def group(group_id: str, rewards: list[float], *, keep: bool) -> GroupExport:
        return GroupExport(
            group_id=group_id,
            sessions=tuple(
                SessionExport(
                    exports=tuple(
                        SampleExport(
                            name=name,
                            sample=Sample(
                                index=member,
                                session_id=f"{group_id}/{member}",
                                metadata={**metadata, "keep": keep},
                            ),
                        )
                        for name, metadata in exports.items()
                    )
                )
                for member, exports in enumerate(_metadata(rewards))
            ),
        )

    custom_rejected = group("custom-rejected", [0.0] * 8, keep=True)
    assert not await reward.apply_custom_advantage(custom_rejected)

    dynamic_rejected = group("dynamic-rejected", [1.0] + [0.0] * 7, keep=False)
    assert await reward.apply_custom_advantage(dynamic_rejected)
    assert reward.finalize_group(dynamic_rejected) is None

    accepted = group("accepted", [1.0] + [0.0] * 7, keep=True)
    assert await reward.apply_custom_advantage(accepted)
    assert reward.finalize_group(accepted) is accepted

    metrics = reward.collect_metrics()
    expected_counts = {
        "rollout/groups_total": 2,
        "rollout/groups_accepted": 1,
        "rollout/groups_filtered": 1,
        "rollout/groups_filtered_dynamic": 1,
    }
    assert {key: metrics[key] for key in expected_counts} == expected_counts
    assert metrics["rollout/groups_filter_ratio"] == 0.5
    # Legacy boolean filters have no reason string, but must still be counted.
    assert not any(key.startswith("rollout/dynamic_filter/drop_") for key in metrics)

    empty = reward.collect_metrics()
    assert {key: empty[key] for key in expected_counts} == dict.fromkeys(expected_counts, 0)
    assert empty["rollout/groups_filter_ratio"] == 0.0

    next_group = group("next-window", [1.0] + [0.0] * 7, keep=True)
    assert await reward.apply_custom_advantage(next_group)
    assert reward.finalize_group(next_group) is next_group
    next_metrics = reward.collect_metrics()
    assert next_metrics["rollout/groups_total"] == next_metrics["rollout/groups_accepted"] == 1
    assert next_metrics["rollout/groups_filtered"] == 0
    assert next_metrics["rollout/groups_filter_ratio"] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("filter_enabled", [False, True])
async def test_dynamic_zero_variance_filter_controls_replenishment(monkeypatch, filter_enabled):
    from relax.agentic import rollout as agentic_rollout
    from relax.utils.metrics.metric_utils import compute_rollout_reward_metrics

    values = vars(_runtime_args())
    values.update(vars(_conversion_args()))
    values.update(
        agentic_custom_advantage_path="examples.claude_code_harbor.advantage.score_centering_advantage",
        dynamic_sampling_filter_path=(
            "examples.claude_code_harbor.filters.check_outcome_reward_nonzero_std" if filter_enabled else None
        ),
        rollout_batch_size=64,
        over_sampling_batch_size=64,
        rollout_global_dataset=False,
        agentic_runtime_groups=80,
        agentic_prepare_groups=16,
        agentic_concurrency=96,
        agentic_prelaunch=False,
        use_dynamic_global_batch_size=False,
        num_rollout=1,
        max_staleness=2,
        sglang_profile=False,
        debug_rollout_only=False,
        save_debug_rollout_data=None,
        reward_key=None,
        log_passrate=False,
    )
    args = SimpleNamespace(**values)
    # Actor context and metrics I/O must not depend on other tests' import stubs.
    manager = SimpleNamespace(training_weight_updating=False)
    rollout_log = Mock()
    monkeypatch.setattr("relax.agentic.rollout.get_local_rollout_manager", lambda: manager)
    monkeypatch.setattr("relax.agentic.rollout._log_rollout_data", rollout_log)
    # The external data source contains the observed 6 all-one / 19 all-zero
    # groups, followed by 64 mixed groups. Only production Prepare pulls from it.
    pending = deque(
        [
            Sample(
                index=group * 8 + member,
                group_index=group,
                metadata={"outcome_reward": float(group < 6 or (group >= 25 and member == 0))},
            )
            for member in range(8)
        ]
        for group in range(89)
    )
    fetched = []
    fetch_sizes = []

    async def get_samples(count):
        assert pending, "pipeline requested more groups after filling the effective batch"
        result = [pending.popleft() for _ in range(min(count, len(pending)))]
        fetched.extend(group[0].group_index for group in result)
        fetch_sizes.append(len(result))
        return result

    data_source = SimpleNamespace(get_samples=SimpleNamespace(remote=get_samples))
    specs_by_group = {}
    released = []

    async def start_group(mode, group_id, specs, *, startup_metrics_scope: str):
        assert mode == "train"
        specs_by_group[group_id] = specs
        shard.group_streams[group_id].first_request_barrier.set_result(True)

    async def lease_group(group_id, rollout_id):
        assert rollout_id == 0
        specs = specs_by_group[group_id]
        rows = _samples(specs[0].group_index)
        for spec, result in zip(specs, shard.group_streams[group_id].session_results, strict=True):
            exports = []
            for row in rows:
                if row.index != spec.index:
                    continue
                row.session_id = spec.session_id
                row.metadata = {**spec.metadata, TRACE_KEY: {"turns": []}}
                row.reward = None
                row.custom_advantage = None
                exports.append(SampleExport(name=f"context-{len(exports)}", sample=row))
            # Match Harbor: only the representative export has a metric reward.
            exports[-1].sample.reward = spec.metadata["outcome_reward"]
            result.completion.set_result(SessionExport(exports=tuple(exports)))

    async def release_group(group_id):
        released.append(group_id)
        del specs_by_group[group_id]

    # Replace only the external Ray Shard boundary. Prepare/Runtime/Reward/
    # Transfer, rejection, refill scheduling, and tensor conversion stay real.
    handle = SimpleNamespace(
        start_group=SimpleNamespace(remote=start_group),
        lease_group=SimpleNamespace(remote=lease_group),
        release_group=SimpleNamespace(remote=release_group),
        drop_group=SimpleNamespace(remote=AsyncMock()),
        resume_generation=SimpleNamespace(remote=AsyncMock(return_value=0)),
        pause_generation=SimpleNamespace(remote=AsyncMock(return_value=0)),
        trim_memory=SimpleNamespace(remote=AsyncMock()),
    )
    shard = _SessionShardBinding(actor_name="cpu-test-shard", handle=handle)
    runtime = RuntimeDomain(args, "train", [shard], concurrency=96)
    monkeypatch.setattr(runtime, "_start_shard_observers", lambda: None)
    writes = []

    async def async_put(*, data, partition_id, custom_meta, is_last):
        assert partition_id == "train_0"
        # Exercise the serialized TensorDict payload, with only TQ network I/O
        # replaced. Duplicate rows remain one logical Session identity.
        payload = pickle.loads(pickle.dumps(data))
        writes.append((payload, is_last))

    monkeypatch.setattr(RuntimeDomain, "connect", AsyncMock(return_value=runtime))
    await agentic_rollout._init_agentic_resident_pipeline_async(
        args, data_source, SimpleNamespace(async_put=async_put)
    )
    pipeline = agentic_rollout._RESIDENT_PIPELINE
    transfer = pipeline.transfer_domain
    decided_groups = 89 if filter_enabled else 64
    filtered_groups = 25 if filter_enabled else 0
    try:
        output = await asyncio.wait_for(pipeline.run_step(0), timeout=20)
        assert len(output.samples) == 64
        assert output.metrics["rollout/groups_total"] == decided_groups
        assert output.metrics["rollout/groups_accepted"] == 64
        assert output.metrics["rollout/groups_filtered"] == filtered_groups
        assert output.metrics["rollout/groups_filtered_dynamic"] == filtered_groups
        assert output.metrics["rollout/groups_filter_ratio"] == pytest.approx(filtered_groups / decided_groups)
        assert output.metrics["rollout/groups_delivered"] == 64
        assert rollout_log.call_args.args[3]["rollout/groups_total"] == decided_groups
        assert rollout_log.call_args.args[3]["rollout/groups_filtered"] == filtered_groups
        # Fanout duplicates member 0, which succeeds in every mixed Group.
        # Count outcomes once per Session: 64/512 with filtering, or
        # (6*8 + 39)/512 when the first 25 uniform Groups are retained.
        expected_mean_reward = 0.125 if filter_enabled else 87 / 512
        logged_samples = rollout_log.call_args.args[2]
        assert rollout_log.call_args.args[3]["outcome_reward/mean"] == expected_mean_reward
        assert compute_rollout_reward_metrics(args, logged_samples)["raw_reward"] == expected_mean_reward
        assert sum(row.reward is not None for row in logged_samples) == 512
        assert fetched == list(range(decided_groups))
        assert len(fetch_sizes) > 1
        assert len(pending) == 89 - decided_groups
        # Concurrent ready groups may be coalesced in one TQ write.
        assert 1 < len(writes) <= 64
        assert [is_last for _, is_last in writes] == [False] * (len(writes) - 1) + [True]
        assert len(set(writes[0][0]["sample_indices"].tolist())) < 512
        indices = [index for data, _ in writes for index in data["sample_indices"].tolist()]
        assert len(indices) == 576
        assert set(indices) == set(range(filtered_groups * 8, decided_groups * 8))
        # Verify the real serialized training rewards, not just metric values.
        for data, _ in writes:
            for index, reward_value in zip(data["sample_indices"].tolist(), data["rewards"].tolist(), strict=True):
                expected = 0.0 if index < 200 else (0.875 if index % 8 == 0 else -0.125)
                assert reward_value == expected
        for group in output.samples:
            assert len(group) == 9
            assert len({row.index for row in group}) == 8
            for row in group:
                expected = 0.0 if row.index < 200 else (0.875 if row.index % 8 == 0 else -0.125)
                assert row.custom_advantage == expected
        assert transfer.total_debt == 0
    finally:
        await asyncio.wait_for(agentic_rollout._shutdown_agentic_resident_pipeline_async(), timeout=20)
    assert runtime.resident_group_count == 0
    assert len(set(released)) == decided_groups
    assert not specs_by_group
