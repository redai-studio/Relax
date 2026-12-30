# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from pathlib import Path

import pytest

from relax.hot_tune.megatron.state import TOPOLOGY_TARGET
from relax.hot_tune.sft.service import SFTControl
from relax.hot_tune.sft.topology_sampler import SFTTopologySampler
from relax.hot_tune.sft.topology_switch import SFTTopologySwitch
from relax.hot_tune.state import publish_json, read_json


def test_sampler_partitions_the_same_global_batch_after_dp_switch() -> None:
    class Partition:
        def get_custom_meta(self, indices):
            return {index: {"total_lengths": index + 1} for index in indices}

    sampler = SFTTopologySampler(1, dp_size=4)
    examples = list(range(32))
    partition = Partition()
    for dp in (4, 2, 4):
        task = f"sft_train:executor{dp}:dp{dp}"
        remaining = examples.copy()
        for rank in range(dp):
            local, consumed = sampler.sample(
                remaining, 32 // dp, task_name=task, partition_id="sft_0", partition=partition, dp_rank=rank
            )
            assert len(local) == 32 // dp
            remaining = [index for index in remaining if index not in consumed]
        assert not remaining
        assert sampler.has_cached_result("sft_0", task, {"dp_rank": dp - 1, "batch_index": 0})
        sampler.clear_cache("sft_0")
        assert not sampler.has_cached_result("sft_0", task, {"dp_rank": dp - 1, "batch_index": 0})


@pytest.mark.parametrize("candidate_fails", [False, True])
def test_topology_update_commits_revision_only_after_start_or_recovery(tmp_path: Path, candidate_fails: bool) -> None:
    state_path = tmp_path / "state.json"
    publish_json(state_path, {"active_revision": 0, "closed": False})
    control = SFTControl(tmp_path, mode="benchmark")
    switch = SFTTopologySwitch(tmp_path, world_size=8, timeout=3)
    args = Namespace(tensor_model_parallel_size=2, data_parallel_size=4, global_batch_size=32, micro_batch_size=1)
    events = []
    expected_revision = 0

    def start(config, _timings):
        assert read_json(state_path)["active_revision"] == expected_revision
        assert read_json(state_path)["switching"]
        events.append(config.tensor_model_parallel_size)
        assert config.finetune and config.no_load_optim and config.no_load_rng
        if candidate_fails and config.tensor_model_parallel_size == 4:
            raise RuntimeError("one rank failed initialization")
        return [{"rank": 0}]

    def boundary(config):
        return switch.before_step(config, 2, lambda: events.append("drain"), lambda: events.append("stop"), start)

    plan = control.plan({"target": TOPOLOGY_TARGET, "candidate": {"tp": 4, "dp": 2}, "expected_revision": 0}, None)
    assert boundary(args) is args
    assert control.status(plan["id"])["phase"] == "planned"
    applied = control.apply({"plan_id": plan["id"], "expected_revision": 0}, None)
    resolved = boundary(args)

    assert read_json(state_path)["active_revision"] == 1
    receipt = control.status(applied["id"])
    assert "cutover" in receipt["seconds"]
    if candidate_fails:
        assert events == ["drain", "stop", 4, 2]
        assert receipt["phase"] == "awaiting_execution"
        assert resolved.tensor_model_parallel_size == 2
        switch.after_step(2, {"train/loss": 0.25, "train/grad_norm": 1.0, "optimizer_updated": True})
        assert control.status(applied["id"])["phase"] == "recovered"
    else:
        assert events == ["drain", "stop", 4]
        assert receipt["phase"] == "awaiting_execution"
        assert resolved.tensor_model_parallel_size == 4
        switch.after_step(2, {"train/loss": 0.25, "train/grad_norm": 1.0, "optimizer_updated": True})
        assert control.status(applied["id"])["phase"] == "verified"

        import torch.distributed as dist

        from relax.hot_tune.megatron.session import SFTUpdateSession
        from relax.hot_tune.megatron.targets import PackingTarget

        packing = PackingTarget(
            Namespace(
                use_dynamic_batch_size=True,
                max_tokens_per_gpu=4096,
                sft_packing_strategy="balanced",
                sft_wholepack=False,
            ),
            [],
        )
        dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
        try:
            session = SFTUpdateSession(
                tmp_path, dist.group.WORLD, {"sft.packing": packing}, 1, join_revision=1, topology_enabled=True
            )
            plan = control.plan(
                {"target": "sft.packing", "candidate": {"max_tokens_per_gpu": 1024}, "expected_revision": 1}, None
            )
            session.before_step(3)
            pack_update = control.apply({"plan_id": plan["id"], "expected_revision": 1}, None)
            session.before_step(4)
            assert packing.iterator_options()["max_tokens_per_gpu"] == 1024
            session.after_step(step=4)
            control.rollback(pack_update["id"], {"expected_revision": 2}, None)
            session.before_step(5)
            assert packing.iterator_options()["max_tokens_per_gpu"] == 4096
            assert read_json(state_path)["active_update"] == applied["id"]
        finally:
            dist.destroy_process_group()

        expected_revision = 3
        rollback = control.rollback(applied["id"], {"expected_revision": expected_revision}, None)
        restored = boundary(resolved)
        assert restored.tensor_model_parallel_size == 2
        assert read_json(state_path)["active_update"] is None
        switch.after_step(2, {"train/loss": 0.25, "train/grad_norm": 1.0, "optimizer_updated": True})
        assert control.status(rollback["id"])["phase"] == "rolled_back"


@pytest.mark.parametrize("failure", ["drain", "stop", "cleanup", "recovery"])
def test_topology_failure_before_commit_closes_switch(tmp_path, failure):
    from relax.distributed.ray.actor_group import TrainGroupCleanupError

    control = SFTControl(tmp_path, mode="benchmark")
    switch = SFTTopologySwitch(tmp_path, world_size=8, timeout=3)
    switch.job_state.initialize()
    args = Namespace(tensor_model_parallel_size=2, data_parallel_size=4, global_batch_size=32, micro_batch_size=1)
    plan = control.plan(dict(target=TOPOLOGY_TARGET, candidate={"tp": 4}, expected_revision=0), None)
    switch.plan(args, 1, plan["id"])
    update = control.apply(dict(plan_id=plan["id"], expected_revision=0), None)

    def fail_at(stage):
        if stage == failure:
            raise RuntimeError(stage)

    def start(config, _timings):
        if config.tensor_model_parallel_size == 4:
            if failure == "cleanup":
                raise TrainGroupCleanupError("cleanup")
            raise RuntimeError("candidate startup")
        fail_at("recovery")

    with pytest.raises(RuntimeError, match=failure):
        switch.before_step(args, 2, lambda: fail_at("drain"), lambda: fail_at("stop"), start)
    receipt = control.status(update["id"])
    assert receipt["phase"] == "failed" and receipt["error"] == failure
    state = switch.job_state.read()
    assert state["closed"] and not state["switching"]
    assert state["active_revision"] == receipt["active_revision"] == 0
    assert state["active_update"] is None


@pytest.mark.parametrize("operation", ["rebuild", "awaiting_execution", "ready", "verified", "recovered"])
def test_training_abort_after_interrupted_receipt_publication(tmp_path, monkeypatch, operation):
    import torch.distributed as dist

    from relax.hot_tune.megatron.session import SFTUpdateSession
    from relax.hot_tune.state import JobUpdateState

    state = JobUpdateState(tmp_path)
    state.initialize()
    control = SFTControl(tmp_path, mode="benchmark")
    switch = SFTTopologySwitch(tmp_path, world_size=8, timeout=3)
    args = Namespace(tensor_model_parallel_size=2, data_parallel_size=4, global_batch_size=32, micro_batch_size=1)
    plan = control.plan(dict(target=TOPOLOGY_TARGET, candidate={"tp": 4}, expected_revision=0), None)
    switch.plan(args, 1, plan["id"])
    update = control.apply(dict(plan_id=plan["id"], expected_revision=0), None)
    replace = Path.replace

    def interrupt(path, destination):
        if path == state.staged_receipt:
            monkeypatch.setattr(Path, "replace", replace)
            raise OSError("publication interrupted")
        return replace(path, destination)

    if operation in ("verified", "recovered"):

        def start(config, _):
            if operation == "recovered" and config.tensor_model_parallel_size == 4:
                raise RuntimeError("candidate startup")
            return []

        switch.before_step(args, 2, lambda: None, lambda: None, start)
        # The last training step closes worker admission before the service records its verdict.
        state.close(1)

        def fail_final(path, receipt):
            assert receipt["phase"] == operation
            raise OSError("publication interrupted")

        monkeypatch.setattr("relax.hot_tune.sft.topology_switch.publish_json", fail_final)
        with pytest.raises(OSError, match="publication interrupted") as exc:
            switch.after_step(2, {"train/loss": 1.0, "train/grad_norm": 0.5, "optimizer_updated": True})
        switch.abort_step(exc.value)
        state.close(1, failure=dict(update, phase="in_doubt", error="late timeout"))
    elif operation == "rebuild":
        monkeypatch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="publication interrupted") as exc:
            switch.before_step(args, 2, lambda: None, lambda: None, lambda *_: [])
        switch.abort_step(exc.value)
    else:
        monkeypatch.setattr(Path, "replace", interrupt)
        dist.init_process_group("gloo", init_method=(tmp_path / "meet").as_uri(), rank=0, world_size=1)
        try:
            session = SFTUpdateSession(tmp_path, dist.group.WORLD, {}, 1, join_revision=0)
            with pytest.raises(RuntimeError, match="publication interrupted"):
                session.commit_revision(dict(update), operation)
            session.close()
        finally:
            dist.destroy_process_group()
    receipt = control.status(update["id"])
    assert receipt["phase"] == "failed" and receipt["active_revision"] == 1
    assert state.read()["closed"]


@pytest.mark.asyncio
async def test_sft_role_reconfigure_restores_settings_with_and_without_a_layout_change(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from ray import serve

    from relax.hot_tune.api import HotTuneControl
    from relax.hot_tune.control import load_or_create_token
    from relax.hot_tune.mode import configure_hot_tune
    from relax.hot_tune.state import JobUpdateState

    handle = AsyncMock()
    monkeypatch.setattr(serve, "get_app_handle", lambda name: handle)
    args = Namespace(
        hot_tune={"mode": "benchmark"},
        sft_updates={"directory": str(tmp_path), "parallel_topology": {"timeout": 60}},
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        data_parallel_size=2,
        global_batch_size=4,
        micro_batch_size=1,
        optimizer="adam",
        use_precision_aware_optimizer=True,
        use_distributed_optimizer=True,
        optimizer_cpu_offload=False,
        bf16=True,
        store_param_remainders=True,
        fp8_param_gather=False,
    )
    configure_hot_tune(args)
    JobUpdateState(tmp_path).initialize()
    api = HotTuneControl.func_or_class.__mro__[1](args._hot_tune, [], None)
    auth = f"Bearer {load_or_create_token(tmp_path, 'benchmark')}"
    switch = SFTTopologySwitch(tmp_path, world_size=2, timeout=3)
    starts = []

    def start(config, timings):
        starts.append((config.pipeline_model_parallel_size, config.optimizer_cpu_offload))
        if config.pipeline_model_parallel_size == 2:
            raise RuntimeError("rank failed")
        return []

    def boundary(config):
        return switch.before_step(config, 1, lambda: None, lambda: None, start)

    async def plan(candidate, revision):
        body = dict(target="role.reconfigure", candidate=candidate, expected_revision=revision)
        response = await api.plan("actor", body, auth, None)
        assert boundary(args) is args
        return await api.status("actor", response["id"], auth)

    assert (await plan({"optimizer_cpu_offload": 1}, 0))["phase"] == "refused"
    assert (await plan({"lr": 0.01}, 0))["phase"] == "refused"
    proposal = await plan({"optimizer_cpu_offload": True}, 0)
    assert not proposal["plan"]["preserves_optimizer"]
    update = await api.apply("actor", dict(plan_id=proposal["id"], expected_revision=0), auth, None)
    args = boundary(args)
    metrics = {"train/loss": 0.5, "train/grad_norm": 1.0, "optimizer_updated": True}
    switch.after_step(1, metrics)
    assert (await api.status("actor", update["id"], auth))["phase"] == "verified"
    proposal = await plan({"pipeline_model_parallel_size": 2, "optimizer_cpu_offload": False}, 1)
    failed = await api.apply("actor", dict(plan_id=proposal["id"], expected_revision=1), auth, None)
    args = boundary(args)
    switch.after_step(2, metrics)
    assert (await api.status("actor", failed["id"], auth))["phase"] == "recovered"
    rollback = await api.rollback("actor", update["id"], {"expected_revision": 2}, auth, None)
    restored = boundary(args)
    switch.after_step(3, metrics)
    assert (await api.status("actor", rollback["id"], auth))["phase"] == "rolled_back"
    assert not restored.optimizer_cpu_offload
    assert starts == [(1, True), (2, False), (1, True), (1, False)]


def test_topology_resolves_dense_and_expert_axes_independently() -> None:
    from relax.hot_tune.megatron.parallel.topology import parallel_layout, resolve_sft_topology

    config = Namespace(
        tensor_model_parallel_size=2,
        data_parallel_size=4,
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        calculate_per_token_loss=True,
        seq_length=32768,
        global_batch_size=32,
        micro_batch_size=1,
        hidden_size=4096,
        num_attention_heads=16,
        num_query_groups=4,
    )
    for tp, cp, dp in [(1, 1, 8), (2, 1, 4), (1, 2, 4), (2, 2, 2)]:
        config = resolve_sft_topology(config, {"tp": tp, "cp": cp}, 8)
        assert config.data_parallel_size == dp
        assert config.sequence_parallel == (tp == 2)

    dense_config = Namespace(**(vars(config) | {"expert_tensor_parallel_size": None}))
    dense = resolve_sft_topology(dense_config, {"tp": 1, "cp": 1, "pp": 8}, 8)
    assert dense.expert_tensor_parallel_size == 1

    config.num_experts = 256
    config.moe_ffn_hidden_size = 512
    target = resolve_sft_topology(config, {"tp": 1, "cp": 2, "ep": 8, "etp": 1}, 8)
    assert parallel_layout(target) == {"tp": 1, "cp": 2, "dp": 4, "pp": 1, "ep": 8, "etp": 1}
    assert parallel_layout(resolve_sft_topology(target, {"ep": 4}, 8)) == (parallel_layout(target) | {"ep": 4})
    config.num_layers = 12
    pp = resolve_sft_topology(config, {"tp": 2, "cp": 2, "pp": 2}, 8)
    assert pp.pipeline_model_parallel_size == pp.transformer_pipeline_model_parallel_size == 2
    assert pp.data_parallel_size == 1 and config.pipeline_model_parallel_size == 1
    assert resolve_sft_topology(pp, {"pp": 1}, 8).data_parallel_size == 2
    config.num_layers = 13
    with pytest.raises(ValueError, match="13 layers"):
        resolve_sft_topology(config, {"pp": 2}, 8)
    with pytest.raises(ValueError, match="ETP × EP × PP"):
        resolve_sft_topology(config, {"tp": 2, "ep": 8, "etp": 2}, 8)


def test_rollback_restores_previous_packing_even_if_its_undo_was_evicted(tmp_path):
    import torch.distributed as dist
    from fastapi import HTTPException

    from relax.hot_tune.megatron.session import SFTUpdateSession
    from relax.hot_tune.megatron.targets import PackingTarget

    args = Namespace(
        use_dynamic_batch_size=True, max_tokens_per_gpu=4096, sft_packing_strategy="balanced", sft_wholepack=False
    )
    target = PackingTarget(args, [])
    control = SFTControl(tmp_path, mode="benchmark")
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        session = SFTUpdateSession(tmp_path, dist.group.WORLD, {"sft.packing": target}, 1, rollback_depth=1)
        updates = []
        for revision, limit in enumerate((1024, 2048)):
            plan = control.plan(
                {"target": "sft.packing", "candidate": {"max_tokens_per_gpu": limit}, "expected_revision": revision},
                None,
            )
            session.before_step(2 * revision)
            updates.append(control.apply({"plan_id": plan["id"], "expected_revision": revision}, None)["id"])
            session.before_step(2 * revision + 1)
            assert target.iterator_options()["max_tokens_per_gpu"] == limit
            session.after_step(step=2 * revision + 1)
        control.rollback(updates[1], {"expected_revision": 2}, None)
        session.before_step(4)
        assert target.iterator_options()["max_tokens_per_gpu"] == 1024
        state = read_json(tmp_path / "state.json")
        assert state["active_update"] == updates[0] and state["active_revision"] == 3
        with pytest.raises(HTTPException) as exc:
            control.rollback(updates[0], {"expected_revision": 3}, None)
        assert exc.value.status_code == 409
    finally:
        dist.destroy_process_group()
