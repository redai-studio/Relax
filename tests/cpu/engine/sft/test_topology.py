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


def test_weight_cache_key_tracks_source_revision_and_parallel_layout(tmp_path: Path) -> None:
    from relax.hot_tune.megatron.parallel.weight_cache import _layout_key

    tensor_file = tmp_path / "model.safetensors"
    tensor_file.write_bytes(b"first immutable checkpoint version")
    args = Namespace(
        params_dtype="bf16",
        tensor_model_parallel_size=2,
        data_parallel_size=4,
        use_tp_pp_dp_mapping=False,
    )
    original = _layout_key(args, str(tmp_path))
    assert _layout_key(args, str(tmp_path)) == original

    args.context_parallel_size, args.data_parallel_size = 2, 2
    assert _layout_key(args, str(tmp_path)) == original
    args.num_experts, args.expert_model_parallel_size = 256, 4
    expert_layout = _layout_key(args, str(tmp_path))
    args.context_parallel_size, args.data_parallel_size = 1, 4
    assert _layout_key(args, str(tmp_path)) == expert_layout
    args.expert_model_parallel_size = 8
    assert _layout_key(args, str(tmp_path)) != expert_layout
    args.expert_model_parallel_size, args.num_experts = 1, None

    args.tensor_model_parallel_size, args.data_parallel_size = 4, 2
    assert _layout_key(args, str(tmp_path)) != original

    args.tensor_model_parallel_size, args.data_parallel_size = 2, 4
    tensor_file.write_bytes(b"second immutable checkpoint version")
    assert _layout_key(args, str(tmp_path)) != original


def test_topology_resolves_dense_and_expert_axes_independently() -> None:
    from relax.hot_tune.megatron.parallel.topology import resolve_sft_topology, sft_topology_layout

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

    config.num_experts = 256
    config.moe_ffn_hidden_size = 512
    target = resolve_sft_topology(config, {"tp": 1, "cp": 2, "ep": 8, "etp": 1}, 8)
    assert sft_topology_layout(target) == {"tp": 1, "cp": 2, "dp": 4, "pp": 1, "ep": 8, "etp": 1}
    assert sft_topology_layout(resolve_sft_topology(target, {"ep": 4}, 8)) == (sft_topology_layout(target) | {"ep": 4})
    with pytest.raises(ValueError, match="Pipeline parallel size is fixed"):
        resolve_sft_topology(config, {"tp": 2, "cp": 2, "pp": 2}, 8)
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
