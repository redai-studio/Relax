# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch


def test_replay_requires_real_updates_on_every_minibatch() -> None:
    from relax.hot_tune.megatron.parallel.state import ParallelTrial

    trial = ParallelTrial()
    trial.begin_step()
    assert not trial.optimizer_ok
    trial.record_update(False)
    trial.record_update(True)
    assert not trial.optimizer_ok
    trial.begin_step()
    trial.record_update(True)
    assert trial.optimizer_ok


def test_snapshot_restores_new_partitions_from_one_copy(tmp_path) -> None:
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    from relax.hot_tune.megatron.parallel.snapshot import _transfer

    # Write two column shards. Read the same global weights split by rows.
    matrix = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    (tmp_path / "weights").write_bytes(bytes(2 * matrix.nbytes))
    (tmp_path / "index.json").write_text('{"w":[0,[2,4,6],"torch.float32"]}')
    for axis, save in ((1, True), (0, False)):
        for rank, expected in enumerate(matrix.chunk(2, dim=axis)):
            m = torch.nn.Linear(expected.shape[1], expected.shape[0], bias=False)
            if save:
                m.weight.data.copy_(expected)
            shard = ShardedTensor.from_rank_offsets("w", m.weight, (0, 1, 2), (axis + 1, rank, 2), prepend_axis_num=1)
            _transfer(tmp_path, [(m, {"weight": shard})], save=save)
            if not save:
                torch.testing.assert_close(m.weight, expected, rtol=0, atol=0)
    assert (tmp_path / "weights").read_bytes() == bytes(matrix.nbytes) + matrix.numpy().tobytes()


def test_snapshot_non_main_replicas_restore_local_tensor(tmp_path) -> None:
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    from relax.hot_tune.megatron.parallel.snapshot import _allocate, _storage_plans, _transfer

    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    ranks = []
    for replica in range(3):
        for column, part in enumerate(matrix.chunk(2, dim=1)):
            model = torch.nn.Linear(2, 3, bias=False)
            model.weight.data.copy_(part)
            shard = ShardedTensor.from_rank_offsets("w", model.weight, (1, column, 2), replica_id=replica)
            ranks.append((model, shard))

    # Both non-main replicas share a second disk. Each column must be written exactly once there.
    metadata = [(0 if i < 2 else 2, [shard.without_data()]) for i, (_, shard) in enumerate(ranks)]
    with pytest.raises(ValueError, match="shared mount"):
        _storage_plans(metadata[:3])
    plans = _storage_plans(metadata)
    _allocate(tmp_path, *plans[2][0])
    assert sum(len(writes) for _, writes in plans[2:]) == 2
    for (model, shard), (_, writes) in zip(ranks[2:], plans[2:], strict=True):
        _transfer(tmp_path, [(model, {"weight": shard})], save=True, writes=writes)
    target = torch.nn.Linear(4, 3, bias=False)
    _transfer(tmp_path, [(target, {"weight": ShardedTensor.from_rank_offsets("w", target.weight)})], save=False)
    torch.testing.assert_close(target.weight, matrix, rtol=0, atol=0)


def test_snapshot_cleanup_preserves_other_jobs(tmp_path) -> None:
    from relax.hot_tune.megatron.parallel.snapshot import InitialWeights, _allocate
    from relax.hot_tune.megatron.parallel.state import configure_snapshot

    def create() -> InitialWeights:
        topology = {"replay_steps": 1, "snapshot_directory": str(tmp_path)}
        args = SimpleNamespace(sft_updates={"parallel_topology": topology})
        configure_snapshot(args)
        weights = InitialWeights(args)
        weights._open_storage(0)
        _allocate(Path(weights.directory), {}, 4096)
        return weights

    original = tmp_path / "weights"
    original.write_bytes(b"unrelated")
    first, second = create(), create()
    first.close()
    assert not Path(first.directory).exists()
    assert (Path(second.directory) / "weights").stat().st_size == 4096
    second.close()
    assert original.read_bytes() == b"unrelated"


@pytest.fixture
def replay_dataset(tmp_path, monkeypatch, request):
    from relax.components.sft import SFTStreamingDataset

    prefetch, rows = request.param

    monkeypatch.setenv("RELAX_SFT_RAW_TEXT_CONCAT", "1")
    path = tmp_path / "train.jsonl"
    with path.open("w") as f:
        for i in range(rows):
            messages = [{"role": "user", "content": str(i)}, {"role": "assistant", "content": "a"}]
            f.write(json.dumps({"input": messages}) + "\n")

    class Tokenizer:
        bos_token_id, eos_token_id = 1, 2

        def __call__(self, text):
            return {"input_ids": [1, *text.encode(), 2]}

    dataset = SFTStreamingDataset(str(path), tokenizer=Tokenizer(), prefetch_max_cached=prefetch)
    try:
        dataset.shuffle(0)
        yield dataset
    finally:
        dataset.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("replay_dataset", [(0, 3), (3, 9)], indirect=True)
async def test_topology_replay_republishes_global_samples_in_fresh_partitions(replay_dataset) -> None:
    from relax.components.sft import SFT

    dataset = replay_dataset
    producer = SimpleNamespace(
        step=0,
        config=SimpleNamespace(
            sft_updates={"parallel_topology": {"replay_steps": 2}},
            global_batch_size=2,
            multimodal_keys=None,
            loss_type="sft",
            generation_task="text",
            sft_async_prepack=False,
        ),
        _dataset=dataset,
        _tokenizer=dataset.tokenizer,
        _train_size=len(dataset),
        _logger=Mock(),
        _wait_for_buffer_capacity=AsyncMock(),
        _maybe_print_first_sample=Mock(),
        _maybe_produce_eval=AsyncMock(),
        data_system_client=SimpleNamespace(async_put=AsyncMock()),
    )
    for _ in range(4):
        await SFT.func_or_class._produce_one_step(producer)
        if producer.step == 3:
            assert dataset.index_manager.current_epoch == 0
            assert dataset.index_manager.position == 2
    puts = [call.kwargs for call in producer.data_system_client.async_put.await_args_list]
    assert len({p["partition_id"] for p in puts}) == 4
    batches = [[row.tolist() for row in p["data"]["tokens"]] for p in puts]
    assert batches[0] != batches[1]
    assert batches[:2] == batches[2:]


@pytest.mark.asyncio
@pytest.mark.parametrize("replay_dataset", [(3, 9)], indirect=True)
async def test_topology_replay_remote_producer_preserves_shard_offset(replay_dataset) -> None:
    from relax.components.sft import _SFTBatchProducerActor

    config = SimpleNamespace(sft_updates={"parallel_topology": {"replay_steps": 2}})
    actor_cls = _SFTBatchProducerActor.__ray_metadata__.modified_class
    producer = actor_cls(config, shard_id=1, num_shards=2)
    producer._dataset = replay_dataset
    producer._train_size = len(replay_dataset)
    producer._tokenizer = replay_dataset.tokenizer
    producer.data_system_client = SimpleNamespace(async_put=AsyncMock())
    for step, expected_end in enumerate((4, 8, 4)):
        await producer.produce_partition(step, str(step), 4, False)
        assert replay_dataset.index_manager.position == expected_end
    puts = producer.data_system_client.async_put.await_args_list
    assert [p.kwargs["partition_id"] for p in puts] == ["0", "1", "2"]
    batches = [[row.tolist() for row in p.kwargs["data"]["tokens"]] for p in puts]
    assert batches[0] == batches[2] != batches[1]


@pytest.mark.parametrize("storage,retained", [("default", False), ("cold", False), ("custom", True)])
def test_topology_replay_switches_and_rolls_back(tmp_path, monkeypatch, storage, retained) -> None:
    from relax.hot_tune.control import UpdateControl
    from relax.hot_tune.megatron.state import TOPOLOGY_TARGET
    from relax.hot_tune.sft import groups

    reuse = storage != "cold" and not retained
    topology = {"replay_steps": 2}
    if storage != "default":
        topology["snapshot_directory"] = str(tmp_path) if storage == "custom" else None
    config = SimpleNamespace(
        sft_updates={"directory": str(tmp_path), "parallel_topology": topology},
        loss_type="sft",
        train_backend="megatron",
        load="initial",
        hf_checkpoint="initial",
        megatron_to_hf_mode="bridge",
        optimizer="adam",
        bf16=True,
        tensor_model_parallel_size=2,
        data_parallel_size=1,
        global_batch_size=2,
        micro_batch_size=1,
        start_rollout_id=0,
        fully_async=False,
        hybrid=False,
        offload_train=False,
        kl_coef=0,
        use_kl_loss=False,
        opd_teacher_load=None,
        save=None,
        sft_async_prepack=False,
        sft_wholepack=False,
        fp8_param_gather=False,
        use_megatron_fsdp=False,
    )
    original, replacement, rebuilt = Mock(), Mock(), Mock()

    def allocate_next(*args, **kwargs):
        if allocate.call_count == 2:
            original.terminate.assert_called_once()
            return replacement
        if allocate.call_count == 3:
            replacement.terminate.assert_called_once()
            return rebuilt
        return original

    allocate = Mock(side_effect=allocate_next)
    monkeypatch.setattr(groups, "allocate_train_group", allocate)
    monkeypatch.setattr(groups.ray, "get", lambda refs, timeout: refs)
    for worker_group in (original, replacement, rebuilt):
        worker_group.async_inference_call.side_effect = lambda name, *args: (
            [{}, {"Parameter": 1}] if name == "release_sft_state" and retained else [None, None]
        )
    client = UpdateControl(tmp_path, mode="benchmark")
    client.job_state.initialize()
    manager = groups.SFTTrainingGroups(config, 2, None, None, "actor", Event())
    plan = client.enqueue("plan", dict(target=TOPOLOGY_TARGET, candidate={"tp": 1}, expected_revision=0), None)
    manager.switch.plan(config, 1, plan["id"])
    assert allocate.call_count == 1
    apply = client.enqueue("apply", dict(plan_id=plan["id"], expected_revision=0), None)
    assert manager.before_step(1, Mock())[1] is original
    target, group = manager.before_step(2, Mock())
    assert group is (original if reuse else replacement) and target.data_parallel_size == 2
    assert client.status(apply["id"])["phase"] == "awaiting_execution"
    manager.switch.after_step(2, {"train/loss": 1.0, "train/grad_norm": 1.0, "optimizer_updated": True})
    receipt = client.status(apply["id"])
    assert receipt["phase"] == "verified"
    times = receipt["seconds"]
    assert 0 <= times["boundary_to_ready"] <= times["boundary_to_update"] <= times["first_valid_result"]
    client.enqueue("rollback", dict(update_id=apply["id"], expected_revision=1), None)
    restored, group = manager.before_step(4, Mock())
    assert group is (original if reuse else rebuilt) and restored.data_parallel_size == 1
    assert allocate.call_count == (1 if reuse else 3)
    manager.close()
    if reuse:
        assert [call.args[0] for call in original.async_inference_call.call_args_list] == [
            "release_sft_state",
            "rebuild_sft_state",
            "release_sft_state",
            "rebuild_sft_state",
            "remove_sft_snapshot",
        ]
    else:
        replacement.terminate.assert_called_once()
    assert original.terminate.call_count == (0 if reuse else 1)
