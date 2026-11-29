# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _exercise_rank(rank, init_url):
    from relax.backends.megatron import cp_utils
    from relax.backends.megatron.data import DataIterator
    from relax.utils import device
    from relax.utils.data.stream_dataloader import MicroBatchListIterator

    timeout = timedelta(seconds=45)
    dist.init_process_group("gloo", rank=rank, world_size=6, init_method=init_url, timeout=timeout)
    try:
        dp, cp = divmod(rank, 2)
        cp_groups = [dist.new_group([2 * i, 2 * i + 1], timeout=timeout) for i in range(3)]
        dp_groups = [dist.new_group(list(range(i, 6, 2)), timeout=timeout) for i in range(2)]
        groups = SimpleNamespace(
            get_context_parallel_world_size=lambda: 2,
            get_context_parallel_rank=lambda: cp,
            get_context_parallel_group=lambda: cp_groups[dp],
            get_tensor_model_parallel_world_size=lambda: 1,
            get_data_parallel_world_size=lambda **kwargs: 3,
            get_data_parallel_group=lambda **kwargs: dp_groups[cp],
        )
        # Only DP2 needs the second microbatch to run at CP2; all DP peers must agree.
        lengths = [6, 6, 6, 6, 17 if dp == 2 else 6, 6]
        ids = list(range(dp * 6, dp * 6 + 6))
        masks = [torch.tensor([i % 2, 1]) for i in ids]
        rows = dict(total_lengths=lengths, ids=ids, loss_masks=masks)
        plan = [[0, 1, 2], [3, 4, 5], [0, 1, 2], [3, 0, 1]]
        it = DataIterator(rows, micro_batch_indices=plan)
        vpp_batches = [({key: [values[i] for i in indices] for key, values in rows.items()}, None) for indices in plan]
        vpp_chunks = [MicroBatchListIterator(vpp_batches) for _ in range(2)]
        with (
            patch.object(cp_utils, "mpu", groups),
            patch.object(device, "make_current_torch_device", return_value=torch.device("cpu")),
        ):
            cp1_tokens = []
            for mb, indices in enumerate(plan):
                batch = it.get_next(list(rows))
                size = cp_utils.dynamic_cp_split_data(batch, 16)
                chosen = batch["ids"]
                for chunk in vpp_chunks:
                    chunk_batch, _ = next(chunk)
                    cp_utils.dynamic_cp_split_data(chunk_batch, 16)
                    assert chunk_batch["ids"] == chosen
                if mb == 1:
                    assert size == 2 and chosen == [ids[i] for i in indices]
                    continue
                assert size == 1
                cp1_tokens.append(sum(batch["total_lengths"]))
                assert all(
                    torch.equal(m, masks[ids.index(i)]) for i, m in zip(chosen, batch["loss_masks"], strict=True)
                )
                result = {
                    "logprobs": [torch.tensor([float(i), i + 0.5]) for i in chosen],
                    "_dcp_meta": dict(
                        dynamic_cp_size=1,
                        dynamic_cp_rank=0,
                        total_lengths=batch["total_lengths"],
                        response_lengths=[2] * len(chosen),
                        partition_order=batch["_dcp_partition_order"],
                    ),
                }
                outputs = cp_utils.dynamic_cp_merge_output([result], 2, cp)[0]["logprobs"]
                for actual, i in zip(outputs, indices, strict=True):
                    torch.testing.assert_close(actual, torch.tensor([float(ids[i]), ids[i] + 0.5]), rtol=0, atol=0)

            # Each side owns the heavier partition once in the last two CP1 microbatches.
            assert sorted(cp1_tokens[-2:]) == [6, 12]
            replay = it.reset().get_next(["total_lengths"])
            cp_utils.dynamic_cp_split_data(replay, 16)
            assert sum(replay["total_lengths"]) == cp1_tokens[0]
            # DP2's heaviest CP1 subgroup would have 640 rows. All replicas
            # must choose CP2 before entering the same MoK collectives.
            mok_args = SimpleNamespace(
                moe_megakernel_backend="mok",
                fp8="e4m3",
                fp8_recipe="mxfp8",
                moe_megakernel_backend_config={"fixed_num_local_tokens": 512},
                sequence_parallel=False,
            )
            packed = {"total_lengths": [320 if dp == 2 else 64] * 3}
            assert cp_utils.dynamic_cp_split_data(packed, 512, mok_args=mok_args, pad_multiplier=128) == 2
    finally:
        dist.destroy_process_group()


def test_dynamic_cp_rotation_round_trip(tmp_path):
    """Ref and training agree on ownership, and outputs restore original order
    over DP3 x CP2."""
    deadline = monotonic() + 120
    workers = mp.start_processes(
        _exercise_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=6, start_method="spawn", join=False
    )
    try:
        while (remaining := deadline - monotonic()) > 0:
            if workers.join(timeout=remaining):
                return
        pytest.fail("Dynamic CP Gloo test exceeded 120 seconds")
    finally:
        for worker in workers.processes:
            if worker.is_alive():
                worker.kill()
        for worker in workers.processes:
            worker.join(timeout=1)


@pytest.mark.parametrize("prefix", ["ref_", ""])
@pytest.mark.parametrize("layout", ["single", "shared_ep", "dynamic_cp", "bounded_workspace"])
def test_streaming_forward_preserves_ordinals_and_full_logprobs(monkeypatch, prefix, layout):
    from relax.backends.megatron import actor as actor_module

    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        max_tokens_per_gpu=16,
        dynamic_context_parallel=layout in ("single", "dynamic_cp"),
        qkv_format="thd",
        expert_model_parallel_size=8 if layout == "shared_ep" else 1,
    )
    if layout == "bounded_workspace":
        actor.args.fp8 = "e4m3"
        actor.args.fp8_recipe = "mxfp8"
        actor.args.moe_megakernel_backend = "mok"
        actor.args.moe_megakernel_backend_config = {"fixed_num_local_tokens": 512}
        actor.args.tensor_model_parallel_size = 1
        actor.args.context_parallel_size = 1
    coordinated = layout != "single"
    actor.data_system_client = SimpleNamespace(async_put=AsyncMock(), get_meta=Mock())
    mpu = actor_module.mpu
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda **_: 2 if coordinated else 1)
    monkeypatch.setattr(
        mpu, "get_context_parallel_world_size", lambda: 2 if actor.args.dynamic_context_parallel else 1
    )
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda: True)

    if coordinated:
        monkeypatch.setattr(mpu, "get_tensor_and_data_parallel_group", lambda **_: None)
        monkeypatch.setattr(actor_module.dist, "all_reduce", lambda values, **_: None)
        monkeypatch.setattr(actor_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))

    stream = []
    for ids in ([9, 4], [8, 3]):
        data = dict(ids=ids, total_lengths=[6, 6], response_lengths=[2, 2])
        stream.append((data, SimpleNamespace(samples=ids)))
    if coordinated:
        stream.extend(
            [
                (None, SimpleNamespace(extra_info={"dummy_round": True})),
                (None, SimpleNamespace(extra_info={"stream_end": True})),
            ]
        )
    pending = iter(stream)
    monkeypatch.setitem(
        actor_module.StreamingTQIterator.__next__.__globals__,
        "get_data_from_transfer_queue",
        lambda *_, **kw: stream[0] if kw["sampling_config"].get("dummy_template") else next(pending),
    )

    ordinals = []

    def compute_log_prob(iterators, counts, store_prefix):
        batch = iterators[0].get_next(["ids"])
        ordinals.append(batch["micro_batch_index"])
        return {store_prefix + "log_probs": [torch.tensor([i, i + 0.5]) for i in batch["ids"]]}

    actor.compute_log_prob = compute_log_prob
    key = prefix + "log_probs"
    actor._streaming_fwd_putback(0, key, prefix, ["ids"])
    assert ordinals == ([0, 1, 2] if coordinated else [0, 1])
    written = []
    for call in actor.data_system_client.async_put.await_args_list:
        ids = call.kwargs["metadata"].samples
        for i, row in zip(ids, call.kwargs["data"][key].unbind(), strict=True):
            written.append((i, row.tolist()))
    assert sorted(written) == [(i, [i, i + 0.5]) for i in (3, 4, 8, 9)]


@pytest.mark.parametrize("lengths", [[1282, 258, 130, 130, 1024, 768], [256, 256, 384, 321, 1153, 1536]])
def test_mok_cp_reuses_the_partition_that_fits_and_restores_response_order(monkeypatch, lengths):
    from relax.backends.megatron import cp_utils
    from relax.utils import device

    padded = [(length + 127) // 128 * 128 for length in lengths]
    args = SimpleNamespace(
        sequence_parallel=True,
        moe_megakernel_backend="mok",
        fp8="e4m3",
        fp8_recipe="mxfp8",
        moe_megakernel_backend_config={"fixed_num_local_tokens": 512},
    )
    monkeypatch.setattr(device, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(cp_utils.mpu, "get_context_parallel_world_size", lambda: 4)
    monkeypatch.setattr(cp_utils.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(cp_utils.mpu, "get_data_parallel_world_size", lambda **_: 1)
    monkeypatch.setattr(cp_utils.mpu, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(cp_utils.mpu, "get_dynamic_data_context_parallel_groups", lambda **_: None)
    monkeypatch.setattr(cp_utils, "all_gather_with_cp", lambda value, *args, **kwargs: value)
    orders = []
    responses = [torch.tensor([i, i + 0.5]) for i in range(len(lengths))]
    for step in range(2):
        owners = []
        batches = []
        for cp_rank in range(4):
            monkeypatch.setattr(cp_utils.mpu, "get_context_parallel_rank", lambda rank=cp_rank: rank)
            batch = dict(total_lengths=lengths.copy(), ids=list(range(len(lengths))), micro_batch_index=step)
            assert cp_utils.dynamic_cp_split_data(batch, 1280, mok_args=args) == 2
            indices = batch["ids"]
            assert batch["total_lengths"] == [lengths[i] for i in indices]
            assert sum(padded[i] for i in indices) // (2 * 2) == 512
            owners.append(indices)
            batches.append(batch)
        assert owners[0] == owners[1] and owners[2] == owners[3]
        order = owners[0] + owners[2]
        assert sorted(order) == list(range(len(lengths)))
        # Simulate the two gathers; let production code reorder the numbered responses.
        gathered = [[responses[i] for i in group] for group in owners]
        monkeypatch.setattr(cp_utils, "_nccl_all_gather_variable_tensors", lambda *_, result=gathered: result)
        for cp_rank, batch in enumerate(batches):
            fields = {
                "dynamic_cp_size": 2,
                "dynamic_cp_rank": cp_rank % 2,
                "total_lengths": batch["total_lengths"],
                "response_lengths": [2] * len(batch["ids"]),
                "partition_order": batch["_dcp_partition_order"],
            }
            merged = cp_utils.dynamic_cp_merge_output(
                [{"log_probs": gathered[cp_rank], "_dcp_meta": fields}], 4, cp_rank
            )
            torch.testing.assert_close(torch.stack(merged[0]["log_probs"]), torch.stack(responses))
        orders.append((owners[0], owners[2]))
    assert orders[1] == orders[0][::-1]
