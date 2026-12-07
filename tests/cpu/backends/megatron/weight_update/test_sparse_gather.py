# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""The verl bytewise shard differ and batched sparse gather on CPU."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from relax.backends.megatron.weight_update.sparse_gather import (
    SparseGatherTraffic,
    gather_slot_entries_to_rank0,
    shard_delta_indices,
)


@pytest.mark.parametrize(
    ("dtype", "word_dtype", "old_nan", "new_nan", "negative_zero"),
    [
        (torch.bfloat16, torch.int16, 0x7FC1, 0x7FC2, -(1 << 15)),
        (torch.float32, torch.int32, 0x7FC00001, 0x7FC00002, -(1 << 31)),
    ],
)
def test_shard_delta_indices_compares_raw_words(dtype, word_dtype, old_nan, new_nan, negative_zero):
    previous = torch.tensor([old_nan, 0, old_nan, 17], dtype=word_dtype).view(dtype)
    current = torch.tensor([new_nan, negative_zero, old_nan, 17], dtype=word_dtype).view(dtype)
    indices, values = shard_delta_indices(current, previous, offset=11)
    assert indices.tolist() == [11, 12]
    assert values.view(word_dtype).tolist() == [new_nan, negative_zero]


def _gather_on_two_ranks(rank, path):
    dist.init_process_group("gloo", init_method=path, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    group = dist.group.WORLD
    try:
        indices = torch.tensor([0, 5, 2] if rank == 0 else [8], dtype=torch.int32)
        raw_words = torch.tensor([0x7FC2, -32768, 0x3F80] if rank == 0 else [0x4000], dtype=torch.int16)
        counts = torch.tensor([2, 0, 1] if rank == 0 else [1, 0, 0], dtype=torch.int64)
        for budget in (None, 12):
            result = gather_slot_entries_to_rank0(indices, raw_words.view(torch.bfloat16), counts, group, budget)
            if rank == 1:
                assert result is None
                continue
            expected = [([0, 5, 8], [0x7FC2, -32768, 0x4000]), ([], []), ([2], [0x3F80])]
            for (idx, values), (wanted_idx, wanted_words) in zip(result, expected, strict=True):
                assert idx.dtype == torch.int32
                assert idx.tolist() == wanted_idx
                assert values.view(torch.int16).tolist() == wanted_words

        empty = gather_slot_entries_to_rank0(indices[:0], raw_words[:0].view(torch.bfloat16), counts * 0, group)
        if rank == 0:
            assert len(empty) == 3 and all(idx.numel() == val.numel() == 0 for idx, val in empty)
        else:
            assert empty is None

        # One oversized slot cannot be cut at a slot boundary. Inspect the
        # actual receive buffers passed to Gloo and the streaming consumer.
        traffic = SparseGatherTraffic()
        pieces, allocations = [], []
        gather = dist.gather

        def measured(tensor, gather_list, **kwargs):
            if gather_list:
                allocations.append(sum(recv.nbytes for recv in gather_list))
            return gather(tensor, gather_list, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dist, "gather", measured)
            result = gather_slot_entries_to_rank0(
                indices,
                raw_words.view(torch.bfloat16),
                counts.sum().reshape(1),
                group,
                12,
                consume=lambda slot, idx, val: pieces.append((slot, idx.tolist(), val.view(torch.int16).tolist())),
                traffic=traffic,
            )
        assert result is None
        assert traffic.payload_rounds == 3
        assert traffic.local_gather_index_bytes == indices.nbytes
        assert traffic.local_gather_value_bytes == raw_words.nbytes
        assert traffic.local_count_received_bytes == traffic.local_count_input_bytes == 8
        assert traffic.peak_root_padded_bytes == 12
        if rank == 0:
            assert [a + b for a, b in zip(allocations[::2], allocations[1::2], strict=True)] == [12, 12, 12]
            assert pieces == [(0, [0], [0x7FC2]), (0, [5], [-32768]), (0, [2, 8], [0x3F80, 0x4000])]
            assert traffic.local_padding_index_bytes + traffic.local_padding_value_bytes == 0
        else:
            assert not pieces
            assert (traffic.local_padding_index_bytes, traffic.local_padding_value_bytes) == (8, 4)

        # Fail each local preparation boundary while peers use real Gloo.
        # Every rank must report the same error and then reuse the process group.
        for failure in ("counts", "values", "padding", "compaction", "consumer"):
            empty_like, pad, cat = torch.empty_like, torch.nn.functional.pad, torch.cat

            def allocate(tensor, *args, **kwargs):
                if rank == 0 and (
                    (failure == "counts" and tensor.dtype == torch.int64)
                    or (failure == "values" and tensor.dtype == torch.bfloat16)
                ):
                    raise RuntimeError(f"injected {failure} OOM")
                return empty_like(tensor, *args, **kwargs)

            def padding(*args, **kwargs):
                if rank == 1 and failure == "padding":
                    raise RuntimeError("injected padding OOM")
                return pad(*args, **kwargs)

            def compact(*args, **kwargs):
                if rank == 0 and failure == "compaction":
                    raise RuntimeError("injected compaction OOM")
                return cat(*args, **kwargs)

            def consume(*args):
                if failure == "consumer":
                    raise RuntimeError("injected consumer failure")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(torch, "empty_like", allocate)
                patch.setattr(torch.nn.functional, "pad", padding)
                patch.setattr(torch, "cat", compact)
                with pytest.raises(RuntimeError, match=f"injected {failure}"):
                    gather_slot_entries_to_rank0(
                        indices, raw_words.view(torch.bfloat16), counts, group, 12, consume=consume
                    )
            retry = gather_slot_entries_to_rank0(indices, raw_words.view(torch.bfloat16), counts, group, 12)
            if rank == 0:
                assert retry[0][0].tolist() == [0, 5, 8]
                assert retry[0][1].view(torch.int16).tolist() == [0x7FC2, -32768, 0x4000]
    finally:
        dist.destroy_process_group()


def test_sparse_gather_preserves_raw_words_with_empty_slots_and_bounded_subrounds(tmp_path):
    torch.multiprocessing.start_processes(
        _gather_on_two_ranks, args=((tmp_path / "sparse-ranks").as_uri(),), nprocs=2, start_method="fork"
    )


def _gather_overlapping_groups(rank, rendezvous):
    from collections import defaultdict

    from relax.backends.megatron.weight_update.gather_queue import _GatherQueue
    from relax.backends.megatron.weight_update.sparse_gather import agree_on_sparse_work

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=15))
    try:
        groups = [dist.new_group([0, 1]), dist.new_group([0, 2])]
        control = torch.zeros(1, dtype=torch.int32)
        for failure in ("a", "direct", None):
            received = []

            def consume(name, dtype, shape, idx, val):
                if name == failure:
                    raise RuntimeError("injected consumer failure")
                received.append((name, idx.tolist(), val.tolist()))

            queue = _GatherQueue(16, rank == 0, consume, defaultdict(SparseGatherTraffic))
            with agree_on_sparse_work(dist.group.WORLD, control):
                queue.put(
                    None,
                    [("direct", (1,))],
                    "bfloat16",
                    torch.tensor([1]),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([7], dtype=torch.bfloat16),
                )
                for peer, group in enumerate(groups, 1):
                    if rank in (0, peer):
                        queue.put(
                            group,
                            [("ab"[peer - 1], (3,))],
                            "bfloat16",
                            torch.tensor([1]),
                            torch.tensor([rank], dtype=torch.int32),
                            torch.tensor([rank + 1], dtype=torch.bfloat16),
                        )
                queue.prepare()

            def flush():
                with agree_on_sparse_work(dist.group.WORLD, control):
                    queue.flush_all()

            if failure:
                with pytest.raises(RuntimeError, match="injected consumer failure"):
                    flush()
            else:
                flush()
                if rank == 0:
                    assert received == [("direct", [0], [7]), ("a", [0, 1], [1, 2]), ("b", [0, 2], [1, 3])]
    finally:
        dist.destroy_process_group()


def test_sparse_gather_failure_drains_other_owner_groups_before_global_vote(tmp_path):
    torch.multiprocessing.start_processes(
        _gather_overlapping_groups, args=((tmp_path / "overlap").as_uri(),), nprocs=3, start_method="fork"
    )
