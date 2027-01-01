# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Variable-document SFT updates and version-scoped GRPO on the CPU data path."""

import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from relax.engine.sft.data_state import restore_data_state, save_data_state
from relax.engine.sft.dataset.streaming import ProcessedSample
from relax.engine.sft.packed_producer import PackedSFTProducer
from relax.utils.data.greedy_packing import PackingPlan
from relax.utils.data.packed_length_rounds import PLAN_KEY, packed_microbatches, restore_packed_plans
from relax.utils.data.rollout_packing import rollout_assignments, rollout_metadata


class _Rows:
    def __init__(self):
        self.index_manager = self
        self.position = self.current_epoch = 0
        self.total_size = 7
        self.data = [
            ProcessedSample(torch.full((n,), i), torch.ones(n), n, None, i)
            for i, n in enumerate([9, 6, 4, 8, 7, 5, 5])
        ]

    def reset(self, position, epoch_id):
        self.position, self.current_epoch = position, epoch_id

    def shuffle(self, epoch, position=0):
        self.reset(position, epoch)

    async def get_batch_async(self, n, *, stop_at_epoch):
        assert stop_at_epoch and self.position < self.total_size
        rows = self.data[self.position : self.position + n]
        self.position += len(rows)
        return rows, False

    def get_batch_by_indices(self, indices):
        return [self.data[i] for i in indices]


def _producer():
    return PackedSFTProducer(PackingPlan(5), dict(limit=10, cp=1, ratio=4, mbs=1), 2, 1)


def test_sealed_sft_resume_keeps_unpublished_rows(tmp_path):
    args = SimpleNamespace(save=str(tmp_path), load=str(tmp_path), global_batch_size=1)
    dataset = _Rows()
    p = _producer()
    rows, _, _ = asyncio.run(p.prepare(dataset, 0))
    assert [row.source_idx for row in rows] == [3, 4]
    assert dataset.position == 5
    assert p.stream.committed_docs == 0
    save_data_state(args, dataset, 1, 7, rows, packing=p)
    p.acknowledge()
    assert set(p.rows) == {0, 1, 2}
    fresh = _Rows()
    resumed = _producer()
    restore_data_state(args, fresh, 1, 7, packing=resumed)
    expected = asyncio.run(p.prepare(dataset, 1))
    replay = asyncio.run(resumed.prepare(fresh, 1))
    assert fresh.position == 5
    assert replay[2] == expected[2]
    assert [row.source_idx for row in replay[0]] == [0, 1, 2]
    assert resumed.issued.digest == p.issued.digest
    with pytest.raises(ValueError, match="without its matching"):
        restore_data_state(args, fresh, 2, 7, packing=_producer())


def _cohort():
    samples = [
        SimpleNamespace(index=i, group_index=i // 3, weight_versions=["17"], weight_version_spans=[]) for i in range(6)
    ]
    meta = [{"total_lengths": n, "sample_index": i} for i, n in enumerate([9, 7, 3, 6, 4, 8])]
    rollout_metadata(samples, meta)
    options = dict(
        rows=6, group_size=3, plan=asdict(PackingPlan()), limit=10, cp=1, mbs=1, ratio=4, update_id=3, rounds=None
    )
    return samples, meta, options


def test_sealed_grpo_requires_one_policy_and_complete_groups():
    samples, meta, options = _cohort()
    samples[2].weight_version_spans = [SimpleNamespace(version="18")]
    with pytest.raises(ValueError, match="Mixed"):
        rollout_metadata(samples, meta)
    meta[2]["policy_version"] = "18"
    with pytest.raises(ValueError, match="policy"):
        rollout_assignments(dict(enumerate(meta)), 2, "train_3", options)
    meta[2]["policy_version"] = "17"
    meta[2]["group_index"] = 1
    with pytest.raises(ValueError, match="group"):
        rollout_assignments(dict(enumerate(meta)), 2, "train_3", options)
    meta[2]["group_index"] = 0
    with pytest.raises(ValueError, match="split"):
        rollout_assignments(dict(enumerate(meta)), 2, "train_3", {**options, "rounds": 1})


def test_sealed_grpo_uses_whole_rollout_with_uneven_rank_rows():
    _, meta, options = _cohort()
    meta = dict(zip([51, 7, 22, 8, 1, 9], meta))
    assignments, updates = rollout_assignments(meta, 2, "train_3", options)
    # Rank 1 took the lighter first pack, so it gets the first 10-token tie.
    assert assignments == [[51, 8, 1], [9, 7, 22]]
    assert updates[51][PLAN_KEY]["groups"] == [[51], [8, 1]]
    assert updates[9][PLAN_KEY]["groups"] == [[9], [7, 22]]
    # Five identities cannot form a global batch divisible by two, but two sealed packs are legal.
    meta = {
        i: dict(sample_index=i, total_lengths=n, group_index=1, policy_version=None)
        for i, n in enumerate([9, 4, 3, 2, 1])
    }
    assignments, _ = rollout_assignments(meta, 2, "train_4", {**options, "rows": 5, "group_size": 5})
    assert assignments == [[0, 4], [1, 2, 3]]


class _Partition:
    def __init__(self, rows):
        self.rows = rows
        self.global_indexes = set(rows)

    def get_custom_meta(self, ids):
        return {i: self.rows[i] for i in ids}

    def set_custom_meta(self, updates):
        self.rows.update(updates)


@pytest.mark.parametrize("ratio", [4, None])
def test_sealed_sft_tq_uses_actual_storage_ids_and_replays_before_ready(tmp_path, ratio):
    pytest.importorskip("transfer_queue.sampler")
    from relax.backends.fsdp_turbo.turbo_config_utils import length_round_sampler

    config = dict(
        relax_performance={"use_packing": True},
        memory={"chunk_loss": ratio is not None},
    )
    model_config = {"indexer_compress_ratio": ratio} if ratio else {"model_type": "glm5_next", "text_config": {}}
    (tmp_path / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        turbo_config=json.dumps(config),
        loss_type="sft",
        micro_batch_size=1,
        global_batch_size=2,
        sft_packing_strategy="greedy_fill",
        greedy_fill_packing_window=5,
        resource={"actor": [1, 2]},
        max_tokens_per_gpu=10,
        calculate_per_token_loss=True,
        hf_checkpoint=str(tmp_path),
        task_type="causal_lm",
        generation_task="text",
    )
    sampler = length_round_sampler(args, "sft", 2)
    producer = PackedSFTProducer.from_config(args)
    dataset = _Rows()
    asyncio.run(producer.prepare(dataset, 0))
    producer.acknowledge()
    _, batch, md = asyncio.run(producer.prepare(dataset, 1))
    partition = _Partition(dict(zip([87, 5, 36], md)))
    kw = dict(task_name="sft_train", partition_id="sft_1", batch_index=0, partition=partition)
    assert sampler.sample([5, 87], 1, dp_rank=0, **kw) == ([], [])
    assert sampler.sample([5, 36, 87], 1, dp_rank=1, **kw)[0] == [5, 36]
    assert sampler.sample([], 1, dp_rank=0, **kw)[0] == [87]
    assert sampler.sample([], 1, dp_rank=1, **kw)[0] == [5, 36]
    plans = []
    for rank, keys in enumerate([[87], [5, 36]]):
        rows = list(partition.get_custom_meta(keys).values())
        plans.append(
            restore_packed_plans(
                [r["total_lengths"] for r in rows],
                [dict(ids=[r["sealed_id"] for r in rows], metadata=rows)],
                rank,
                1,
                10,
                1,
                ratio or 1,
            )
        )
    assert packed_microbatches(plans, 1, 2) == [[[0]], [[0, 1]]]
    assert batch["total_lengths"] == [9, 6, 4]


def test_sealed_grpo_tq_replays_all_ranks_after_partial_readiness():
    pytest.importorskip("transfer_queue")
    from relax.utils.data.identity_window_sampler import IdentityWindowSampler

    _, meta, options = _cohort()
    part = _Partition(dict(zip([51, 7, 22, 8, 1, 9], meta)))
    sampler = IdentityWindowSampler(dp_size=2, placement="balanced")
    kwargs = dict(task_name="train", batch_index=0, partition_id="train_3", rl_train_packing=options, partition=part)
    assert sampler.sample([51, 7, 22, 8], 1, dp_rank=0, **kwargs) == ([], [])
    assert sampler.sample(sorted(part.rows), 1, dp_rank=1, **kwargs)[0] == [9, 7, 22]
    assert sampler.sample([], 1, dp_rank=0, **kwargs)[0] == [51, 8, 1]
    assert sampler.sample([], 1, dp_rank=1, **kwargs)[0] == [9, 7, 22]
    assert part.rows[9][PLAN_KEY]["global_count"] == 6


def test_sealed_grpo_debug_data_normalizes_before_sharding(tmp_path):
    pytest.importorskip("transfer_queue")
    from relax.utils.utils import get_debug_data

    path = tmp_path / "responses.pt"
    samples = [
        dict(
            index=i,
            group_index=i // 3,
            status="completed",
            tokens=[i] * n,
            response_length=2,
            reward=float(10 * (i // 3) + i % 3),
            prompt="demo",
            response="answer",
        )
        for i, n in enumerate([9, 7, 3, 6, 4, 8])
    ]
    torch.save({"samples": samples[::-1]}, path)
    args = SimpleNamespace(
        debug_train_only=True,
        load_debug_rollout_data=str(path),
        load_debug_rollout_data_subsample=None,
        advantage_estimator="grpo",
        n_samples_per_prompt=3,
        rewards_normalization=True,
        grpo_std_normalization=False,
        custom_convert_samples_to_train_data_path=None,
        custom_reward_post_process_path=None,
        agentic_custom_advantage_path=None,
        reward_key=None,
        use_rollout_indexer_replay=False,
        use_opd=False,
        multimodal_keys=None,
    )
    _, _, options = _cohort()
    seen = []
    for rank in range(2):
        batch = get_debug_data(args, 3, 1, rank, rl_packing=options, dp_size=2)
        for j, i in enumerate(batch["sample_indices"]):
            seen.append(i)
            assert batch["tokens"][j] == samples[i]["tokens"]
            assert batch["rewards"][j] == float(i % 3 - 1)
            assert batch["group_index"][j] == i // 3
            assert batch["loss_masks"][j] == [1, 1]
    assert sorted(seen) == list(range(6))


def test_sealed_sft_filter_stops_at_epoch_even_after_skips():
    import threading

    from relax.engine.sft.dataset.streaming import SFTStreamingDataset
    from relax.utils.data.streaming_dataset import IndexManager

    data = object.__new__(SFTStreamingDataset)
    data.index_manager = IndexManager(5, seed=42)
    data._prefetch = None
    data._first_error = None
    data._error_lock = threading.Lock()
    data.shuffle(0)
    order = list(data.index_manager.indices)
    data._render_one = lambda idx: None if idx == order[0] else idx

    async def finalize(idx):
        return idx

    data._finalize_async = finalize
    batch, crossed = asyncio.run(data.get_batch_async(5, stop_at_epoch=True))
    assert list(batch) == order[1:] and not crossed and data.index_manager.position == 5
    batch, crossed = asyncio.run(data.get_batch_async(5, stop_at_epoch=True))
    assert crossed and len(batch) == 4 and data.index_manager.current_epoch == 1
