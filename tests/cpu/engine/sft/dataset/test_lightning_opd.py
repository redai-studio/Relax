# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from argparse import Namespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from relax.engine.sft.data_state import restore_data_state, save_data_state
from relax.engine.sft.dataset.lightning_opd import LightningOPDDataset
from relax.engine.sft.dataset.streaming import pack_samples_for_tq
from relax.utils.training.data_fields import build_data_fields


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(char) for char in text]

    def __len__(self):
        return 128


# Like Qwen checkpoints, the model pads its vocabulary beyond the tokenizer's named tokens.
VOCAB_SIZE = 160


def row(prompt="ab"):
    return {
        "prompt": prompt,
        "metadata": {"response_tokens": [5, 6, 7], "loss_mask": [1, 0, 1], "teacher_log_probs": [-1.0, -0.5, -2.0]},
    }


def test_parquet_to_actor_preserves_response_positions_and_batch_order(tmp_path):
    path = tmp_path / "rollouts.parquet"
    pq.write_table(pa.Table.from_pylist([row("a"), row("ab"), row("abc")]), path, row_group_size=1)
    dataset = LightningOPDDataset(str(path), tokenizer=Tokenizer(), vocab_size=VOCAB_SIZE)
    batch = pack_samples_for_tq(dataset.get_batch_by_indices([2, 0]))
    args = Namespace(loss_type="lightning_opd")
    assert set(batch) == set(build_data_fields(args))
    assert [r.tolist() for r in batch["tokens"]] == [[97, 98, 99, 5, 6, 7], [97, 5, 6, 7]]
    assert batch["total_lengths"] == [6, 4]
    assert batch["response_lengths"] == [3, 3]
    assert [r.tolist() for r in batch["loss_masks"]] == [[1, 0, 1]] * 2
    assert [r.tolist() for r in batch["teacher_log_probs"]] == [[-1, -0.5, -2]] * 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"teacher_log_probs": [-1.0]},
        {"teacher_log_probs": [0.0, float("nan"), -1.0]},
        {"prompt_ids": [97]},
        {"loss_mask": [0, 0, 0]},
        {"response_tokens": [VOCAB_SIZE, 6, 7]},
    ],
)
def test_invalid_cached_trajectory_reports_file_and_row(tmp_path, overrides):
    path = tmp_path / "bad.parquet"
    sample = row()
    sample["metadata"].update(overrides)
    pq.write_table(pa.Table.from_pylist([sample]), path)
    with pytest.raises(ValueError, match=r"bad\.parquet row 0"):
        LightningOPDDataset(str(path), tokenizer=Tokenizer(), vocab_size=VOCAB_SIZE).get_batch(1)


def test_checkpoint_restores_next_offline_batch_across_epoch(tmp_path):
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([row("a"), row("ab"), row("abc")]), path)
    args = Namespace(loss_type="lightning_opd", prompt_data=str(path), load=str(tmp_path), save=str(tmp_path))
    dataset = LightningOPDDataset(str(path), tokenizer=Tokenizer(), vocab_size=VOCAB_SIZE)
    first, _ = dataset.get_batch(2)
    save_data_state(args, dataset, 1, len(dataset), first)
    expected, _ = dataset.get_batch(2)
    resumed = LightningOPDDataset(str(path), tokenizer=Tokenizer(), vocab_size=VOCAB_SIZE)
    restore_data_state(args, resumed, 1, len(resumed))
    actual, crossed = resumed.get_batch(2)
    assert crossed
    assert [s.source_idx for s in actual] == [s.source_idx for s in expected]


def _producer_dataset(tmp_path, path, *, use_dynamic_batch_size):
    """Build the dataset as the SFT producer does, from a checkpoint config
    with a padded vocabulary."""
    from relax.components.sft import _create_sft_train_dataset

    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": VOCAB_SIZE}))
    config = Namespace(
        loss_type="lightning_opd",
        prompt_data=str(path),
        input_key="prompt",
        metadata_key="metadata",
        hf_checkpoint=str(tmp_path),
        seq_length=4,
        use_dynamic_batch_size=use_dynamic_batch_size,
        max_tokens_per_gpu=16,
        seed=42,
    )
    return _create_sft_train_dataset(
        config,
        tokenizer=Tokenizer(),
        processor_pool=None,
        capacity=config.max_tokens_per_gpu,
        prefetch_buffer_size=1,
        prefetch_chunk_size=1,
        prefetch_num_workers=1,
        pad_token_ids=frozenset(),
        oversize_strategy="keep",
        oversize_custom_fn=None,
        invalid_multimodal_strategy="error",
        task_type="causal_lm",
        classification_sentinel_token_id=None,
    )


@pytest.mark.parametrize(("dynamic", "limit"), [(False, 4), (True, 16)], ids=["fixed", "dynamic"])
def test_lightning_opd_dataset_enforces_batch_mode_length_limit(tmp_path, dynamic, limit):
    path = tmp_path / "long.parquet"
    # row() adds three response tokens to each prompt.
    pq.write_table(pa.Table.from_pylist([row("a" * (limit - 3)), row("a" * (limit - 2))]), path)
    dataset = _producer_dataset(tmp_path, path, use_dynamic_batch_size=dynamic)
    assert dataset.get_batch_by_indices([0])[0].total_length == limit
    with pytest.raises(
        ValueError, match=rf"long\.parquet row 1: sequence length {limit + 1} exceeds training capacity {limit}"
    ):
        dataset.get_batch_by_indices([1])


def test_lightning_opd_dataset_bounds_tokens_by_model_vocabulary(tmp_path):
    path = tmp_path / "padded.parquet"
    padded, outside = row(), row()
    # The sampler can draw padding row 150 although the tokenizer names only 128 tokens.
    padded["metadata"]["response_tokens"] = [5, 150, 7]
    outside["metadata"]["response_tokens"] = [5, VOCAB_SIZE, 7]
    pq.write_table(pa.Table.from_pylist([padded, outside]), path)
    dataset = _producer_dataset(tmp_path, path, use_dynamic_batch_size=True)
    assert dataset.get_batch_by_indices([0])[0].tokens.tolist() == [97, 98, 5, 150, 7]
    with pytest.raises(ValueError, match=r"padded\.parquet row 1: token ID outside the student model vocabulary"):
        dataset.get_batch_by_indices([1])


def test_lightning_opd_dataset_supports_sft_shutdown(tmp_path):
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([row("a"), row("ab")]), path)
    dataset = LightningOPDDataset(str(path), tokenizer=Tokenizer(), vocab_size=VOCAB_SIZE)
    dataset.get_batch(1)
    dataset.stop()
    dataset.stop()


def test_lightning_opd_bootstrap_sizes_epochs_from_parquet_rows(tmp_path):
    from relax.engine.sft.bootstrap import resolve_sft_num_rollout

    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([row()] * 4), path)
    config = Namespace(
        loss_type="lightning_opd",
        prompt_data=str(path),
        input_key="prompt",
        metadata_key="metadata",
        rollout_batch_size=2,
        num_epoch=3,
        num_rollout=None,
    )
    # The Controller sizes the run before any producer resolves the model vocabulary.
    resolve_sft_num_rollout(config)
    assert (config.num_rollout_per_epoch, config.num_rollout) == (2, 6)
