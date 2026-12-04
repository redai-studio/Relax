# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for consumed weight version stamping in train hooks."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from relax.utils.agentic_obs import train_hooks
from relax.utils.agentic_obs.config import resolve_agentic_obs_config
from relax.utils.agentic_obs.writers import close_observation_writers
from tests.utils.agentic_obs.helpers import read_jsonl


class _FakeMpu:
    """Minimal megatron.core.mpu stand-in for the emit path."""

    def __init__(
        self, *, tp_rank: int = 0, last_stage: bool = True, cp_size: int = 1, cp_rank: int = 0, dp_rank: int = 0
    ) -> None:
        self._tp_rank = tp_rank
        self._last_stage = last_stage
        self._cp_size = cp_size
        self._cp_rank = cp_rank
        self._dp_rank = dp_rank

    def get_tensor_model_parallel_rank(self) -> int:
        return self._tp_rank

    def is_pipeline_last_stage(self, ignore_virtual=False) -> bool:
        return self._last_stage

    def get_context_parallel_world_size(self) -> int:
        return self._cp_size

    def get_context_parallel_rank(self) -> int:
        return self._cp_rank

    def get_data_parallel_rank(self, with_context_parallel=False) -> int:
        return self._dp_rank

    def get_data_parallel_world_size(self, with_context_parallel=False) -> int:
        return 1


@pytest.fixture
def fake_mpu(monkeypatch):
    """Install a fake ``megatron.core`` so the emit path runs off-GPU."""

    def install(**kwargs) -> _FakeMpu:
        mpu = _FakeMpu(**kwargs)
        megatron = sys.modules.get("megatron") or SimpleNamespace()
        core = SimpleNamespace(mpu=mpu)
        monkeypatch.setitem(sys.modules, "megatron", megatron)
        monkeypatch.setitem(sys.modules, "megatron.core", core)
        monkeypatch.setattr(megatron, "core", core, raising=False)
        return mpu

    from relax.utils.agentic_obs import train_hooks

    train_hooks.close_train_appenders()
    close_observation_writers()
    monkeypatch.setattr(train_hooks, "_UPDATE_SEQUENCES", {})
    yield install
    train_hooks.close_train_appenders()
    close_observation_writers()


def _rollout_data(export_ids: list[int], **overrides: Any) -> dict[str, Any]:
    count = len(export_ids)
    data = {
        "sample_export_ids": [torch.tensor(export_id) for export_id in export_ids],
        "agentic_group_ids": [f"group-{export_id}" for export_id in export_ids],
        "response_lengths": [4] * count,
        "total_lengths": [6] * count,
        "loss_masks": [torch.ones(4, dtype=torch.int) for _ in range(count)],
        "advantages": [torch.full((4,), 0.5) for _ in range(count)],
        "returns": [torch.full((4,), 2.0) for _ in range(count)],
    }
    data.update(overrides)
    return data


def _train_args(tmp_path: Path, **overrides: Any) -> Namespace:
    args = {
        "dump_agentic_obs": str(tmp_path),
        "agentic_obs_run_id": "run_test",
        "agentic_obs_train_generation_id": "generation",
        "dump_agentic_obs_media": False,
        "dynamic_context_parallel": False,
        "context_parallel_size": 1,
        "n_samples_per_prompt": 1,
        "rollout_batch_size": 1,
        "advantage_estimator": "grpo",
        "agentic_custom_advantage_path": None,
        "reward_key": None,
    }
    args.update(overrides)
    return Namespace(**args)


def _emit(args, rollout_id, data, step_id=0, consumed_weight_version=None):
    with train_hooks.observe_train_step(args, rollout_id, step_id, consumed_weight_version=consumed_weight_version):
        train_hooks.capture_training_input(data)
        train_hooks.record_optimizer_result(successful=True)


def _read_train_samples(path):
    return [sample for record in read_jsonl(path) for sample in record["samples"]]


def test_train_record_stamps_consumed_weight_version_per_sample(tmp_path, fake_mpu):
    fake_mpu()
    args = _train_args(tmp_path)
    _emit(args, 3, _rollout_data([1, 2]), step_id=2, consumed_weight_version="7")
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert all(s["consumed_weight_version"] == "7" for s in samples)
    assert samples[0]["sample_export_id"] == "1"


def test_train_record_stamps_the_final_loss_mask_per_sample(tmp_path, fake_mpu):
    """The loss-side final objective mask reaches the train record.

    ``record_final_loss_masks`` pairs positionally with the input snapshot of
    the same micro-batch: OPSM zeroed the first sample entirely after the input
    mask was captured, so its record carries an empty (all-zero) final mask —
    evidence the pg-loss term trained on nothing — while the second keeps its
    tokens.
    """

    fake_mpu()
    args = _train_args(tmp_path)
    data = _rollout_data([1, 2])
    with train_hooks.observe_train_step(args, 3, 0, consumed_weight_version="7"):
        train_hooks.capture_training_input(data)
        train_hooks.record_final_loss_masks(
            [torch.zeros(4), torch.tensor([1.0, 1.0, 0.0, 0.0])],
            data["response_lengths"],
            micro_batch_index=0,
        )
        train_hooks.record_optimizer_result(successful=True)
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert samples[0]["final_loss_mask"] == {"ranges": []}  # all-zero: zero evidence, not absence
    assert samples[1]["final_loss_mask"] == {"ranges": [[0, 2, 1]]}


def test_final_loss_mask_degrades_to_unknown_on_length_mismatch(tmp_path, fake_mpu):
    # A final capture that disagrees with the input snapshot (here: a wrong
    # response length) is not provable: every sample reports null, never a
    # partial or guessed mask.
    fake_mpu()
    args = _train_args(tmp_path)
    data = _rollout_data([1, 2])
    with train_hooks.observe_train_step(args, 3, 0, consumed_weight_version="7"):
        train_hooks.capture_training_input(data)
        train_hooks.record_final_loss_masks(
            [torch.ones(4), torch.ones(2)],
            [4, 3],
            micro_batch_index=0,  # second length is wrong
        )
        train_hooks.record_optimizer_result(successful=True)
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert all(s["final_loss_mask"] is None for s in samples)


def test_final_loss_mask_absent_without_a_loss_side_capture(tmp_path, fake_mpu):
    # Runs whose loss path never recorded a final mask (score-centering, older
    # schemas) write null: the audit reads that as unknown, not as the input
    # mask.
    fake_mpu()
    args = _train_args(tmp_path)
    _emit(args, 3, _rollout_data([1]))
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert samples[0]["final_loss_mask"] is None


def test_final_loss_mask_unknown_under_context_parallelism(tmp_path, fake_mpu):
    # CP zig-zags each sample's response across ranks, so this rank's shard
    # cannot be reordered into response coordinates: the whole update degrades
    # to unknown instead of recording a scrambled mask.
    fake_mpu(cp_size=2)
    args = _train_args(tmp_path)
    data = _rollout_data([1])
    with train_hooks.observe_train_step(args, 3, 0, consumed_weight_version="7"):
        train_hooks.capture_training_input(data)
        train_hooks.record_final_loss_masks([torch.ones(4)], data["response_lengths"], micro_batch_index=0)
        train_hooks.record_optimizer_result(successful=True)
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert samples[0]["final_loss_mask"] is None


def test_final_loss_mask_ignores_a_replayed_micro_batch(tmp_path, fake_mpu):
    # Activation-checkpoint recompute replays the loss with the same
    # micro_batch_index; the first writer wins so the replay cannot append a
    # second copy for the same micro-batch.
    fake_mpu()
    args = _train_args(tmp_path)
    data = _rollout_data([1, 2])
    with train_hooks.observe_train_step(args, 3, 0, consumed_weight_version="7"):
        train_hooks.capture_training_input(data)
        train_hooks.record_final_loss_masks(
            [torch.zeros(4), torch.ones(4)], data["response_lengths"], micro_batch_index=0
        )
        train_hooks.record_final_loss_masks(
            [torch.ones(4), torch.ones(4)],
            data["response_lengths"],
            micro_batch_index=0,  # the recompute replay
        )
        train_hooks.record_optimizer_result(successful=True)
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert samples[0]["final_loss_mask"] == {"ranges": []}  # the first capture wins
    assert samples[1]["final_loss_mask"] == {"ranges": [[0, 4, 1]]}


def test_train_record_omits_version_when_not_provided(tmp_path, fake_mpu):
    # When omitted (default None) the field writes null explicitly: the offline
    # tool treats such samples as a known consumption with an unknown version.
    fake_mpu()
    args = _train_args(tmp_path)
    _emit(args, 3, _rollout_data([1]))
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert samples[0]["consumed_weight_version"] is None
