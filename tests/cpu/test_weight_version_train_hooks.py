# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for consumed weight version stamping in train hooks."""

from __future__ import annotations

import pytest
import torch

from relax.utils.agentic_obs import train_hooks
from relax.utils.agentic_obs.config import resolve_agentic_obs_config
from relax.utils.agentic_obs.writers import close_observation_writers
from tests.utils.agentic_obs import helpers
from tests.utils.agentic_obs.helpers import read_jsonl


@pytest.fixture
def fake_mpu(monkeypatch):
    """Install the shared fake ``megatron.core`` so the emit path runs off-
    GPU."""

    def install(**kwargs):
        from tests.utils.agentic_obs.helpers import install_fake_mpu

        return install_fake_mpu(monkeypatch, **kwargs)

    from relax.utils.agentic_obs import train_hooks

    train_hooks.close_train_appenders()
    close_observation_writers()
    monkeypatch.setattr(train_hooks, "_UPDATE_SEQUENCES", {})
    yield install
    train_hooks.close_train_appenders()
    close_observation_writers()


def _emit(args, rollout_id, data, step_id=0, consumed_weight_version=None):
    with train_hooks.observe_train_step(args, rollout_id, step_id, consumed_weight_version=consumed_weight_version):
        train_hooks.capture_training_input(data)
        train_hooks.record_optimizer_result(successful=True)


def _read_train_samples(path):
    return [sample for record in read_jsonl(path) for sample in record["samples"]]


def test_train_record_stamps_consumed_weight_version_per_sample(tmp_path, fake_mpu):
    fake_mpu()
    args = helpers.train_args(tmp_path)
    _emit(args, 3, helpers.rollout_data([1, 2]), step_id=2, consumed_weight_version="7")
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
    args = helpers.train_args(tmp_path)
    data = helpers.rollout_data([1, 2])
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
    args = helpers.train_args(tmp_path)
    data = helpers.rollout_data([1, 2])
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
    args = helpers.train_args(tmp_path)
    _emit(args, 3, helpers.rollout_data([1]))
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert samples[0]["final_loss_mask"] is None


def test_final_loss_mask_unknown_under_context_parallelism(tmp_path, fake_mpu):
    # CP zig-zags each sample's response across ranks, so this rank's shard
    # cannot be reordered into response coordinates: the whole update degrades
    # to unknown instead of recording a scrambled mask.
    fake_mpu(cp_size=2)
    args = helpers.train_args(tmp_path)
    data = helpers.rollout_data([1])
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
    args = helpers.train_args(tmp_path)
    data = helpers.rollout_data([1, 2])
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


def test_final_loss_mask_skipped_when_the_update_is_metadata_only(tmp_path, fake_mpu, monkeypatch):
    # Four tensor writes already in flight exhaust the reservation semaphore:
    # the update degrades to metadata-only and `_capture` keeps identities only.
    # The final-mask hook must follow the same admission rule — no cat, no
    # pinned copy, nothing retained — and the train record carries no final
    # mask, exactly the degraded mode the input capture produces.
    import threading

    fake_mpu()
    exhausted = threading.BoundedSemaphore(4)
    for _ in range(4):
        exhausted.acquire()
    monkeypatch.setattr(train_hooks, "_PENDING", exhausted)
    args = helpers.train_args(tmp_path)
    data = helpers.rollout_data([1, 2])
    with train_hooks.observe_train_step(args, 3, 0, consumed_weight_version="7"):
        assert not train_hooks._CURRENT.get().reserved
        train_hooks.capture_training_input(data)  # identities only, no snapshot
        train_hooks.record_final_loss_masks(
            [torch.ones(4), torch.ones(4)], data["response_lengths"], micro_batch_index=0
        )
        # Nothing retained for the un-admitted update.
        assert train_hooks._CURRENT.get().final_snapshots == []
        train_hooks.record_optimizer_result(successful=True)
    train_hooks.close_train_appenders()
    close_observation_writers()
    # A metadata-only update lands in the overflow shard, with null final masks.
    config = resolve_agentic_obs_config(args)
    overflow_path = config.train_scalar_path(3, 0).with_name(f"overflow_{config.train_scalar_path(3, 0).name}")
    samples = _read_train_samples(overflow_path)
    assert all(s["final_loss_mask"] is None for s in samples)


def test_final_loss_mask_bytes_count_toward_the_update_budget(tmp_path, fake_mpu, monkeypatch):
    # A retained final snapshot is a float32 flat copy, so its bytes join
    # state.size_bytes — the same counter `_capture` charges and the executor
    # bills — and a capture that would push the update past the byte cap
    # degrades to unknown instead of growing unbounded.
    fake_mpu()
    args = helpers.train_args(tmp_path)
    data = helpers.rollout_data([1, 2])
    with train_hooks.observe_train_step(args, 3, 0, consumed_weight_version="7"):
        state = train_hooks._CURRENT.get()
        train_hooks.capture_training_input(data)
        before = state.size_bytes
        train_hooks.record_final_loss_masks(
            [torch.ones(4), torch.ones(4)], data["response_lengths"], micro_batch_index=0
        )
        assert state.size_bytes == before + 8 * 4  # two flat float32 masks of 4 tokens
    train_hooks.close_train_appenders()
    close_observation_writers()

    # A budget-exceeding capture degrades the whole update's final evidence to
    # unknown instead of retaining the oversized tensors. The cap is sized so
    # the input capture passes (7 scalars-and-mask values * 4 bytes) while the
    # final mask (4 float32 tokens) pushes past it; the executor's own cap is
    # 8x this value, so the write still lands. The degradation is asserted by
    # its observable resources — nothing retained, null on disk — not by the
    # private flag's representation.
    fake_mpu()
    monkeypatch.setattr(train_hooks, "_MAX_UPDATE_BYTES", 40)
    args = helpers.train_args(tmp_path)
    data = helpers.rollout_data([1])
    with train_hooks.observe_train_step(args, 5, 0, consumed_weight_version="7"):
        state = train_hooks._CURRENT.get()
        train_hooks.capture_training_input(data)
        train_hooks.record_final_loss_masks([torch.ones(4)], data["response_lengths"], micro_batch_index=0)
        assert state.final_snapshots == []
        train_hooks.record_optimizer_result(successful=True)
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(5, 0))
    assert samples[0]["final_loss_mask"] is None


def test_train_record_omits_version_when_not_provided(tmp_path, fake_mpu):
    # When omitted (default None) the field writes null explicitly: the offline
    # tool treats such samples as a known consumption with an unknown version.
    fake_mpu()
    args = helpers.train_args(tmp_path)
    _emit(args, 3, helpers.rollout_data([1]))
    train_hooks.close_train_appenders()
    close_observation_writers()
    samples = _read_train_samples(resolve_agentic_obs_config(args).train_scalar_path(3, 0))
    assert samples[0]["consumed_weight_version"] is None
