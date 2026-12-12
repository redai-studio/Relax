# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for consumed weight version stamping in train hooks."""

from __future__ import annotations

import pytest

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
