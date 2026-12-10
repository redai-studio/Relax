# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optional role registration helpers."""

from argparse import Namespace

import pytest


def test_register_sft_rollout_adds_rollout_when_enabled():
    from relax.core.optional_roles import register_sft_rollout

    try:
        from relax.components.inference_gateway import InferenceGatewayService
        from relax.core.registry import ROLES
    except (ImportError, AssertionError) as exc:
        pytest.skip(f"relax.components.rollout unavailable: {exc}")

    config = Namespace(loss_type="sft", sft_predict_interval=10)
    algo: dict = {}

    extras = register_sft_rollout(config, algo)

    assert extras == [ROLES.rollout]
    assert algo[ROLES.rollout] is InferenceGatewayService


def test_register_sft_rollout_noop_without_flag():
    from relax.core.optional_roles import register_genrm, register_sft_rollout

    config = Namespace(loss_type="sft", sft_predict_interval=None, _genrm_instances_resolved={"judge": {}})
    algo: dict = {}

    assert register_genrm(config, algo) == []
    assert register_sft_rollout(config, algo) == []
    assert algo == {}


@pytest.mark.parametrize("loss_type", ["policy_loss", "dpo", "rm"])
def test_register_sft_rollout_noop_for_non_sft_algorithms(loss_type):
    """Only ordinary SFT supports the generation prediction hook."""
    from relax.core.optional_roles import register_sft_rollout

    config = Namespace(loss_type=loss_type, sft_predict_interval=10)
    algo: dict = {}

    assert register_sft_rollout(config, algo) == []
    assert algo == {}
