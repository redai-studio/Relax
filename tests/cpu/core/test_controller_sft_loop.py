# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""controller.py training_loop guard for rollout-absent (SFT-only) mode."""

from relax.core.controller import _needs_rollout_manager_setup
from relax.core.registry import ROLES


def test_needs_rollout_manager_setup_false_for_sft_serve_dict():
    """ROLES_SFT_ONLY = {sft, actor}; serve_dict has no 'rollout' entry."""
    sft_serve_dict = {ROLES.sft: object(), ROLES.actor: object()}
    assert _needs_rollout_manager_setup(sft_serve_dict) is False


def test_needs_rollout_manager_setup_true_for_rl_serve_dict():
    rl_serve_dict = {
        ROLES.rollout: object(),
        ROLES.actor: object(),
        ROLES.advantages: object(),
    }
    assert _needs_rollout_manager_setup(rl_serve_dict) is True
