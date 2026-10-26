# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optional role registration helpers."""

import sys
from argparse import Namespace
from types import ModuleType

import pytest

from relax.core.optional_roles import is_draft_only, register_draft


@pytest.mark.parametrize(
    ("resource", "expected"),
    [
        (None, False),
        ({}, False),
        (["draft"], False),
        ({"actor": [1, 8]}, False),
        ({"draft": [1, 8]}, True),
        ({"actor": [1, 8], "draft": [1, 8]}, False),
    ],
)
def test_is_draft_only_uses_resource_keys(resource, expected):
    assert is_draft_only(Namespace(resource=resource)) is expected


def test_register_draft_skips_duplicate_registration():
    algo = {"draft": object()}
    config = Namespace(resource={"draft": [1, 8]}, draft_backend_factory_path="backend.create")
    assert register_draft(config, algo) == []
    assert list(algo) == ["draft"]


def test_register_draft_adds_auxiliary_role(monkeypatch):
    component = ModuleType("relax.components.draft")
    component.Draft = object()
    monkeypatch.setitem(sys.modules, component.__name__, component)
    config = Namespace(resource={"actor": [1, 8], "draft": [1, 8]}, draft_backend_factory_path="backend.create")
    algo = {}
    assert register_draft(config, algo) == ["draft"]
    assert algo == {"draft": component.Draft}


def test_register_sft_rollout_adds_rollout_when_enabled():
    from relax.core.optional_roles import register_sft_rollout

    try:
        from relax.components.rollout import Rollout
        from relax.core.registry import ROLES
    except (ImportError, AssertionError) as exc:
        pytest.skip(f"relax.components.rollout unavailable: {exc}")

    config = Namespace(loss_type="sft", sft_predict_interval=10)
    algo: dict = {}

    extras = register_sft_rollout(config, algo)

    assert extras == [ROLES.rollout]
    assert algo[ROLES.rollout] is Rollout


def test_register_sft_rollout_noop_without_flag():
    from relax.core.optional_roles import register_sft_rollout

    config = Namespace(loss_type="sft", sft_predict_interval=None)
    algo: dict = {}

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
