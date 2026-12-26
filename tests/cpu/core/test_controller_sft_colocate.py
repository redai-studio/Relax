# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise Controller's SFT colocate decision without starting Ray
services."""

import enum
import importlib.util
import sys
from argparse import Namespace
from unittest.mock import Mock

import pytest

import relax.core as core_pkg
from relax.core import controller as controller_mod
from relax.core import registry as registry_mod


@pytest.fixture(params=[False, True], ids=["stdlib-strenum", "fallback-strenum"])
def registry_roles(request, monkeypatch):
    if not request.param:
        return registry_mod.ROLES, registry_mod.ROLES_SFT_ONLY

    stdlib_strenum = getattr(enum, "StrEnum", None)
    spec = importlib.util.spec_from_file_location("_test_registry_roles_fallback", registry_mod.__file__)
    assert spec is not None and spec.loader is not None
    fallback_registry = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as mp:
        mp.delattr(enum, "StrEnum", raising=False)
        spec.loader.exec_module(fallback_registry)
    if stdlib_strenum is not None:
        assert not issubclass(fallback_registry.ROLES, stdlib_strenum)
    monkeypatch.setitem(sys.modules, "relax.core.registry", fallback_registry)
    monkeypatch.setattr(core_pkg, "registry", fallback_registry)
    monkeypatch.setattr(controller_mod, "ALGOS", fallback_registry.ALGOS)
    monkeypatch.setattr(controller_mod, "ROLES", fallback_registry.ROLES)
    monkeypatch.setattr(controller_mod, "process_role", fallback_registry.process_role)
    return fallback_registry.ROLES, fallback_registry.ROLES_SFT_ONLY


@pytest.mark.parametrize("with_rollout, expected_colocate", [(True, True), (False, False)])
def test_register_all_serve_sft_colocate_uses_optional_roles(
    monkeypatch, registry_roles, with_rollout, expected_colocate
):
    # Stop at resource validation, before placement groups/services are created.
    ROLES, ROLES_SFT_ONLY = registry_roles
    monkeypatch.setattr(controller_mod, "load_function", Mock(return_value=object))
    monkeypatch.setattr(controller_mod, "create_data_source_actor", Mock(return_value=object()))
    monkeypatch.setattr(controller_mod.relax_utils, "report_train_start", Mock())

    class ReachedResourceValidation(Exception):
        pass

    controller = controller_mod.Controller.__new__(controller_mod.Controller)
    controller.config = Namespace(
        loss_type="sft",
        advantage_estimator="grpo",
        debug_train_only=False,
        debug_rollout_only=False,
        use_opd=False,
        colocate=True,
        sft_predict_interval=1 if with_rollout else None,
        generation_task=None,
        resource={role: (1, 1) for role in (*ROLES_SFT_ONLY, ROLES.rollout)},
        data_source_path="test.data_source",
    )
    controller.runtime_env = None
    controller._health_manager = Mock()
    controller._maybe_resolve_num_rollout = Mock()
    controller._validate_gpu_resources = Mock(side_effect=ReachedResourceValidation)

    with pytest.raises(ReachedResourceValidation):
        controller.register_all_serve()

    roles, colocate, pg_roles = controller._validate_gpu_resources.call_args.args
    assert pg_roles == ["actor", "rollout", "genrm"]
    assert colocate is expected_colocate
    assert all(isinstance(role, (ROLES, ROLES_SFT_ONLY)) for role, *_ in roles)
    assert {str(role) for role, *_ in roles} == ({"sft", "actor", "rollout"} if with_rollout else {"sft", "actor"})
