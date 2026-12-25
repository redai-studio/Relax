# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise Controller's SFT colocate decision without starting Ray
services."""

import builtins
import importlib.util
from argparse import Namespace
from unittest.mock import Mock

import pytest

from relax.core import controller as controller_mod
from relax.core import registry as registry_mod


@pytest.fixture(params=[False, True], ids=["stdlib-strenum", "fallback-strenum"])
def registry_roles(request, monkeypatch):
    if not request.param:
        return registry_mod.ROLES, registry_mod.ROLES_SFT_ONLY

    real_import = builtins.__import__

    def import_enum(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "enum" and "StrEnum" in fromlist:
            raise ImportError("Exercise the pre-Python-3.11 fallback")
        return real_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as ctx:
        ctx.setattr(builtins, "__import__", import_enum)
        spec = importlib.util.spec_from_file_location("_test_registry_roles_fallback", registry_mod.__file__)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.ROLES, module.ROLES_SFT_ONLY


@pytest.mark.parametrize("with_rollout, expected_colocate", [(True, True), (False, False)])
def test_register_all_serve_sft_colocate_uses_optional_roles(
    monkeypatch, registry_roles, with_rollout, expected_colocate
):
    # Stop at resource validation, before placement groups/services are created.
    ROLES, ROLES_SFT_ONLY = registry_roles
    algo = {role: object() for role in [*ROLES_SFT_ONLY, ROLES.rollout]}
    resolve_algorithm = Mock(return_value=algo)
    actor_rollout_pg_roles = Mock(return_value=["actor", "rollout"])
    monkeypatch.setattr(registry_mod, "resolve_algorithm", resolve_algorithm)
    monkeypatch.setattr(controller_mod, "validate_ppo_config", Mock())
    monkeypatch.setattr(controller_mod, "maybe_start_managed_opd_teacher", Mock(return_value=(None, None)))
    monkeypatch.setattr(controller_mod, "resolve_sft_algo_key", Mock(return_value="sft"))
    monkeypatch.setattr(controller_mod, "ALGOS", {"sft": algo})
    monkeypatch.setattr(controller_mod, "process_role", Mock(return_value=ROLES_SFT_ONLY))
    monkeypatch.setattr(controller_mod, "validate_sft_resource", Mock())
    monkeypatch.setattr(
        controller_mod, "register_extra_roles", Mock(return_value=[ROLES.rollout] if with_rollout else [])
    )
    monkeypatch.setattr(controller_mod, "load_function", Mock(return_value=object))
    monkeypatch.setattr(controller_mod, "create_data_source_actor", Mock(return_value=object()))
    monkeypatch.setattr(controller_mod, "logger", Mock())
    monkeypatch.setattr(controller_mod, "relax_utils", Mock())
    monkeypatch.setattr(controller_mod, "_build_train_start_config", Mock(return_value={}))
    monkeypatch.setattr(controller_mod, "_actor_rollout_pg_roles", actor_rollout_pg_roles)

    class ReachedResourceValidation(Exception):
        pass

    controller = controller_mod.Controller.__new__(controller_mod.Controller)
    controller.config = Namespace(
        colocate=True,
        resource={role: (1, 1) for role in algo},
        data_source_path="test.data_source",
    )
    controller.runtime_env = None
    controller._health_manager = Mock()
    controller._maybe_resolve_num_rollout = Mock()
    controller._validate_gpu_resources = Mock(side_effect=ReachedResourceValidation)

    with pytest.raises(ReachedResourceValidation):
        controller.register_all_serve()

    roles, colocate, pg_roles = controller._validate_gpu_resources.call_args.args
    resolve_algorithm.assert_called_once_with(controller.config)
    actor_rollout_pg_roles.assert_called_once_with(controller.config)
    assert pg_roles == ["actor", "rollout"]
    assert colocate is expected_colocate
    assert {str(role) for role, *_ in roles} == ({"sft", "actor", "rollout"} if with_rollout else {"sft", "actor"})
