# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Isolated Controller and train.py loaders for tests that do not require
backend components."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


_MISSING = object()
_ROOT = Path(__file__).resolve().parents[3]
_IDENTITY_SAMPLER_MODULE = "relax.utils.data.identity_window_sampler"
_REGISTRY_COMPONENTS = {
    "relax.components.actor": "Actor",
    "relax.components.actor_fwd": "ActorFwd",
    "relax.components.advantages": "Advantages",
    "relax.components.critic": "Critic",
    "relax.components.rollout": "Rollout",
    "relax.components.sft": "SFT",
}
_DCS_SERVICE_MODULES = (
    "relax.distributed.checkpoint_service",
    "relax.distributed.checkpoint_service.coordinator",
    "relax.distributed.checkpoint_service.coordinator.service",
)


def _needs_identity_sampler_stub() -> bool:
    if _IDENTITY_SAMPLER_MODULE in sys.modules:
        return False
    try:
        import transfer_queue
    except ImportError:
        return False
    return not hasattr(transfer_queue, "StreamingTokenBudgetSampler")


def _restore_parent_attr(parent_name: str, attr_name: str, parent_existed: bool, had_attr: bool, orig_attr) -> None:
    parent = sys.modules.get(parent_name)
    if parent is None:
        return
    if parent_existed and had_attr:
        setattr(parent, attr_name, orig_attr)
    elif hasattr(parent, attr_name):
        delattr(parent, attr_name)


def load_controller_with_stubbed_dependencies(module_name: str):
    """Load Controller without optional backend component imports."""
    stub_identity_sampler = _needs_identity_sampler_stub()
    saved_modules = {
        name: sys.modules.get(name, _MISSING)
        for name in [*_REGISTRY_COMPONENTS, *_DCS_SERVICE_MODULES, "relax.core.registry"]
    }
    if stub_identity_sampler:
        saved_modules[_IDENTITY_SAMPLER_MODULE] = sys.modules.get(_IDENTITY_SAMPLER_MODULE, _MISSING)

    core_module = sys.modules.get("relax.core")
    core_existed = core_module is not None
    registry_attr_was_set = core_existed and hasattr(core_module, "registry")
    original_registry_attr = getattr(core_module, "registry", None) if registry_attr_was_set else None

    distributed_module = sys.modules.get("relax.distributed")
    distributed_existed = distributed_module is not None
    checkpoint_service_attr_was_set = distributed_existed and hasattr(distributed_module, "checkpoint_service")
    original_checkpoint_service_attr = (
        getattr(distributed_module, "checkpoint_service", None) if checkpoint_service_attr_was_set else None
    )

    components_module = sys.modules.get("relax.components")
    components_existed = components_module is not None
    saved_component_attrs = {}
    for component_module_name in _REGISTRY_COMPONENTS:
        attr_name = component_module_name.rsplit(".", 1)[1]
        had_attr = components_existed and hasattr(components_module, attr_name)
        saved_component_attrs[attr_name] = (
            had_attr,
            getattr(components_module, attr_name, None) if had_attr else None,
        )

    data_module = sys.modules.get("relax.utils.data")
    data_existed = data_module is not None
    identity_sampler_attr_was_set = data_existed and hasattr(data_module, "identity_window_sampler")
    original_identity_sampler_attr = (
        getattr(data_module, "identity_window_sampler", None) if identity_sampler_attr_was_set else None
    )

    try:
        for component_module_name, class_name in _REGISTRY_COMPONENTS.items():
            module = ModuleType(component_module_name)
            setattr(module, class_name, type(class_name, (), {}))
            sys.modules[component_module_name] = module
        checkpoint_service_module = ModuleType("relax.distributed.checkpoint_service")
        checkpoint_service_module.__path__ = []
        coordinator_module = ModuleType("relax.distributed.checkpoint_service.coordinator")
        coordinator_module.__path__ = []
        dcs_service_module = ModuleType("relax.distributed.checkpoint_service.coordinator.service")
        dcs_service_module.create_dcs_deployment = lambda *_args, **_kwargs: None
        checkpoint_service_module.coordinator = coordinator_module
        coordinator_module.service = dcs_service_module
        sys.modules["relax.distributed.checkpoint_service"] = checkpoint_service_module
        sys.modules["relax.distributed.checkpoint_service.coordinator"] = coordinator_module
        sys.modules["relax.distributed.checkpoint_service.coordinator.service"] = dcs_service_module
        if distributed_module is not None:
            distributed_module.checkpoint_service = checkpoint_service_module
        if stub_identity_sampler:
            identity_sampler_module = ModuleType(_IDENTITY_SAMPLER_MODULE)
            identity_sampler_module.IdentityWindowSampler = type("IdentityWindowSampler", (), {})
            sys.modules[_IDENTITY_SAMPLER_MODULE] = identity_sampler_module
            if data_module is not None:
                data_module.identity_window_sampler = identity_sampler_module
        sys.modules.pop("relax.core.registry", None)
        if core_module is not None and registry_attr_was_set:
            delattr(core_module, "registry")

        controller_path = _ROOT / "relax" / "core" / "controller.py"
        spec = importlib.util.spec_from_file_location(module_name, controller_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(module_name, None)
        for name, original_module in saved_modules.items():
            if original_module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original_module
        _restore_parent_attr("relax.core", "registry", core_existed, registry_attr_was_set, original_registry_attr)
        _restore_parent_attr(
            "relax.distributed",
            "checkpoint_service",
            distributed_existed,
            checkpoint_service_attr_was_set,
            original_checkpoint_service_attr,
        )
        for attr_name, (had_attr, original_attr) in saved_component_attrs.items():
            _restore_parent_attr("relax.components", attr_name, components_existed, had_attr, original_attr)
        if stub_identity_sampler:
            _restore_parent_attr(
                "relax.utils.data",
                "identity_window_sampler",
                data_existed,
                identity_sampler_attr_was_set,
                original_identity_sampler_attr,
            )


def load_train_with_stubbed_dependencies(module_name: str):
    """Load relax/entrypoints/train.py with isolated Controller and optional CLI deps."""
    controller_mod = load_controller_with_stubbed_dependencies(f"{module_name}_controller")
    saved_ctrl = sys.modules.get("relax.core.controller", _MISSING)
    saved_args = sys.modules.get("relax.utils.arguments", _MISSING)

    core_module = sys.modules.get("relax.core")
    core_existed = core_module is not None
    had_ctrl_attr = core_existed and hasattr(core_module, "controller")
    orig_ctrl_attr = getattr(core_module, "controller", None) if had_ctrl_attr else None

    utils_module = sys.modules.get("relax.utils")
    utils_existed = utils_module is not None
    had_args_attr = utils_existed and hasattr(utils_module, "arguments")
    orig_args_attr = getattr(utils_module, "arguments", None) if had_args_attr else None

    try:
        sys.modules["relax.core.controller"] = controller_mod
        if core_module is not None:
            core_module.controller = controller_mod
        if saved_args is _MISSING:
            args_stub = ModuleType("relax.utils.arguments")
            args_stub.parse_args = lambda: None
            sys.modules["relax.utils.arguments"] = args_stub
            if utils_module is not None:
                utils_module.arguments = args_stub
        train_path = _ROOT / "relax" / "entrypoints" / "train.py"
        spec = importlib.util.spec_from_file_location(module_name, train_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(module_name, None)
        if saved_ctrl is _MISSING:
            sys.modules.pop("relax.core.controller", None)
        else:
            sys.modules["relax.core.controller"] = saved_ctrl
        if saved_args is _MISSING:
            sys.modules.pop("relax.utils.arguments", None)
        else:
            sys.modules["relax.utils.arguments"] = saved_args
        _restore_parent_attr("relax.core", "controller", core_existed, had_ctrl_attr, orig_ctrl_attr)
        _restore_parent_attr("relax.utils", "arguments", utils_existed, had_args_attr, orig_args_attr)
