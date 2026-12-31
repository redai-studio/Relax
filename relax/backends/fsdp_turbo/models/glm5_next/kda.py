# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""NPU KDA dispatch bridge for GLM-5.3-Flash on FSDPTurbo."""

import importlib
import importlib.machinery
import importlib.util
import sys
import types
from collections.abc import Callable
from typing import Any

import torch

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_RELAX_KDA_BACKEND_ATTR = "_relax_glm5_kda_backend"
_RELAX_KDA_IMPL_ATTR = "_relax_glm5_kda_impl"
_RELAX_KDA_PREFER_ATTR = "_relax_glm5_kda_prefer_ascendc"
_MISSING = object()


def _is_missing_ascendc_module(exc: ModuleNotFoundError) -> bool:
    missing = exc.name
    return (
        missing == "fla_npu"
        or (missing is not None and missing.startswith("fla_npu."))
        or missing in ("fsdp_turbo.ops.npu.chunk_kda_ascendc", "fsdp_turbo.ops.kda.chunk_kda_ascendc")
    )


def _restore_modules(
    inserted: dict[str, types.ModuleType | None],
    inserted_attrs: list[tuple[types.ModuleType, str, Any]] | None = None,
) -> None:
    if inserted_attrs:
        for parent, attr_name, previous_attr in reversed(inserted_attrs):
            if previous_attr is _MISSING:
                try:
                    delattr(parent, attr_name)
                except AttributeError:
                    pass
            else:
                setattr(parent, attr_name, previous_attr)
    for module_name, previous in inserted.items():
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous


def _ensure_triton_ascend_kernels_alias() -> tuple[
    dict[str, types.ModuleType | None], list[tuple[types.ModuleType, str, Any]]
]:
    """Alias ``triton_ascend_kernels.attention.fla.kda.*`` to
    ``fla.ops.kda.*``.

    The 910C Torch 2.13 image ships ``fla`` and ``fla_npu`` without the legacy
    ``triton_ascend_kernels`` package name, causing FSDPTurbo's default import
    to fall back to eager CPU KDA. Assign valid ``ModuleSpec`` objects so
    subsequent ``importlib.util.find_spec`` calls remain safe and idempotent.
    Remove this alias once all supported FSDPTurbo ``ops.npu.chunk_kda`` builds
    import ``fla.ops.kda.*`` directly instead of ``triton_ascend_kernels.*``.
    """
    existing = sys.modules.get("triton_ascend_kernels")
    if existing is not None:
        return {}, []
    if importlib.util.find_spec("triton_ascend_kernels") is not None:
        return {}, []

    fla_kda_chunk = importlib.import_module("fla.ops.kda.chunk")
    fla_kda_gate = importlib.import_module("fla.ops.kda.gate")
    fla_kda_wy = importlib.import_module("fla.ops.kda.wy_fast")
    fla_ops_utils = importlib.import_module("fla.ops.utils")

    inserted: dict[str, types.ModuleType | None] = {}
    inserted_attrs: list[tuple[types.ModuleType, str, Any]] = []

    def _bind_parent_attr(module_name: str, module: types.ModuleType) -> None:
        if "." not in module_name:
            return
        parent_name, child_name = module_name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None and not hasattr(parent, child_name):
            inserted_attrs.append((parent, child_name, _MISSING))
            setattr(parent, child_name, module)

    try:
        for module_name in (
            "triton_ascend_kernels",
            "triton_ascend_kernels.attention",
            "triton_ascend_kernels.attention.fla",
            "triton_ascend_kernels.attention.fla.kda",
        ):
            if module_name not in sys.modules:
                pkg = types.ModuleType(module_name)
                pkg.__path__ = []
                pkg.__spec__ = importlib.machinery.ModuleSpec(module_name, loader=None, is_package=True)
                inserted[module_name] = None
                sys.modules[module_name] = pkg
            _bind_parent_attr(module_name, sys.modules[module_name])
        bindings = {
            "triton_ascend_kernels.attention.fla.kda.chunk": fla_kda_chunk,
            "triton_ascend_kernels.attention.fla.kda.gate": fla_kda_gate,
            "triton_ascend_kernels.attention.fla.kda.wy_fast": fla_kda_wy,
            "triton_ascend_kernels.attention.fla.kda.cumsum_kda": fla_ops_utils,
        }
        for module_name, target in bindings.items():
            if module_name not in sys.modules:
                inserted[module_name] = None
                sys.modules[module_name] = target
            _bind_parent_attr(module_name, sys.modules[module_name])
    except Exception:
        _restore_modules(inserted, inserted_attrs)
        raise
    return inserted, inserted_attrs


def _make_kda_wrapper(impl: Callable[..., Any], *, map_skip_recompute: bool) -> Callable[..., Any]:
    def _kda_wrapper(*args: Any, **kwargs: Any) -> Any:
        skip_recompute = kwargs.pop("skip_recompute", None)
        if map_skip_recompute:
            if skip_recompute is not None and "disable_recompute" not in kwargs:
                kwargs["disable_recompute"] = bool(skip_recompute)
        else:
            kwargs.setdefault("disable_recompute", False)
        if kwargs.get("A_log") is not None and kwargs["A_log"].dtype != torch.float32:
            kwargs["A_log"] = kwargs["A_log"].float()
        if kwargs.get("dt_bias") is not None and kwargs["dt_bias"].dtype != torch.float32:
            kwargs["dt_bias"] = kwargs["dt_bias"].float()
        return impl(*args, **kwargs)

    return _kda_wrapper


def _has_new_kda_layout() -> bool:
    if sys.modules.get("fsdp_turbo.ops.npu.chunk_kda") is not None:
        return False
    if sys.modules.get("fsdp_turbo.ops.kda.chunk_kda") is not None:
        return True
    try:
        return importlib.util.find_spec("fsdp_turbo.ops.kda.chunk_kda") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _sync_registry_kda_backend(ft_registry: Any, reg_backend: str, wrapper: Callable[..., Any]) -> None:
    """Register ``wrapper`` under ``reg_backend`` and ensure dispatch resolves
    to it."""
    if reg_backend == "triton":
        # Remove any higher-priority NPU ascendc entry so default BACKEND_PRIORITY
        # dispatch does not shadow triton on FSDPTurbo builds whose OpsConfig does
        # not yet expose a per-op chunk_kda selector.
        backend_reg = getattr(ft_registry, "_BACKEND_REGISTRY", None)
        if isinstance(backend_reg, dict):
            ascendc_impls = backend_reg.get("chunk_kda", {}).get("ascendc")
            if isinstance(ascendc_impls, dict):
                ascendc_impls.pop("npu", None)
    ft_registry.register_op("chunk_kda", reg_backend, devices=("npu",))(wrapper)

    # Also pin OpsConfig.chunk_kda when supported by the installed FSDPTurbo build,
    # preserving all other configured operator selections.
    get_cfg = getattr(ft_registry, "get_ops_backend_config", None)
    set_cfg = getattr(ft_registry, "set_ops_backend_config", None)
    if callable(get_cfg) and callable(set_cfg):
        try:
            ops_cfg_cls = importlib.import_module("fsdp_turbo.ops.config").OpsConfig
        except (ImportError, AttributeError):
            ops_cfg_cls = None
        if ops_cfg_cls is not None:
            from dataclasses import fields, is_dataclass, replace

            ops = get_cfg()
            if ops is None:
                ops = ops_cfg_cls()
            if is_dataclass(ops) and any(f.name == "chunk_kda" for f in fields(ops)):
                set_cfg(replace(ops, chunk_kda=reg_backend))


def _new_layout_is_active(ft_registry: Any, installed_backend: str, installed_impl: Any) -> bool:
    reg_backend = "ascendc" if installed_backend == "ascendc" else "triton"
    backend_reg = getattr(ft_registry, "_BACKEND_REGISTRY", None)
    if isinstance(backend_reg, dict):
        if backend_reg.get("chunk_kda", {}).get(reg_backend, {}).get("npu") is not installed_impl:
            return False
        if reg_backend == "triton" and "npu" in backend_reg.get("chunk_kda", {}).get("ascendc", {}):
            return False
    return installed_impl is not None


def ensure_glm5_kda_backend(*, prefer_ascendc: bool = True) -> str:
    """Bridge FSDPTurbo's NPU KDA dispatch to the image's FLA/AscendC kernels.

    Idempotent across repeated calls in the same process. Supports both the
    newer ``fsdp_turbo.ops.kda`` + ``fsdp_turbo.ops.registry`` layout and the
    legacy ``fsdp_turbo.ops.npu.chunk_kda`` module attribute layout. Falls back
    from AscendC to FLA Triton only when optional AscendC modules (``fla_npu``
    / ``chunk_kda_ascendc``) are absent (``ModuleNotFoundError``); extension
    ABI ``ImportError`` or unexpected initialization failures propagate instead
    of silently degrading.
    """
    prefer_ascendc = bool(prefer_ascendc)
    if _has_new_kda_layout():
        existing_kda = sys.modules.get("fsdp_turbo.ops.kda.chunk_kda")
        existing_registry = sys.modules.get("fsdp_turbo.ops.registry")
        if existing_kda is not None and existing_registry is not None:
            installed_backend = getattr(existing_kda, _RELAX_KDA_BACKEND_ATTR, None)
            installed_impl = getattr(existing_kda, _RELAX_KDA_IMPL_ATTR, None)
            installed_prefer = getattr(existing_kda, _RELAX_KDA_PREFER_ATTR, None)
            if (
                installed_backend in {"ascendc", "fla_triton_ascend"}
                and installed_prefer is prefer_ascendc
                and _new_layout_is_active(existing_registry, installed_backend, installed_impl)
            ):
                return installed_backend

        inserted, inserted_attrs = _ensure_triton_ascend_kernels_alias()
        try:
            ft_kda = importlib.import_module("fsdp_turbo.ops.kda.chunk_kda")
            ft_registry = importlib.import_module("fsdp_turbo.ops.registry")
            if prefer_ascendc:
                try:
                    importlib.import_module("fla_npu")
                    chunk_kda_ascendc = importlib.import_module(
                        "fsdp_turbo.ops.kda.chunk_kda_ascendc"
                    ).chunk_kda_ascendc
                except ModuleNotFoundError as exc:
                    if not _is_missing_ascendc_module(exc):
                        raise
                    logger.warning(
                        f"[glm5_next] AscendC chunk_kda unavailable ({exc}); falling back to FLA Triton KDA"
                    )
                else:
                    wrapper = _make_kda_wrapper(chunk_kda_ascendc, map_skip_recompute=True)
                    _sync_registry_kda_backend(ft_registry, "ascendc", wrapper)
                    setattr(ft_kda, _RELAX_KDA_BACKEND_ATTR, "ascendc")
                    setattr(ft_kda, _RELAX_KDA_IMPL_ATTR, wrapper)
                    setattr(ft_kda, _RELAX_KDA_PREFER_ATTR, prefer_ascendc)
                    return "ascendc"

            fla_chunk_kda = importlib.import_module("fla.ops.kda").chunk_kda
            wrapper = _make_kda_wrapper(fla_chunk_kda, map_skip_recompute=False)
            _sync_registry_kda_backend(ft_registry, "triton", wrapper)
            setattr(ft_kda, _RELAX_KDA_BACKEND_ATTR, "fla_triton_ascend")
            setattr(ft_kda, _RELAX_KDA_IMPL_ATTR, wrapper)
            setattr(ft_kda, _RELAX_KDA_PREFER_ATTR, prefer_ascendc)
            return "fla_triton_ascend"
        except Exception:
            _restore_modules(inserted, inserted_attrs)
            raise

    existing_kda = sys.modules.get("fsdp_turbo.ops.npu.chunk_kda")
    if existing_kda is not None:
        installed_backend = getattr(existing_kda, _RELAX_KDA_BACKEND_ATTR, None)
        installed_impl = getattr(existing_kda, _RELAX_KDA_IMPL_ATTR, None)
        installed_prefer = getattr(existing_kda, _RELAX_KDA_PREFER_ATTR, None)
        if (
            installed_backend in {"ascendc", "fla_triton_ascend"}
            and installed_prefer is prefer_ascendc
            and installed_impl is getattr(existing_kda, "_chunk_kda_impl", None)
        ):
            return installed_backend

    inserted, inserted_attrs = _ensure_triton_ascend_kernels_alias()
    try:
        ft_npu_kda = importlib.import_module("fsdp_turbo.ops.npu.chunk_kda")

        if prefer_ascendc:
            try:
                importlib.import_module("fla_npu")
                chunk_kda_ascendc = importlib.import_module("fsdp_turbo.ops.npu.chunk_kda_ascendc").chunk_kda_ascendc
            except ModuleNotFoundError as exc:
                if not _is_missing_ascendc_module(exc):
                    raise
                logger.warning(f"[glm5_next] AscendC chunk_kda unavailable ({exc}); falling back to FLA Triton KDA")
            else:
                wrapper = _make_kda_wrapper(chunk_kda_ascendc, map_skip_recompute=True)
                ft_npu_kda._chunk_kda_impl = wrapper
                ft_npu_kda._CHUNK_KDA_BACKEND = "ascendc"
                setattr(ft_npu_kda, _RELAX_KDA_BACKEND_ATTR, "ascendc")
                setattr(ft_npu_kda, _RELAX_KDA_IMPL_ATTR, wrapper)
                setattr(ft_npu_kda, _RELAX_KDA_PREFER_ATTR, prefer_ascendc)
                return "ascendc"

        fla_chunk_kda = importlib.import_module("fla.ops.kda").chunk_kda
        wrapper = _make_kda_wrapper(fla_chunk_kda, map_skip_recompute=False)
        ft_npu_kda._chunk_kda_impl = wrapper
        ft_npu_kda._CHUNK_KDA_BACKEND = "fla_triton_ascend"
        setattr(ft_npu_kda, _RELAX_KDA_BACKEND_ATTR, "fla_triton_ascend")
        setattr(ft_npu_kda, _RELAX_KDA_IMPL_ATTR, wrapper)
        setattr(ft_npu_kda, _RELAX_KDA_PREFER_ATTR, prefer_ascendc)
        return "fla_triton_ascend"
    except Exception:
        _restore_modules(inserted, inserted_attrs)
        raise
