# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""NPU KDA dispatch bridge for GLM-5.3-Flash on FSDPTurbo."""

import importlib
import importlib.machinery
import importlib.metadata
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
_FLA_NPU_DIST_NAMES = (
    "flash-linear-attention-npu-a3",
    "flash-linear-attention-npu-a2",
    "flash-linear-attention-npu",
)
# Upstream flashserve/flash-linear-attention-npu fixed Ascend 910B/910C (a2a3)
# ChunkKdaFwdPrepare numerical explosion (PR #1212) and missing PIPE_V barrier
# between WholeReduceMax reductions (PR #1415 / Issue #1410) in v26.10.0.post1
# and v26.11.0.
_MIN_FIXED_FLA_NPU_VERSION = "26.10.0.post1"


def _is_missing_ascendc_module(exc: ModuleNotFoundError) -> bool:
    missing = exc.name
    return (
        missing == "fla_npu"
        or (missing is not None and missing.startswith("fla_npu."))
        or missing in {"fsdp_turbo.ops.npu.chunk_kda_ascendc", "fsdp_turbo.ops.kda.chunk_kda_ascendc"}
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


def _installed_fla_npu_version() -> str | None:
    for dist_name in _FLA_NPU_DIST_NAMES:
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    fla_npu_mod = sys.modules.get("fla_npu")
    version = getattr(fla_npu_mod, "__version__", None)
    return str(version) if isinstance(version, str) and version else None


def _fla_npu_requires_a2a3_external_qk_l2norm() -> tuple[bool, str | None]:
    """Return whether installed ``fla_npu`` lacks the a2a3 KDA Prepare fixes."""
    version_str = _installed_fla_npu_version()
    if not version_str:
        return True, None
    try:
        from packaging.version import Version

        return Version(version_str) < Version(_MIN_FIXED_FLA_NPU_VERSION), version_str
    except Exception:
        return True, version_str


def _l2norm_fp32(tensor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    tensor_fp32 = tensor.float()
    return (tensor_fp32 * torch.rsqrt((tensor_fp32 * tensor_fp32).sum(dim=-1, keepdim=True) + eps)).to(tensor.dtype)


def _needs_external_a2a3_qk_l2norm(ascendc_mod: Any, device: Any) -> bool:
    """Bypass pre-26.10.0.post1 ``fla_npu`` in-kernel Q/K L2Norm on 910B/910C.

    With FSDPTurbo's ``fused_preprocess=True`` path on ``a2a3`` (Ascend
    910B/910C) and ``fla_npu < 26.10.0.post1``, ``use_qk_l2norm_in_kernel=True``
    hits the unguarded/unsynchronized ``ChunkKdaFwdPrepare`` path (fixed
    upstream in PR #1212 and PR #1415), causing logprob drift and exponential
    NaN divergence on long sequences. Normalizing Q/K externally in FP32 and
    passing ``use_qk_l2norm_in_kernel=False`` preserves full AscendC fused
    forward/recompute/backward while matching eager within BF16 tolerance.
    """
    if getattr(device, "type", None) != "npu":
        return False
    supports_fused = getattr(ascendc_mod, "_supports_fused_preprocess", None)
    ascend_platform = getattr(ascendc_mod, "_ascend_platform", None)
    if not (callable(supports_fused) and callable(ascend_platform)):
        return False
    try:
        return bool(supports_fused()) and ascend_platform(device) == "a2a3"
    except Exception:
        return False


def _make_kda_wrapper(
    impl: Callable[..., Any],
    *,
    map_skip_recompute: bool,
    ascendc_mod: Any = None,
) -> Callable[..., Any]:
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
        chunk_size = kwargs.get("chunk_size")
        if chunk_size is None:
            chunk_size = 64
        if ascendc_mod is not None and kwargs.get("use_qk_l2norm_in_kernel") and int(chunk_size) == 64:
            q = args[0] if len(args) >= 1 else kwargs.get("q")
            k = args[1] if len(args) >= 2 else kwargs.get("k")
            if (
                isinstance(q, torch.Tensor)
                and isinstance(k, torch.Tensor)
                and _needs_external_a2a3_qk_l2norm(ascendc_mod, q.device)
            ):
                q_norm = _l2norm_fp32(q)
                k_norm = _l2norm_fp32(k)
                if len(args) >= 2:
                    args = (q_norm, k_norm, *args[2:])
                else:
                    if len(args) == 1:
                        args = (q_norm,)
                    else:
                        kwargs["q"] = q_norm
                    kwargs["k"] = k_norm
                kwargs["use_qk_l2norm_in_kernel"] = False
        return impl(*args, **kwargs)

    return _kda_wrapper


def _select_ascendc_l2norm_guard(ascendc_mod: Any) -> Any:
    needs_guard, version_str = _fla_npu_requires_a2a3_external_qk_l2norm()
    if not needs_guard:
        return None
    supports_fused = getattr(ascendc_mod, "_supports_fused_preprocess", None)
    if callable(supports_fused):
        try:
            if supports_fused():
                logger.warning(
                    f"[glm5_next] Installed fla_npu ({version_str or 'unknown'}) < "
                    f"{_MIN_FIXED_FLA_NPU_VERSION}; using external FP32 Q/K L2Norm on Ascend a2a3 "
                    f"(use_qk_l2norm_in_kernel=False) to avoid ChunkKdaFwdPrepare divergence"
                )
        except Exception:
            pass
    return ascendc_mod


def ensure_glm5_kda_backend(*, prefer_ascendc: bool = True) -> str:
    """Bridge FSDPTurbo's NPU KDA dispatch to the image's FLA/AscendC kernels.

    Supports both FSDPTurbo's registry-based ``fsdp_turbo.ops.kda`` layout and
    the legacy ``fsdp_turbo.ops.npu.chunk_kda`` layout. Idempotent across
    repeated calls in the same process. Falls back from AscendC to FLA Triton
    only when optional AscendC modules (``fla_npu`` / ``chunk_kda_ascendc``)
    are absent (``ModuleNotFoundError``); extension ABI ``ImportError`` or
    unexpected initialization failures propagate instead of silently degrading.
    """
    prefer_ascendc = bool(prefer_ascendc)
    existing_registry_kda = sys.modules.get("fsdp_turbo.ops.kda.chunk_kda")
    if existing_registry_kda is not None:
        installed_backend = getattr(existing_registry_kda, _RELAX_KDA_BACKEND_ATTR, None)
        installed_impl = getattr(existing_registry_kda, _RELAX_KDA_IMPL_ATTR, None)
        installed_prefer = getattr(existing_registry_kda, _RELAX_KDA_PREFER_ATTR, None)
        registry = sys.modules.get("fsdp_turbo.ops.registry")
        reg_key = "ascendc" if installed_backend == "ascendc" else "triton"
        registered_impl = (
            getattr(registry, "_BACKEND_REGISTRY", {}).get("chunk_kda", {}).get(reg_key, {}).get("npu")
            if registry is not None
            else None
        )
        if (
            installed_backend in {"ascendc", "fla_triton_ascend"}
            and installed_prefer is prefer_ascendc
            and installed_impl is not None
            and registered_impl is installed_impl
        ):
            return installed_backend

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
        try:
            ft_registry_kda = importlib.import_module("fsdp_turbo.ops.kda.chunk_kda")
        except ModuleNotFoundError as exc:
            if exc.name not in {"fsdp_turbo.ops.kda", "fsdp_turbo.ops.kda.chunk_kda"}:
                raise
            ft_registry_kda = None

        if ft_registry_kda is not None:
            registry = importlib.import_module("fsdp_turbo.ops.registry")
            if prefer_ascendc:
                try:
                    importlib.import_module("fla_npu")
                    chunk_kda_ascendc_mod = importlib.import_module("fsdp_turbo.ops.kda.chunk_kda_ascendc")
                    chunk_kda_ascendc = chunk_kda_ascendc_mod.chunk_kda_ascendc
                except ModuleNotFoundError as exc:
                    if not _is_missing_ascendc_module(exc):
                        raise
                    logger.warning(
                        f"[glm5_next] AscendC chunk_kda unavailable ({exc}); falling back to FLA Triton KDA"
                    )
                else:
                    wrapper = _make_kda_wrapper(
                        chunk_kda_ascendc,
                        map_skip_recompute=True,
                        ascendc_mod=_select_ascendc_l2norm_guard(chunk_kda_ascendc_mod),
                    )
                    registry.register_op("chunk_kda", "ascendc", devices=("npu",))(wrapper)
                    setattr(ft_registry_kda, _RELAX_KDA_BACKEND_ATTR, "ascendc")
                    setattr(ft_registry_kda, _RELAX_KDA_IMPL_ATTR, wrapper)
                    setattr(ft_registry_kda, _RELAX_KDA_PREFER_ATTR, prefer_ascendc)
                    return "ascendc"

            fla_chunk_kda = importlib.import_module("fla.ops.kda").chunk_kda
            wrapper = _make_kda_wrapper(fla_chunk_kda, map_skip_recompute=False)
            registry._BACKEND_REGISTRY.get("chunk_kda", {}).get("ascendc", {}).pop("npu", None)
            registry.register_op("chunk_kda", "triton", devices=("npu",))(wrapper)
            setattr(ft_registry_kda, _RELAX_KDA_BACKEND_ATTR, "fla_triton_ascend")
            setattr(ft_registry_kda, _RELAX_KDA_IMPL_ATTR, wrapper)
            setattr(ft_registry_kda, _RELAX_KDA_PREFER_ATTR, prefer_ascendc)
            return "fla_triton_ascend"

        ft_npu_kda = importlib.import_module("fsdp_turbo.ops.npu.chunk_kda")

        if prefer_ascendc:
            try:
                importlib.import_module("fla_npu")
                chunk_kda_ascendc_mod = importlib.import_module("fsdp_turbo.ops.npu.chunk_kda_ascendc")
                chunk_kda_ascendc = chunk_kda_ascendc_mod.chunk_kda_ascendc
            except ModuleNotFoundError as exc:
                if not _is_missing_ascendc_module(exc):
                    raise
                logger.warning(f"[glm5_next] AscendC chunk_kda unavailable ({exc}); falling back to FLA Triton KDA")
            else:
                wrapper = _make_kda_wrapper(
                    chunk_kda_ascendc,
                    map_skip_recompute=True,
                    ascendc_mod=_select_ascendc_l2norm_guard(chunk_kda_ascendc_mod),
                )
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
