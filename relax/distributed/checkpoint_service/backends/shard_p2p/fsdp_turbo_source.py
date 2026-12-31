# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unified FSDPTurbo DTensor source descriptor for Shard P2P."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.distributed as dist

from .common import IPC_DTYPES, is_mtp_param_name
from .layout import TensorRegion
from .schedule import SlotSchedule, SourceRegionSpec


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


_ADMITTED_CAST_WIRE_DTYPES = frozenset({torch.bfloat16, torch.float16})
_MLA_A_PROJ_SUFFIXES = ("self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight")


@dataclass(frozen=True, slots=True)
class FSDPTurboExportPart:
    """One logical HF/SGLang slice exported from a raw FSDPTurbo parameter."""

    hf_name: str
    global_shape: tuple[int, ...]
    raw_slices: tuple[slice, ...]
    squeeze_dim0: bool = False


@dataclass(frozen=True, slots=True)
class FSDPTurboExportSpec:
    """Logical export mapping for one raw FSDPTurbo parameter."""

    raw_name: str
    parts: tuple[FSDPTurboExportPart, ...]
    fallback_only: bool = False
    atomic_pair_key: str | None = None


def _has_suffix(name: str, suffix: str) -> bool:
    return name == suffix or name.endswith("." + suffix)


def _mla_a_proj_pair_key(name: str) -> str | None:
    """Pair MLA ``q_a_proj`` and ``kv_a_proj_with_mqa`` into one atomic group.

    When SGLang fuses both halves into ``fused_qkv_a_proj_with_mqa``, splitting
    one onto direct sync and the other onto native fallback would strand the
    native loader's chunk-local cache.
    """
    for suffix in _MLA_A_PROJ_SUFFIXES:
        if _has_suffix(name, suffix):
            return f"mla_a_proj:{name[: -len(suffix)]}"
    return None


def default_fsdp_turbo_export_spec(name: str, global_shape: tuple[int, ...]) -> FSDPTurboExportSpec:
    """Default model-agnostic FSDPTurbo -> HF/SGLang export descriptor.

    Handles standard 1:1 parameters, generic FSDPTurbo 3D fused routed experts
    (``.mlp.experts.gate_up_proj`` / ``.mlp.experts.down_proj``), and MLA
    ``q_a_proj``/``kv_a_proj_with_mqa`` atomic pairing. Models with custom
    training-side fusion or renaming can pass an ``export_descriptor`` callback
    to ``UnifiedFSDPTurboSource``.
    """
    shape = tuple(int(d) for d in global_shape)
    full_slices = tuple(slice(0, d) for d in shape)
    if is_mtp_param_name(name):
        return FSDPTurboExportSpec(name, (FSDPTurboExportPart(name, shape, full_slices),), fallback_only=True)
    if "mtp" not in name and _has_suffix(name, "mlp.experts.gate_up_proj"):
        if len(shape) != 3 or shape[1] % 2 != 0:
            raise ValueError(f"Expected [E, 2I, H] fused expert tensor for {name}, got shape {shape}")
        stem, (ne, two_i, h) = name[: -len(".gate_up_proj")], shape
        inter = two_i // 2
        return FSDPTurboExportSpec(
            name,
            tuple(
                FSDPTurboExportPart(f"{stem}.{e}.{proj}.weight", (inter, h), (slice(e, e + 1), rsl, slice(0, h)), True)
                for e in range(ne)
                for proj, rsl in (("gate_proj", slice(0, inter)), ("up_proj", slice(inter, two_i)))
            ),
        )
    if "mtp" not in name and _has_suffix(name, "mlp.experts.down_proj"):
        if len(shape) != 3:
            raise ValueError(f"Expected [E, H, I] fused expert tensor for {name}, got shape {shape}")
        stem, (ne, h, inter) = name[: -len(".down_proj")], shape
        return FSDPTurboExportSpec(
            name,
            tuple(
                FSDPTurboExportPart(
                    f"{stem}.{e}.down_proj.weight", (h, inter), (slice(e, e + 1), slice(0, h), slice(0, inter)), True
                )
                for e in range(ne)
            ),
        )
    return FSDPTurboExportSpec(
        name, (FSDPTurboExportPart(name, shape, full_slices),), atomic_pair_key=_mla_a_proj_pair_key(name)
    )


def _get_npu_format_id(tensor: torch.Tensor) -> tuple[bool, int | None]:
    if getattr(tensor, "_sglang_npu_fractal_nz", False):
        return False, -1
    if tensor.device.type != "npu":
        return True, None
    try:
        import torch_npu

        fmt = int(torch_npu.get_npu_format(tensor))
        return fmt == 2, fmt
    except Exception:
        return False, -1


class UnwrappedDTensor(NamedTuple):
    local_tensor: torch.Tensor
    global_shape: tuple[int, ...]
    global_slices: tuple[slice, ...]
    signature: tuple[Any, ...]


class FSDPTurboSourceBuildResult(NamedTuple):
    source_regions: tuple[SourceRegionSpec, ...]
    candidate_specs: dict[str, dict[str, Any]]
    all_logical_params: tuple[str, ...]
    rejected_logical_params: frozenset[str]
    atomic_source_groups: dict[str, frozenset[str]]
    cast_specs: dict[str, tuple[torch.dtype, torch.dtype]]
    source_tensors: dict[str, torch.Tensor]
    raw_to_logical: dict[str, frozenset[str]]
    logical_to_raw: dict[str, str]
    rejected_raw_reasons: dict[str, str]


def validate_and_unwrap_dtensor(param: torch.Tensor) -> tuple[UnwrappedDTensor | None, str | None]:
    """Unwrap plain tensor or nested DTensor, admitting ONLY Shard/Replicate,
    contiguous local storage, and ACL_FORMAT_ND on NPU."""
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    from torch.distributed.tensor.placement_types import Replicate, Shard

    if getattr(param, "_sglang_npu_fractal_nz", False):
        return None, "unsupported NPU internal format_id=-1"
    gshape = tuple(int(d) for d in param.shape)
    cur = param.detach()
    starts, stops, levels = [0] * len(gshape), list(gshape), []
    while isinstance(cur, DTensor):
        psig = []
        for p in cur.placements:
            if type(p) is Shard:
                psig.append(("S", int(p.dim)))
            elif type(p) is Replicate:
                psig.append(("R", None))
            else:
                return None, f"unsupported DTensor placement {type(p).__name__}"
        try:
            lshape, goff = compute_local_shape_and_global_offset(cur.shape, cur.device_mesh, cur.placements)
        except Exception as exc:
            return None, f"compute_local_shape_and_global_offset failed: {exc}"
        for d in range(len(starts)):
            starts[d] += int(goff[d])
            stops[d] = starts[d] + int(lshape[d])
        mt = getattr(cur.device_mesh, "mesh", None)
        cfn = getattr(cur.device_mesh, "get_coordinate", None)
        rc = cfn() if callable(cfn) else None
        levels.append(
            (
                tuple(int(x) for x in cur.shape),
                tuple(int(x) for x in mt.shape) if mt is not None else (),
                tuple(int(r) for r in mt.reshape(-1).tolist()) if mt is not None else (),
                tuple(int(c) for c in rc) if rc is not None else None,
                tuple(psig),
            )
        )
        cur = cur._local_tensor.detach()

    expected = tuple(e - s for s, e in zip(starts, stops, strict=True))
    if tuple(cur.shape) != expected or not cur.is_contiguous():
        return None, f"invalid local tensor shape={tuple(cur.shape)} expected={expected} contig={cur.is_contiguous()}"
    fmt_ok, fmt_id = _get_npu_format_id(cur)
    if not fmt_ok:
        return None, f"unsupported NPU internal format_id={fmt_id}"
    sig = (
        tuple(int(d) for d in cur.shape),
        tuple(int(s) for s in cur.stride()),
        str(cur.dtype),
        cur.device.type,
        tuple(zip(starts, stops, strict=True)),
        tuple(levels),
        fmt_id,
    )
    return UnwrappedDTensor(cur, gshape, tuple(slice(s, e) for s, e in zip(starts, stops, strict=True)), sig), None


def _intersect_part_to_region(
    source_rank: int,
    raw_name: str,
    part: FSDPTurboExportPart,
    local_slices: tuple[slice, ...],
    local_shape: tuple[int, ...],
    wire_dtype: torch.dtype,
) -> tuple[SourceRegionSpec | None, bool]:
    ndim = len(local_slices)
    if ndim == 0 or len(part.raw_slices) != ndim:
        return None, False
    if part.squeeze_dim0:
        if ndim != 3 or len(part.global_shape) != 2 or part.raw_slices[0].stop - part.raw_slices[0].start != 1:
            return None, False
        eid = part.raw_slices[0].start
        if not (local_slices[0].start <= eid < local_slices[0].stop):
            return None, True
        r_sl, c_sl, pr_sl, pc_sl = local_slices[1], local_slices[2], part.raw_slices[1], part.raw_slices[2]
        base_off, loc_c, g_r, g_c = (
            (eid - local_slices[0].start) * local_shape[1] * local_shape[2],
            local_shape[2],
            part.global_shape[0],
            part.global_shape[1],
        )
    elif ndim == 2:
        r_sl, c_sl, pr_sl, pc_sl = local_slices[0], local_slices[1], part.raw_slices[0], part.raw_slices[1]
        base_off, loc_c, g_r, g_c = 0, local_shape[1], part.global_shape[0], part.global_shape[1]
    else:
        if any(
            local_slices[d] != slice(0, part.global_shape[d]) or part.raw_slices[d] != slice(0, part.global_shape[d])
            for d in range(1, ndim)
        ):
            return None, False
        w = 1 if ndim == 1 else prod(part.global_shape[1:])
        if w <= 0:
            return None, False
        r_sl, c_sl, pr_sl, pc_sl = local_slices[0], slice(0, w), part.raw_slices[0], slice(0, w)
        base_off, loc_c, g_r, g_c = 0, w, part.global_shape[0], w

    ir0, ir1 = max(r_sl.start, pr_sl.start), min(r_sl.stop, pr_sl.stop)
    ic0, ic1 = max(c_sl.start, pc_sl.start), min(c_sl.stop, pc_sl.stop)
    if ir0 >= ir1 or ic0 >= ic1:
        return None, True
    desc = {
        "global_shape": [g_r, g_c],
        "offset": [ir0 - pr_sl.start, ic0 - pc_sl.start],
        "shape": [ir1 - ir0, ic1 - ic0],
        "storage_offset": base_off + (ir0 - r_sl.start) * loc_c + (ic0 - c_sl.start),
        "stride": loc_c,
    }
    reg = TensorRegion.from_descriptor(desc, itemsize=wire_dtype.itemsize)
    return SourceRegionSpec(source_rank, raw_name, part.hf_name, reg, str(wire_dtype)), True


class UnifiedFSDPTurboSource:
    """Address-free DTensor source descriptor & layout-checked refresher."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        rank: int,
        world_size: int = 1,
        gloo_group: Any = None,
        target_dtype: torch.dtype | None = None,
        export_descriptor: Callable[[str, tuple[int, ...]], Any] | None = None,
        preserve_fp32_predicate: Callable[[str], bool] | None = None,
        param_filter: Any | None = None,
        skip_raw_predicate: Callable[[str], bool] | None = None,
        named_params_fn: Callable[[], Sequence[tuple[str, torch.Tensor]]] | None = None,
    ) -> None:
        self.model = model
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.gloo_group = gloo_group
        self.target_dtype = target_dtype
        self._export_descriptor = export_descriptor or default_fsdp_turbo_export_spec
        self._preserve_fp32_predicate = preserve_fp32_predicate
        self._param_filter = param_filter
        self._skip_raw_predicate = skip_raw_predicate
        self._named_params_fn = named_params_fn
        self._bind_signatures: dict[str, tuple[Any, ...]] = {}
        self._raw_to_logical: dict[str, frozenset[str]] = {}
        self._cast_specs: dict[str, tuple[torch.dtype, torch.dtype]] = {}
        self._direct_raw_params: frozenset[str] = frozenset()

    def _iter_named_params(self) -> Sequence[tuple[str, torch.Tensor]]:
        return list(self._named_params_fn() if self._named_params_fn is not None else self.model.named_parameters())

    def build(self, *, skip_frozen: bool = False) -> FSDPTurboSourceBuildResult:
        local_regions: dict[str, list[SourceRegionSpec]] = {}
        local_rej: dict[str, str] = {}
        cand_specs: dict[str, dict[str, Any]] = {}
        raw_to_log: dict[str, frozenset[str]] = {}
        log_to_raw: dict[str, str] = {}
        atomic_acc: dict[str, set[str]] = defaultdict(set)
        cast_specs: dict[str, tuple[torch.dtype, torch.dtype]] = {}
        src_tensors: dict[str, torch.Tensor] = {}
        bind_sigs: dict[str, tuple[Any, ...]] = {}
        all_logical: set[str] = set()

        for raw_name, param in self._iter_named_params():
            if (self._skip_raw_predicate and self._skip_raw_predicate(raw_name)) or (
                skip_frozen and self._param_filter is not None and self._param_filter.should_skip(raw_name)
            ):
                continue
            gshape = tuple(int(d) for d in param.shape)
            try:
                spec = self._export_descriptor(raw_name, gshape)
            except Exception as exc:
                local_rej[raw_name] = f"export_describe failed: {exc}"
                continue
            children = frozenset(p.hf_name for p in spec.parts)
            raw_to_log[raw_name] = children
            all_logical.update(children)
            for c in children:
                log_to_raw[c] = raw_name
            if len(children) > 1:
                atomic_acc[f"raw:{raw_name}"].update(children)
            if spec.atomic_pair_key is not None:
                atomic_acc[spec.atomic_pair_key].update(children)
            is_mtp = is_mtp_param_name(raw_name) or any(is_mtp_param_name(c) for c in children)
            if spec.fallback_only or not gshape or is_mtp:
                local_rej[raw_name] = (
                    "MTP/NextN parameter (native fallback)" if is_mtp else "fallback_only or 0D scalar"
                )
                continue
            uw, reason = validate_and_unwrap_dtensor(param)
            if uw is None:
                local_rej[raw_name] = reason or "invalid DTensor"
                continue
            sdtype = uw.local_tensor.dtype
            wdtypes = {
                (
                    torch.float32
                    if (self._preserve_fp32_predicate is not None and self._preserve_fp32_predicate(p.hf_name))
                    else (self.target_dtype if self.target_dtype is not None else sdtype)
                )
                for p in spec.parts
            }
            wdtype = next(iter(wdtypes)) if len(wdtypes) == 1 else None
            if (
                wdtype is None
                or str(wdtype) not in IPC_DTYPES
                or not (sdtype == wdtype or (sdtype == torch.float32 and wdtype in _ADMITTED_CAST_WIRE_DTYPES))
            ):
                local_rej[raw_name] = f"unsupported dtype mapping {sdtype} -> {wdtypes}"
                continue
            for p in spec.parts:
                cand_specs[p.hf_name] = {"shape": list(p.global_shape), "dtype": str(wdtype)}
            emitted, geom_ok = [], True
            if uw.local_tensor.numel() > 0:
                lshape = tuple(int(d) for d in uw.local_tensor.shape)
                for p in spec.parts:
                    reg, ok = _intersect_part_to_region(self.rank, raw_name, p, uw.global_slices, lshape, wdtype)
                    if not ok:
                        geom_ok = False
                        break
                    if reg is not None:
                        emitted.append(reg)
            if not geom_ok:
                local_rej[raw_name] = f"unsupported shard geometry for shape={gshape}"
                continue
            local_regions[raw_name], src_tensors[raw_name], bind_sigs[raw_name] = (
                emitted,
                uw.local_tensor,
                uw.signature,
            )
            if sdtype != wdtype:
                cast_specs[raw_name] = (sdtype, wdtype)

        global_rej = dict(local_rej)
        if dist.is_initialized() and self.world_size > 1:
            gathered: list[dict[str, str] | None] = [None] * self.world_size
            dist.all_gather_object(gathered, local_rej, group=self.gloo_group)
            for rk, rmap in enumerate(gathered):
                for rn, rsn in (rmap or {}).items():
                    global_rej.setdefault(rn, f"rank {rk}: {rsn}")
        rej_logical: set[str] = set()
        for rn in global_rej:
            for c in raw_to_log.get(rn, ()):
                rej_logical.add(c)
                cand_specs.pop(c, None)
            for tbl in (local_regions, src_tensors, bind_sigs, cast_specs):
                tbl.pop(rn, None)

        self._bind_signatures, self._raw_to_logical, self._cast_specs = bind_sigs, raw_to_log, dict(cast_specs)
        return FSDPTurboSourceBuildResult(
            tuple(r for rn in sorted(local_regions) for r in local_regions[rn]),
            cand_specs,
            tuple(sorted(all_logical)),
            frozenset(rej_logical),
            {k: frozenset(v) for k, v in sorted(atomic_acc.items()) if len(v) > 1},
            dict(cast_specs),
            src_tensors,
            raw_to_log,
            log_to_raw,
            global_rej,
        )

    def bind_direct_schedule(self, schedule: SlotSchedule) -> frozenset[str]:
        direct_logical, direct_raw = schedule.direct_logical_params, set()
        for rn, children in self._raw_to_logical.items():
            hit = children & direct_logical
            if hit:
                if len(hit) != len(children):
                    raise AssertionError(f"Partial split on direct raw param {rn!r}")
                direct_raw.add(rn)
        self._direct_raw_params = frozenset(direct_raw)
        return self._direct_raw_params

    @property
    def direct_raw_params(self) -> frozenset[str]:
        return self._direct_raw_params

    @property
    def cast_specs(self) -> dict[str, tuple[torch.dtype, torch.dtype]]:
        return dict(self._cast_specs)

    def refresh_source_tensors(self, *, raw_names: frozenset[str] | None = None) -> dict[str, torch.Tensor]:
        target_names = raw_names if raw_names is not None else self._direct_raw_params
        if not target_names:
            return {}
        live, refreshed = dict(self._iter_named_params()), {}
        for rn in sorted(target_names):
            exp_sig, param = self._bind_signatures.get(rn), live.get(rn)
            if exp_sig is None or param is None:
                raise RuntimeError(f"Missing bind signature or live param for {rn!r}")
            uw, reason = validate_and_unwrap_dtensor(param)
            if uw is None or uw.signature != exp_sig:
                raise RuntimeError(f"Direct raw param {rn!r} layout drifted or invalid: {reason}")
            refreshed[rn] = uw.local_tensor
        return refreshed
