# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Materialize only the local FSDP/EP slices of a GLM-5.3-Flash HF
checkpoint."""

import json
import re
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


_HC_KEY_RE = re.compile(r"^(?:(.*)\.)?(attn|ffn)_hc\.(base|fn|scale)$")
# Small precision-sensitive tensors kept in FP32 in GLM-5.3-Flash HF/SGLang checkpoints.
_GLM5_FP32_SYNC_SUFFIXES = (
    ".e_score_correction_bias",
    ".A_log",
    ".dt_bias",
    ".attn_hc.base",
    ".attn_hc.scale",
    ".ffn_hc.base",
    ".ffn_hc.scale",
    ".hc_attn_base",
    ".hc_attn_scale",
    ".hc_ffn_base",
    ".hc_ffn_scale",
)


def _has_suffix(name: str, suffix: str) -> bool:
    return name == suffix or name.endswith("." + suffix)


def is_glm5_next_fp32_sync_param(name: str) -> bool:
    """Whether a GLM-5.3-Flash tensor should stay FP32 during rollout weight
    sync."""
    return any(_has_suffix(name, suffix.lstrip(".")) for suffix in _GLM5_FP32_SYNC_SUFFIXES)


def unwrap_local_and_global_slices(target: torch.Tensor) -> tuple[torch.Tensor, tuple[slice, ...]]:
    """Return ``(local_tensor, global_slices)`` for a plain tensor or nested
    contiguous DTensor.

    Explicitly rejects non-contiguous or reduction placements such as
    ``_StridedShard`` and ``Partial`` so unsupported layouts fail fast instead
    of silently reading the wrong global rows.
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    current = target
    starts = [0] * target.ndim
    stops = list(target.shape)
    while isinstance(current, DTensor):
        for placement in current.placements:
            if type(placement) not in (Shard, Replicate):
                raise ValueError(
                    f"Unsupported DTensor placement {placement!r} for GLM-5.3-Flash sharded loader; "
                    "only contiguous Shard and Replicate placements are supported"
                )
        local_shape, global_offset = compute_local_shape_and_global_offset(
            current.shape, current.device_mesh, current.placements
        )
        for dim in range(len(starts)):
            next_start = starts[dim] + int(global_offset[dim])
            next_stop = next_start + int(local_shape[dim])
            if next_start < starts[dim] or next_stop > stops[dim]:
                raise ValueError(
                    f"DTensor slice [{next_start}, {next_stop}) exceeds parent bounds [{starts[dim]}, {stops[dim]}) "
                    f"along dim {dim}"
                )
            starts[dim] = next_start
            stops[dim] = next_stop
        current = current._local_tensor
    slices = tuple(slice(start, stop) for start, stop in zip(starts, stops, strict=True))
    expected_shape = tuple(stop - start for start, stop in zip(starts, stops, strict=True))
    if tuple(current.shape) != expected_shape:
        raise ValueError(f"Local shard shape {tuple(current.shape)} does not match slices {expected_shape}")
    return current, slices


def _load_weight_map(root: Path) -> dict[str, str]:
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text())["weight_map"]
    single_file = root / "model.safetensors"
    if single_file.is_file():
        from safetensors import safe_open

        with safe_open(single_file, framework="pt", device="cpu") as handle:
            return dict.fromkeys(handle.keys(), single_file.name)
    raise FileNotFoundError(f"Missing model.safetensors.index.json or model.safetensors in {root}")


def _copy_direct(
    local: torch.Tensor,
    slices: tuple[slice, ...],
    full_shape: tuple[int, ...],
    source_key: str,
    read: Any,
) -> None:
    source = read(source_key)
    source_shape = tuple(source.get_shape())
    if source_shape != full_shape:
        raise ValueError(f"Invalid shape for {source_key}: {source_shape}, expected {full_shape}")
    value = source[slices] if slices else source[()]
    if tuple(value.shape) != tuple(local.shape):
        raise ValueError(
            f"Sliced tensor shape {tuple(value.shape)} for {source_key} does not match {tuple(local.shape)}"
        )
    local.copy_(value.to(dtype=local.dtype))


def _copy_cat_dim0(
    local: torch.Tensor,
    slices: tuple[slice, ...],
    full_shape: tuple[int, ...],
    source_keys: tuple[str, ...],
    read: Any,
    *,
    expected_rows: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Copy a local slice of a dim-0 concatenation without reading full source
    tensors, returning the per-source dim-0 sizes."""
    sources = [read(key) for key in source_keys]
    shapes = [tuple(source.get_shape()) for source in sources]
    trailing = full_shape[1:]
    for key, shape in zip(source_keys, shapes, strict=True):
        if len(shape) != len(full_shape) or shape[1:] != trailing:
            raise ValueError(f"Invalid trailing shape for {key}: {shape}, expected (*, {trailing})")
    if expected_rows is not None:
        if len(expected_rows) != len(source_keys):
            raise ValueError(f"Expected {len(source_keys)} row counts for {source_keys}, got {len(expected_rows)}")
        for key, shape, expected in zip(source_keys, shapes, expected_rows, strict=True):
            if shape[0] != expected:
                raise ValueError(f"Invalid dim-0 size for {key}: {shape[0]}, expected {expected}")
    total_rows = sum(shape[0] for shape in shapes)
    if total_rows != full_shape[0]:
        raise ValueError(
            f"Concatenated dim-0 size {total_rows} for {source_keys} does not match expected {full_shape[0]}"
        )

    dim0_slice, rest_slices = slices[0], slices[1:]
    target_start, target_stop = dim0_slice.start, dim0_slice.stop
    offset = 0
    for source, shape in zip(sources, shapes, strict=True):
        rows = shape[0]
        overlap_start = max(target_start, offset)
        overlap_stop = min(target_stop, offset + rows)
        if overlap_start < overlap_stop:
            src_slice = slice(overlap_start - offset, overlap_stop - offset)
            dst_slice = slice(overlap_start - target_start, overlap_stop - target_start)
            value = source[(src_slice, *rest_slices)]
            dst = local[dst_slice]
            if tuple(value.shape) != tuple(dst.shape):
                raise ValueError(f"Sliced tensor shape {tuple(value.shape)} does not match {tuple(dst.shape)}")
            dst.copy_(value.to(dtype=local.dtype))
        offset += rows
    return tuple(shape[0] for shape in shapes)


def _equal_half_rows(total_rows: int, name: str) -> tuple[int, int]:
    if total_rows <= 0 or total_rows % 2 != 0:
        raise ValueError(f"Expected positive even dim-0 size for fused gate_up_proj {name}, got {total_rows}")
    half = total_rows // 2
    return (half, half)


def _copy_experts(
    name: str,
    local: torch.Tensor,
    slices: tuple[slice, ...],
    full_shape: tuple[int, ...],
    read: Any,
) -> None:
    if len(slices) != 3 or len(full_shape) != 3:
        raise ValueError(f"Expected 3D expert parameter for {name}, got shape {full_shape}")
    prefix, kind = name.rsplit(".", 1)
    expert_slice, row_slice, col_slice = slices
    per_expert_shape = (full_shape[1], full_shape[2])
    if kind == "gate_up_proj":
        expected_rows = _equal_half_rows(per_expert_shape[0], name)
        for local_idx, expert in enumerate(range(expert_slice.start, expert_slice.stop)):
            keys = (f"{prefix}.{expert}.gate_proj.weight", f"{prefix}.{expert}.up_proj.weight")
            _copy_cat_dim0(
                local[local_idx],
                (row_slice, col_slice),
                per_expert_shape,
                keys,
                read,
                expected_rows=expected_rows,
            )
    elif kind == "down_proj":
        for local_idx, expert in enumerate(range(expert_slice.start, expert_slice.stop)):
            key = f"{prefix}.{expert}.down_proj.weight"
            _copy_direct(local[local_idx], (row_slice, col_slice), per_expert_shape, key, read)
    else:
        raise KeyError(f"Unsupported GLM-5.3-Flash expert parameter {name}")


@torch.no_grad()
def load_glm5_next_shards(model: torch.nn.Module, checkpoint: str) -> None:
    """Load local FSDP/EP shards from either unfused HF or pre-fused FSDPTurbo
    checkpoints."""
    from safetensors import safe_open

    root = Path(checkpoint)
    weight_map = _load_weight_map(root)
    state = model.state_dict()
    split_sizes: dict[str, tuple[int, ...]] = {}

    with ExitStack() as stack:
        handles: dict[str, Any] = {}

        def read(key: str) -> Any:
            if key not in weight_map:
                raise KeyError(f"Missing GLM-5.3-Flash checkpoint weight: {key}")
            shard = weight_map[key]
            if shard not in handles:
                handles[shard] = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
            return handles[shard].get_slice(key)

        for name, target in state.items():
            local, slices = unwrap_local_and_global_slices(target)
            if local.numel() == 0:
                continue
            full_shape = tuple(target.shape)

            if name in weight_map:
                _copy_direct(local, slices, full_shape, name, read)
            elif _has_suffix(name, "self_attn.qkv_proj.weight"):
                prefix = name[: -len("qkv_proj.weight")]
                keys = (prefix + "q_proj.weight", prefix + "k_proj.weight", prefix + "v_proj.weight")
                split_sizes[name] = _copy_cat_dim0(local, slices, full_shape, keys, read)
            elif _has_suffix(name, "self_attn.conv1d.weight"):
                prefix = name[: -len("conv1d.weight")]
                keys = (prefix + "q_conv1d.weight", prefix + "k_conv1d.weight", prefix + "v_conv1d.weight")
                split_sizes[name] = _copy_cat_dim0(local, slices, full_shape, keys, read)
            elif ".self_attn.forget_gate." in name or name.startswith("self_attn.forget_gate."):
                source_key = name.replace("self_attn.forget_gate.", "self_attn.", 1)
                _copy_direct(local, slices, full_shape, source_key, read)
            elif (match := _HC_KEY_RE.match(name)) is not None:
                prefix = f"{match.group(1)}." if match.group(1) else ""
                source_key = f"{prefix}hc_{match.group(2)}_{match.group(3)}"
                _copy_direct(local, slices, full_shape, source_key, read)
            elif _has_suffix(name, "mlp.gate_up_proj.weight") or _has_suffix(
                name, "mlp.shared_experts.gate_up_proj.weight"
            ):
                prefix = name[: -len("gate_up_proj.weight")]
                keys = (prefix + "gate_proj.weight", prefix + "up_proj.weight")
                split_sizes[name] = _copy_cat_dim0(
                    local,
                    slices,
                    full_shape,
                    keys,
                    read,
                    expected_rows=_equal_half_rows(full_shape[0], name),
                )
            elif _has_suffix(name, "mlp.experts.gate_up_proj") or _has_suffix(name, "mlp.experts.down_proj"):
                _copy_experts(name, local, slices, full_shape, read)
            else:
                raise KeyError(f"Missing GLM-5.3-Flash checkpoint weight for {name}")
    model._relax_glm5_split_sizes = split_sizes


def _resolve_split_sizes(
    name: str,
    total_rows: int,
    num_parts: int,
    split_sizes: Mapping[str, tuple[int, ...]] | None,
) -> tuple[int, ...]:
    if split_sizes and name in split_sizes:
        sizes = tuple(int(s) for s in split_sizes[name])
        if len(sizes) != num_parts or sum(sizes) != total_rows:
            raise ValueError(
                f"Invalid recorded split sizes {sizes} for {name} (expected {num_parts} parts summing to {total_rows})"
            )
        return sizes
    if total_rows % num_parts != 0:
        raise ValueError(
            f"Cannot evenly split {name} dim-0 size {total_rows} into {num_parts} parts without split metadata"
        )
    part = total_rows // num_parts
    return (part,) * num_parts


def _infer_split_sizes_from_model(model: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    """Derive KDA Q/K/V split sizes from module attributes when loading pre-
    fused checkpoints without safetensors split metadata."""
    inferred: dict[str, tuple[int, ...]] = {}
    for mod_name, module in model.named_modules():
        if not (mod_name == "self_attn" or mod_name.endswith(".self_attn")):
            continue
        key_dim = getattr(module, "key_dim", None)
        value_dim = getattr(module, "value_dim", None)
        if key_dim is None or value_dim is None:
            continue
        qkv_splits = (int(key_dim), int(key_dim), int(value_dim))
        if hasattr(module, "qkv_proj"):
            inferred[f"{mod_name}.qkv_proj.weight"] = qkv_splits
        if hasattr(module, "conv1d"):
            inferred[f"{mod_name}.conv1d.weight"] = qkv_splits
    return inferred


_GLM5_MLA_A_PROJ_SUFFIXES = ("self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight")


def glm5_mla_pair_key(name: str) -> str | None:
    for suffix in _GLM5_MLA_A_PROJ_SUFFIXES:
        if _has_suffix(name, suffix):
            return f"mla_a_proj:{name[: -len(suffix)]}"
    return None


@dataclass(frozen=True, slots=True)
class Glm5NextExportPart:
    hf_name: str
    global_shape: tuple[int, ...]
    raw_slices: tuple[slice, ...]
    squeeze_dim0: bool = False


@dataclass(frozen=True, slots=True)
class Glm5NextExportSpec:
    raw_name: str
    parts: tuple[Glm5NextExportPart, ...]
    fallback_only: bool = False
    atomic_pair_key: str | None = None


def resolve_glm5_split_sizes(model: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    inner = model.model if hasattr(getattr(model, "model", None), "lm_head") else model
    merged = _infer_split_sizes_from_model(inner)
    merged.update(getattr(inner, "_relax_glm5_split_sizes", None) or {})
    return merged


def _dim0_split_spec(
    name: str, shape: tuple[int, ...], keys: tuple[str, ...], sizes: tuple[int, ...], *, fallback_only: bool = False
) -> Glm5NextExportSpec:
    tail_slices, parts, off = tuple(slice(0, d) for d in shape[1:]), [], 0
    for key, sz in zip(keys, sizes, strict=True):
        parts.append(Glm5NextExportPart(key, (sz, *shape[1:]), (slice(off, off + sz), *tail_slices)))
        off += sz
    return Glm5NextExportSpec(name, tuple(parts), fallback_only=fallback_only)


_DIM0_SPLIT_RULES: tuple[tuple[str, tuple[str, ...], int, bool], ...] = (
    ("self_attn.qkv_proj.weight", ("q_proj.weight", "k_proj.weight", "v_proj.weight"), 2, False),
    ("self_attn.conv1d.weight", ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"), 1, True),
    ("mlp.gate_up_proj.weight", ("gate_proj.weight", "up_proj.weight"), 2, False),
    ("mlp.shared_experts.gate_up_proj.weight", ("gate_proj.weight", "up_proj.weight"), 2, False),
)


def describe_glm5_next_export(
    name: str, global_shape: tuple[int, ...], split_sizes: Mapping[str, tuple[int, ...]] | None = None
) -> Glm5NextExportSpec:
    """Describe how one FSDPTurbo GLM-5.3-Flash parameter maps to HF/SGLang."""
    shape = tuple(int(d) for d in global_shape)
    full_slices = tuple(slice(0, d) for d in shape)
    for suffix, out_tails, min_dim, fb in _DIM0_SPLIT_RULES:
        if _has_suffix(name, suffix):
            if (len(shape) != min_dim) if min_dim == 2 else (len(shape) < min_dim):
                raise ValueError(f"Unexpected shape {shape} for {name}")
            tail = suffix.rsplit(".", 2)[-2] + ".weight"
            p = name[: -len(tail)]
            return _dim0_split_spec(
                name,
                shape,
                tuple(p + t for t in out_tails),
                _resolve_split_sizes(name, shape[0], len(out_tails), split_sizes),
                fallback_only=fb,
            )
    if ".self_attn.forget_gate." in name or name.startswith("self_attn.forget_gate."):
        return Glm5NextExportSpec(
            name, (Glm5NextExportPart(name.replace("self_attn.forget_gate.", "self_attn.", 1), shape, full_slices),)
        )
    if (match := _HC_KEY_RE.match(name)) is not None:
        prefix = f"{match.group(1)}." if match.group(1) else ""
        return Glm5NextExportSpec(
            name, (Glm5NextExportPart(f"{prefix}hc_{match.group(2)}_{match.group(3)}", shape, full_slices),)
        )
    if _has_suffix(name, "mlp.experts.gate_up_proj"):
        if len(shape) != 3 or shape[1] % 2 != 0:
            raise ValueError(f"Expected [E, 2I, H] fused expert tensor for {name}, got shape {shape}")
        stem, (ne, two_i, h) = name[: -len(".gate_up_proj")], shape
        inter = two_i // 2
        return Glm5NextExportSpec(
            name,
            tuple(
                Glm5NextExportPart(f"{stem}.{e}.{proj}.weight", (inter, h), (slice(e, e + 1), rsl, slice(0, h)), True)
                for e in range(ne)
                for proj, rsl in (("gate_proj", slice(0, inter)), ("up_proj", slice(inter, two_i)))
            ),
        )
    if _has_suffix(name, "mlp.experts.down_proj"):
        if len(shape) != 3:
            raise ValueError(f"Expected [E, H, I] fused expert tensor for {name}, got shape {shape}")
        stem, (ne, h, inter) = name[: -len(".down_proj")], shape
        return Glm5NextExportSpec(
            name,
            tuple(
                Glm5NextExportPart(
                    f"{stem}.{e}.down_proj.weight", (h, inter), (slice(e, e + 1), slice(0, h), slice(0, inter)), True
                )
                for e in range(ne)
            ),
        )
    return Glm5NextExportSpec(
        name, (Glm5NextExportPart(name, shape, full_slices),), atomic_pair_key=glm5_mla_pair_key(name)
    )


def export_glm5_next_weight(
    name: str, tensor: torch.Tensor, split_sizes: Mapping[str, tuple[int, ...]] | None = None
) -> list[tuple[str, torch.Tensor]]:
    spec = describe_glm5_next_export(name, tuple(tensor.shape), split_sizes)
    if len(spec.parts) == 1 and not spec.parts[0].squeeze_dim0 and spec.parts[0].global_shape == tuple(tensor.shape):
        return [(spec.parts[0].hf_name, tensor)]
    return [
        (p.hf_name, (tensor[p.raw_slices].squeeze(0) if p.squeeze_dim0 else tensor[p.raw_slices]).contiguous())
        for p in spec.parts
    ]


def build_glm5_next_weight_exporter(
    model: torch.nn.Module,
) -> Callable[[str, torch.Tensor], list[tuple[str, torch.Tensor]]]:
    """Build a weight-sync converter bound to ``model``'s split metadata.

    Pairs each MLA layer's ``q_a_proj.weight`` and ``kv_a_proj_with_mqa.weight``
    into a single converter return list so SGLang's chunk-local
    ``cached_a_proj`` (used when ``fuse_qkv_a_proj=True``) always receives both
    halves inside the same ``update_weights_from_tensor`` call.
    """
    merged_splits = resolve_glm5_split_sizes(model)
    pending_a_proj: dict[str, tuple[str, torch.Tensor]] = {}

    def _export(name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        pair_key = glm5_mla_pair_key(name)
        if pair_key is not None:
            partner = pending_a_proj.pop(pair_key, None)
            if partner is None:
                pending_a_proj[pair_key] = (name, tensor)
                return []
            return [partner, (name, tensor)]
        return export_glm5_next_weight(name, tensor, merged_splits)

    def _flush() -> list[tuple[str, torch.Tensor]]:
        if not pending_a_proj:
            return []
        leftover = list(pending_a_proj.values())
        pending_a_proj.clear()
        return leftover

    _export.flush = _flush  # type: ignore[attr-defined]
    return _export
