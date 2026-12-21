# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Materialize only the local FSDP/EP slices of a GLM-5.3-Flash HF
checkpoint."""

import json
import re
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch


_HC_KEY_RE = re.compile(r"^(?:(.*)\.)?(attn|ffn)_hc\.(base|fn|scale)$")


def _has_suffix(name: str, suffix: str) -> bool:
    return name == suffix or name.endswith("." + suffix)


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
) -> None:
    """Copy a local slice of a dim-0 concatenation without reading full source
    tensors."""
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
                _copy_cat_dim0(local, slices, full_shape, keys, read)
            elif _has_suffix(name, "self_attn.conv1d.weight"):
                prefix = name[: -len("conv1d.weight")]
                keys = (prefix + "q_conv1d.weight", prefix + "k_conv1d.weight", prefix + "v_conv1d.weight")
                _copy_cat_dim0(local, slices, full_shape, keys, read)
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
                _copy_cat_dim0(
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
