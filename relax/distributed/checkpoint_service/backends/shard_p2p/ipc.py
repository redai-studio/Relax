# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Single-node read-only CUDA IPC views and checked rectangle copies.

The caller retains source storage and waits for every consumer's CUDA
completion before allowing training to modify it. Create one export per
consumer, not one export reused by multiple consumers (PyTorch IPC refcounts
are per consumer).
"""

import base64
import json
from collections.abc import Mapping
from types import MappingProxyType

import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

from .plan import fingerprint, validate_coverage
from .rectangle_batch import IPC_DTYPES, rectangle_metadata


_FAILED_READS: list[tuple] = []


def _apply_ipc_regions(parameters: Mapping, bindings: dict, metadata_builder, *, verify_native: bool) -> None:
    """Import each consumer handle, execute the plan, and fence before retiring
    imports."""
    from .rectangle_batch import launch_rectangles

    sources, metadata = {}, []
    native_checks = [] if verify_native else None
    native_mismatch = None
    try:
        device = torch.cuda.current_device()
        for key, payload in bindings.items():
            sources[key] = import_tensor(payload, device)
        groups = metadata_builder(sources, parameters)
        if groups:
            device = next(iter(sources.values())).device
            if verify_native:
                launch_rectangles(groups, device, metadata, native_checks=native_checks)
                native_mismatch = torch.stack([check.any() for check in native_checks]).any()
                metadata.append(native_mismatch)
            else:
                launch_rectangles(groups, device, metadata)
    finally:
        try:
            torch.cuda.synchronize()
        except BaseException:
            _FAILED_READS.append((parameters, sources, metadata))
            raise
        metadata.clear()
        sources.clear()
    if verify_native and (native_mismatch is None or native_mismatch.item()):
        raise RuntimeError("Expert IPC differs from the native-loader reference or has unverified tiles")


def group_storage_views(tensors: Mapping[str, torch.Tensor]) -> tuple[dict, dict]:
    """Describe current storage aliases without copying or caching addresses.

    The returned flat views are live only for this transfer. Descriptions stay
    relative to their allocation; fresh allocations may have different offsets.
    """
    allocations, sources, views = {}, {}, {}
    for name, tensor in sorted(tensors.items()):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous() or not tensor.numel():
            raise ValueError("Nonempty contiguous BF16 storage requires native reseeding")
        storage = tensor.untyped_storage()
        capacity_bytes, offset_elements = storage.nbytes(), tensor.storage_offset()
        if capacity_bytes % 2 or offset_elements < 0 or (offset_elements + tensor.numel()) * 2 > capacity_bytes:
            raise ValueError("IPC source view exceeds its storage")
        identity = (tensor.device, storage.data_ptr())
        if identity not in allocations:
            key = f"storage-{len(sources)}"
            allocations[identity] = key
            count = capacity_bytes // 2
            sources[key] = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
                storage, 0, (1, count), (count, 1)
            )
        views[name] = dict(source=allocations[identity], offset=offset_elements, shape=list(tensor.shape))
    return sources, views


def export_tensor(tensor: torch.Tensor) -> dict:
    if str(tensor.dtype) not in IPC_DTYPES or tensor.ndim != 2 or not tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError("Direct IPC requires a contiguous two-dimensional CUDA source with a supported dtype")
    rebuild, args = reduce_tensor(tensor.detach())
    if rebuild is not rebuild_cuda_tensor or len(args) != 15 or args[10]:
        raise RuntimeError("Unsupported PyTorch CUDA IPC reduction protocol")
    return dict(
        shape=list(args[1]),
        stride=list(args[2]),
        dtype=str(tensor.dtype),
        offset=args[3],
        storage_size=args[8],
        storage_offset=args[9],
        handle=base64.b64encode(args[7]).decode(),
        ref_handle=base64.b64encode(args[11]).decode(),
        ref_offset=args[12],
        event=base64.b64encode(args[13]).decode(),
        event_sync=args[14],
    )


def import_tensor(payload: dict, device: int) -> torch.Tensor:
    shape, stride = payload["shape"], payload["stride"]
    dtype = IPC_DTYPES.get(payload.get("dtype", "torch.bfloat16"))
    if dtype is None:
        raise ValueError("Invalid direct IPC source dtype")
    if len(shape) != 2 or min(shape) <= 0 or stride != [shape[1], 1] or payload["offset"] < 0:
        raise ValueError("Invalid direct IPC source layout")
    if (payload["offset"] + shape[0] * shape[1]) * dtype.itemsize > payload["storage_size"]:
        raise ValueError("Direct IPC view exceeds exported storage")
    # Map the allocation into the consumer's context. Source and destination
    # Ray workers can have different CUDA_VISIBLE_DEVICES namespaces.
    return rebuild_cuda_tensor(
        torch.Tensor,
        tuple(shape),
        tuple(stride),
        payload["offset"],
        torch.storage.TypedStorage,
        dtype,
        device,
        base64.b64decode(payload["handle"]),
        payload["storage_size"],
        payload["storage_offset"],
        False,
        base64.b64decode(payload["ref_handle"]),
        payload["ref_offset"],
        base64.b64decode(payload["event"]),
        payload["event_sync"],
    )


def target_shape_and_dtype(spec) -> tuple[tuple[int, ...], torch.dtype]:
    if isinstance(spec, dict):
        return tuple(spec["shape"]), IPC_DTYPES[spec["dtype"]]
    return tuple(spec), torch.bfloat16


def validate_target_layouts(parameters: Mapping[str, torch.Tensor], expected: dict) -> dict:
    """Check the native target geometry and physical storage ranges."""
    if set(parameters) != set(expected):
        raise ValueError("Expert IPC geometry does not describe the complete native parameter set")
    layouts, allocations = {}, {}
    for name, spec in expected.items():
        parameter = parameters[name]
        shape, dtype = target_shape_and_dtype(spec)
        if parameter.dtype != dtype or not parameter.is_contiguous() or tuple(parameter.shape) != shape:
            raise ValueError(f"Native direct projection storage differs from negotiated geometry: {name}")
        size = parameter.nbytes
        storage = parameter.untyped_storage()
        offset = parameter.storage_offset() * parameter.element_size()
        if offset < 0 or offset + size > storage.nbytes():
            raise ValueError(f"Native expert view exceeds its storage: {name}")
        # Distinct storage wrappers (for example DLPack views) may still
        # overlap physically. A wrapper's base is not an allocation identity.
        pointer = parameter.data_ptr()
        allocations.setdefault(parameter.device, []).append((pointer, pointer + size))
        layouts[name] = {"nbytes": size}
    for ranges in allocations.values():
        ranges.sort()
        if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            raise ValueError("Native expert parameters physically overlap")
    return layouts


def validate_targets(
    writes: list[dict], parameters: Mapping[str, torch.Tensor], expected: dict, *, source_world_size: int
) -> None:
    """Require exact plan coverage of the native target storage."""
    layouts = validate_target_layouts(parameters, expected)
    covered = validate_coverage(writes, layouts, source_world_size=source_world_size)
    if covered != set(layouts):
        raise ValueError("Expert IPC plan does not cover every native parameter")


def _layout(tensors: Mapping, *, disjoint: bool = False) -> tuple[tuple, list[int]]:
    """Describe allocation and view aliases without retaining addresses."""
    allocations, views, schema, pointers, ranges = {}, {}, [], [], []
    for key in sorted(tensors):
        tensor = tensors[key]
        if str(tensor.dtype) not in IPC_DTYPES or not tensor.is_contiguous() or not tensor.numel():
            raise ValueError("Compiled IPC requires nonempty contiguous storage with a supported dtype")
        storage = tensor.untyped_storage()
        pointer, size = tensor.data_ptr(), tensor.nbytes
        offset, capacity = tensor.storage_offset() * tensor.element_size(), storage.nbytes()
        base = storage.data_ptr()
        if (
            not 0 < pointer <= pointer + size <= (1 << 63) - 1
            or pointer != base + offset
            or offset < 0
            or offset + size > capacity
        ):
            raise ValueError("Compiled IPC allocation exceeds address or storage bounds")
        allocation = allocations.setdefault((tensor.device, base), len(allocations))
        view = views.setdefault((tensor.device, pointer), len(views))
        schema.append(
            (
                key,
                str(tensor.dtype),
                str(tensor.device),
                tuple(tensor.shape),
                tuple(tensor.stride()),
                offset,
                capacity,
                allocation,
                view,
            )
        )
        pointers.append(pointer)
        ranges.append((pointer, pointer + size))
    if len({str(tensor.device) for tensor in tensors.values()}) != 1:
        raise ValueError("Compiled IPC allocations must use one device")
    if disjoint:
        ranges.sort()
        if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            raise ValueError("Compiled IPC target parameters physically overlap")
    return tuple(schema), pointers


class CompiledIPC:
    """Own a fixed logical plan, retaining only CPU schemas and templates.

    Construction checks exact logical coverage and target storage. The first
    apply also checks every source rectangle before compiling. Later applies
    accept fresh addresses only when the complete allocation/view layout is
    unchanged. Any failure requires a new native seed and a new plan object.
    Session, version and native-reference validation belong to the caller.
    """

    def __init__(
        self,
        parameters: Mapping,
        writes: list[dict],
        geometry: dict,
        *,
        target_shapes: dict,
        owner_rotation: int = 0,
        write_ids: frozenset[str] | None = None,
    ) -> None:
        # JSON copy both establishes ownership and rejects tensors/handles in
        # the description. Nested geometry is used only during construction.
        description = json.loads(json.dumps(dict(geometry=geometry, writes=writes)))
        self.plan_hash = fingerprint(description)
        writes, geometry = description["writes"], description["geometry"]
        validate_targets(writes, parameters, target_shapes, source_world_size=geometry["source_world_size"])
        if any(any(type(value) not in (str, int) for value in write.values()) for write in writes):
            raise ValueError("Compiled IPC rectangles must contain scalar descriptions only")
        if write_ids is not None:
            if not write_ids <= {write["id"] for write in writes}:
                raise ValueError("Compiled IPC selection contains unknown write IDs")
            writes = [write for write in writes if write["id"] in write_ids]
        self._writes = tuple(MappingProxyType(write) for write in writes)
        self._expected = frozenset((write["source_rank"], write["source"]) for write in writes)
        self._target_signature, _ = _layout(parameters, disjoint=True)
        self._source_signature = None
        self._groups = None
        self._owner_rotation = owner_rotation
        self.failed = False

    @property
    def template_statistics(self) -> tuple[int, int]:
        """Return descriptor count and CPU template bytes, without exposing
        cache state."""
        templates = (self._groups or {}).values()
        return sum(value.shape[0] for value in templates), sum(
            value.numel() * value.element_size() for value in templates
        )

    def _metadata(self, sources: Mapping, parameters: Mapping) -> dict:

        target_signature, target_pointers = _layout(parameters, disjoint=True)
        source_signature, source_pointers = _layout(sources) if sources else ((), [])
        if target_signature != self._target_signature or (
            self._source_signature is not None and source_signature != self._source_signature
        ):
            raise ValueError("Compiled IPC layout changed; native reseeding is required")
        if set(sources) != self._expected:
            raise ValueError("Compiled IPC bindings differ from the complete source plan")
        if self._groups is None:
            groups = rectangle_metadata(sources, parameters, self._writes, owner_rotation=self._owner_rotation)
            source_slots = {pointer: index for index, pointer in enumerate(source_pointers)}
            target_slots = {pointer: index for index, pointer in enumerate(target_pointers)}
            self._groups = {
                group: torch.tensor(
                    [[source_slots[row[0]], target_slots[row[1]], *row[2:]] for row in rows],
                    dtype=torch.int64,
                    device="cpu",
                )
                for group, rows in groups.items()
            }
            self._source_signature = source_signature
        source_addresses = torch.tensor(source_pointers, dtype=torch.int64, device="cpu")
        target_addresses = torch.tensor(target_pointers, dtype=torch.int64, device="cpu")
        output = {}
        for group, template in self._groups.items():
            descriptors = template.clone()
            descriptors[:, 0] = source_addresses.index_select(0, template[:, 0])
            descriptors[:, 1] = target_addresses.index_select(0, template[:, 1])
            output[group] = descriptors
        return output

    def apply(self, parameters: Mapping, bindings: dict, *, verify_native: bool = False) -> None:
        if self.failed:
            raise RuntimeError("Compiled IPC session failed; native reseeding is required")
        self.failed = True
        if set(bindings) != self._expected:
            raise ValueError("Compiled IPC bindings differ from the complete source plan")
        signature, _ = _layout(parameters, disjoint=True)
        if signature != self._target_signature:
            raise ValueError("Compiled IPC target layout changed; native reseeding is required")
        _apply_ipc_regions(parameters, bindings, self._metadata, verify_native=verify_native)
        self.failed = False
