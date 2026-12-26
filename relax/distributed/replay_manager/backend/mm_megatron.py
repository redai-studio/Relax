# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Frozen Qwen3.8 vision outputs consumed through reference replay."""

import hashlib
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from time import perf_counter
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist

from ..mm_cache_policy import (
    MMCacheKeySpec,
    MMReplayStage,
    PreProjectorEmbeddingCache,
    supported_mm_embedding_widths,
)
from ..ref_data import ReplayRef, validate_mm_envelope


_active_reader: ContextVar[Any] = ContextVar("mm_embedding_replay_reader", default=None)
_vision_input: ContextVar[Any] = ContextVar("mm_embedding_replay_input", default=None)
_native_vision: ContextVar[bool] = ContextVar("native_vision_forward", default=False)
_pre_projector_host_meta: ContextVar[dict[str, tuple[list[tuple[int, int, int]], list[str]]] | None] = ContextVar(
    "mm_pre_projector_host_meta", default=None
)
_INPUT_KEY = "_relax_mm_embedding_replay"
_PRE_PROJECTOR_META_KEY = "_relax_pre_projector_host_meta"


def uses_native_vision() -> bool:
    return _native_vision.get()


def is_consuming_vision_replay() -> bool:
    """Include text-only ranks with no local replay payload."""
    reader = _active_reader.get()
    return reader is not None and reader.enabled and not uses_native_vision()


@contextmanager
def native_vision_forward() -> Iterator[None]:
    """Use the current model's visual weights for the reference policy."""
    token = _native_vision.set(True)
    try:
        yield
    finally:
        _native_vision.reset(token)


@dataclass(frozen=True)
class VisionReplayInput:
    embeddings: torch.Tensor
    media: tuple[dict[str, Any], ...]


def _model_module(model: Any) -> Any:
    while hasattr(model, "module"):
        model = model.module
    return model


def install_vision_replay(model: Any) -> None:
    """Install instance-local vision bypass; unmarked calls keep the original
    path."""
    if getattr(model, "_relax_mm_replay_installed", False):
        return
    vision = getattr(model, "vision_model", None)
    if vision is None:
        raise ValueError("MM replay requires a vision module on the input pipeline stage")
    if any(parameter.requires_grad for parameter in vision.parameters()):
        raise ValueError("MM replay requires the entire VE and merger/projection to be frozen")
    config = getattr(model, "vision_transformer_config", None)
    if config is None or getattr(config, "deepstack_visual_indexes", None):
        raise ValueError("Qwen3.8 MM replay requires a vision config without DeepStack outputs")
    supported_widths = supported_mm_embedding_widths(stage=MMReplayStage.POST_PROJECTOR)
    if model.config.hidden_size not in supported_widths:
        raise ValueError(f"MM replay requires supported visual width {sorted(supported_widths)}")

    import importlib

    implementation = importlib.import_module(type(model).__module__)
    if not hasattr(implementation, "reorganize_inputs"):
        raise RuntimeError("Installed Qwen3.8 Bridge lacks the visual input-layout integration point")
    original_layout = implementation.reorganize_inputs
    if not getattr(original_layout, "_relax_mm_replay", False):

        @wraps(original_layout)
        def reorganize(input_ids: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            replay = _vision_input.get()
            if replay is None:
                return original_layout(input_ids, *args, **kwargs)
            return replay_layout(input_ids, replay, model.image_token_id, model.video_token_id)

        reorganize._relax_mm_replay = True
        implementation.reorganize_inputs = reorganize

    original_vision = vision.forward

    @wraps(original_vision)
    def vision_forward(_vision: Any, *args: Any, **kwargs: Any) -> Any:
        replay = _vision_input.get()
        if replay is None:
            return original_vision(*args, **kwargs)
        return replay.embeddings, []

    vision.forward = MethodType(vision_forward, vision)
    original_forward = model.forward

    @wraps(original_forward)
    def forward(_model: Any, *args: Any, **kwargs: Any) -> Any:
        replay = kwargs.pop(_INPUT_KEY, None)
        has_media = kwargs.get("image_grid_thw") is not None or kwargs.get("video_grid_thw") is not None
        if replay is None and has_media and not uses_native_vision():
            raise RuntimeError("MM replay is enabled but this visual batch has no replay embeddings")
        token = _vision_input.set(replay)
        try:
            return original_forward(*args, **kwargs)
        finally:
            _vision_input.reset(token)

    model.forward = MethodType(forward, model)
    model._relax_mm_replay_installed = True


def _hash_pixel_tensor(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _extract_ordered_mixed_media_meta(
    input_ids: torch.Tensor | None,
    image_token_id: int | None,
    video_token_id: int | None,
    img_meta: tuple[list[tuple[int, int, int]], list[str]],
    vid_meta: tuple[list[tuple[int, int, int]], list[str]],
    spatial_merge_size: int = 2,
) -> tuple[list[tuple[int, int, int]], list[str]] | None:
    """Merge image and video host metadata in ``reorganize_inputs`` placeholder
    order."""
    if input_ids is None or image_token_id is None or video_token_id is None:
        return None
    if input_ids.device.type != "cpu":
        return None
    merge_area = max(1, spatial_merge_size * spatial_merge_size)
    img_grids, img_hashes = img_meta
    vid_grids, vid_hashes = vid_meta
    img_idx = 0
    vid_idx = 0
    merged_grids: list[tuple[int, int, int]] = []
    merged_hashes: list[str] = []

    flat = input_ids.reshape(-1).tolist()
    pos = 0
    n_tok = len(flat)
    while pos < n_tok:
        tok = flat[pos]
        if tok == image_token_id:
            if img_idx >= len(img_grids):
                return None
            g = img_grids[img_idx]
            span = (g[0] * g[1] * g[2]) // merge_area
            if span <= 0 or pos + span > n_tok or any(flat[k] != image_token_id for k in range(pos, pos + span)):
                return None
            merged_grids.append(g)
            merged_hashes.append(img_hashes[img_idx])
            img_idx += 1
            pos += span
        elif tok == video_token_id:
            if vid_idx >= len(vid_grids):
                return None
            g = vid_grids[vid_idx]
            span = (g[0] * g[1] * g[2]) // merge_area
            if span <= 0 or pos + span > n_tok or any(flat[k] != video_token_id for k in range(pos, pos + span)):
                return None
            merged_grids.append(g)
            merged_hashes.append(vid_hashes[vid_idx])
            vid_idx += 1
            pos += span
        else:
            pos += 1

    if img_idx != len(img_grids) or vid_idx != len(vid_grids):
        return None
    return merged_grids, merged_hashes


def prepare_pre_projector_host_metadata(
    multimodal_data: dict[str, Any],
    *,
    input_ids: torch.Tensor | None = None,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    spatial_merge_size: int = 2,
) -> dict[str, tuple[list[tuple[int, int, int]], list[str]]]:
    """Precompute CPU grid tuples and pixel SHA-256 hashes before H2D copy.

    Called in ``relax/backends/megatron/data.py`` prior to
    ``move_tensors_to_device`` so ``cached_vision_forward`` avoids hot-path
    GPU-to-CPU synchronization and full pixel D2H transfers. Supports single-
    modality and mixed image+video batches.
    """
    meta: dict[str, tuple[list[tuple[int, int, int]], list[str]]] = {}
    for modality, pix_key, grid_key in (
        ("image", "pixel_values", "image_grid_thw"),
        ("video", "pixel_values_videos", "video_grid_thw"),
    ):
        pix = multimodal_data.get(pix_key)
        grid = multimodal_data.get(grid_key)
        if (
            not isinstance(pix, torch.Tensor)
            or not isinstance(grid, torch.Tensor)
            or pix.device.type != "cpu"
            or grid.device.type != "cpu"
            or grid.ndim != 2
            or grid.shape[1] != 3
            or grid.shape[0] == 0
        ):
            continue
        grids = [(int(r[0]), int(r[1]), int(r[2])) for r in grid.tolist()]
        patch_counts = [t * h * w for t, h, w in grids]
        if sum(patch_counts) != pix.shape[0]:
            continue
        hashes: list[str] = []
        offset = 0
        for cnt in patch_counts:
            hashes.append(_hash_pixel_tensor(pix[offset : offset + cnt]))
            offset += cnt
        meta[modality] = (grids, hashes)
    if "image" in meta and "video" in meta:
        mixed = _extract_ordered_mixed_media_meta(
            input_ids,
            image_token_id,
            video_token_id,
            meta["image"],
            meta["video"],
            spatial_merge_size=spatial_merge_size,
        )
        if mixed is not None:
            meta["mixed"] = mixed
    if meta:
        multimodal_data[_PRE_PROJECTOR_META_KEY] = meta
    return meta


def bind_pre_projector_host_metadata(batch: dict[str, Any], model_chunk: Any) -> None:
    """Attach CPU pre-projector host metadata only on chunks hosting the cache.

    Non-input PP/VPP chunks (``vision_model is None``) do not install the
    forward wrapper, so skipping metadata injection prevents unexpected-kwarg
    ``TypeError`` and avoids redundant CPU pixel hashing.
    """
    if model_chunk is None or uses_native_vision():
        return
    module = _model_module(model_chunk)
    if not getattr(module, "_relax_pre_projector_cache_installed", False):
        return
    multimodal_data = batch.get("multimodal_train_inputs")
    if not isinstance(multimodal_data, dict):
        return
    input_ids = batch.get("unsplit_tokens")
    if input_ids is None:
        input_ids = batch.get("tokens")
    vision = getattr(module, "vision_model", None)
    merge_size = int(getattr(vision, "spatial_merge_size", 2) or 2)
    prepare_pre_projector_host_metadata(
        multimodal_data,
        input_ids=input_ids if isinstance(input_ids, torch.Tensor) else None,
        image_token_id=getattr(module, "image_token_id", None),
        video_token_id=getattr(module, "video_token_id", None),
        spatial_merge_size=merge_size,
    )


def _resolve_precomputed_host_meta(
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
) -> tuple[list[tuple[int, int, int]], list[str]] | None:
    meta = _pre_projector_host_meta.get()
    if not meta:
        return None
    expected_items = int(grid_thw.shape[0])
    expected_patches = int(hidden_states.shape[0])
    for key in ("mixed", "image", "video"):
        entry = meta.get(key)
        if entry is None:
            continue
        grids, hashes = entry
        if len(grids) == expected_items and sum(t * h * w for t, h, w in grids) == expected_patches:
            return grids, hashes
    return None


def _copy_to_pinned_cpu(tensor: torch.Tensor) -> torch.Tensor:
    detached = tensor.detach().contiguous()
    if detached.device.type == "cpu":
        return detached
    use_pinned = torch.cuda.is_available()
    host = torch.empty(detached.shape, dtype=detached.dtype, pin_memory=use_pinned)
    host.copy_(detached, non_blocking=use_pinned)
    return host


def install_pre_projector_vision_cache(
    models_or_model: Any,
    args: Any,
    *,
    namespace: str = "actor",
) -> PreProjectorEmbeddingCache | None:
    """Install actor-side frozen-ViT pre-projector cache keeping merger
    trainable.

    Runs the frozen vision encoder under ``torch.no_grad()`` only for unique
    uncached items, stores detached pre-projector features in a lease-safe LRU
    cache keyed via ``build_scoped_media_key``, and always runs
    ``vision.merger`` inside live autograd so trainable projector gradients
    remain bit-identical.
    """
    models = models_or_model if isinstance(models_or_model, (list, tuple)) else [models_or_model]
    max_cache_bytes = int(getattr(args, "mm_replay_max_cache_bytes", 2 * 1024 * 1024 * 1024))
    preprocess_version = str(getattr(args, "mm_replay_preprocess_version", "v1"))
    model_revision = str(getattr(args, "hf_checkpoint", "default") or "default")

    installed_cache: PreProjectorEmbeddingCache | None = None
    for wrapped in models:
        model = _model_module(wrapped)
        if getattr(model, "_relax_pre_projector_cache_installed", False):
            installed_cache = getattr(model, "_relax_pre_projector_cache", installed_cache)
            continue
        vision = getattr(model, "vision_model", None)
        if vision is None:
            continue
        merger = getattr(vision, "merger", None)
        if merger is None:
            raise ValueError("Pre-projector vision cache requires a vision_model.merger module")
        config = getattr(model, "vision_transformer_config", None)
        if config is not None and getattr(config, "deepstack_visual_indexes", None):
            raise ValueError("Pre-projector vision cache does not support DeepStack models")
        unfrozen_backbone = [
            name
            for name, param in vision.named_parameters()
            if param.requires_grad and name != "merger" and not name.startswith("merger.")
        ]
        if unfrozen_backbone:
            raise ValueError(
                "Pre-projector vision cache requires the entire vision encoder outside merger to be frozen"
            )

        cache = PreProjectorEmbeddingCache(max_bytes=max_cache_bytes)
        original_model_forward = model.forward
        original_vision = vision.forward
        returns_tuple_box: list[bool | None] = [None]

        @wraps(original_model_forward)
        def model_forward_with_host_meta(_model: Any, *m_args: Any, **m_kwargs: Any) -> Any:
            host_meta = m_kwargs.pop(_PRE_PROJECTOR_META_KEY, None)
            token = _pre_projector_host_meta.set(host_meta)
            try:
                return original_model_forward(*m_args, **m_kwargs)
            finally:
                _pre_projector_host_meta.reset(token)

        @wraps(original_vision)
        def cached_vision_forward(_vision: Any, *f_args: Any, **f_kwargs: Any) -> Any:
            if uses_native_vision():
                return original_vision(*f_args, **f_kwargs)

            hidden_states = f_args[0] if len(f_args) >= 1 else f_kwargs.get("hidden_states")
            grid_thw = f_args[1] if len(f_args) >= 2 else f_kwargs.get("grid_thw")
            if (
                hidden_states is None
                or grid_thw is None
                or not isinstance(hidden_states, torch.Tensor)
                or not isinstance(grid_thw, torch.Tensor)
                or grid_thw.ndim != 2
                or grid_thw.shape[1] != 3
                or grid_thw.shape[0] == 0
            ):
                return original_vision(*f_args, **f_kwargs)

            precomputed = _resolve_precomputed_host_meta(hidden_states, grid_thw)
            if precomputed is not None:
                grids, precomputed_hashes = precomputed
            elif hidden_states.device.type != "cpu" or grid_thw.device.type != "cpu":
                # Avoid synchronous CUDA-to-CPU grid/pixel transfers on unannotated
                # device calls (e.g. conditional_branch_sync dummy vision forwards).
                return original_vision(*f_args, **f_kwargs)
            else:
                grids = [(int(r[0]), int(r[1]), int(r[2])) for r in grid_thw.detach().tolist()]
                precomputed_hashes = None

            patch_counts = [t * h * w for t, h, w in grids]
            if sum(patch_counts) != hidden_states.shape[0]:
                return original_vision(*f_args, **f_kwargs)

            lease_id = uuid.uuid4().hex
            acquired_keys: list[str] = []
            item_slices: list[torch.Tensor] = []
            offset = 0
            for cnt in patch_counts:
                item_slices.append(hidden_states[offset : offset + cnt])
                offset += cnt

            ordered_pre: list[torch.Tensor | None] = [None] * len(grids)
            miss_order: list[int] = []
            unique_miss_by_hash: dict[str, tuple[int, MMCacheKeySpec, torch.Tensor, tuple[int, int, int]]] = {}
            miss_to_unique_hash: dict[int, str] = {}

            try:
                from ..mm_cache_policy import build_scoped_media_key

                for idx, (grid, pix) in enumerate(zip(grids, item_slices, strict=True)):
                    media_hash = precomputed_hashes[idx] if precomputed_hashes is not None else _hash_pixel_tensor(pix)
                    spec = MMCacheKeySpec(
                        media_hash=media_hash,
                        modality="video" if grid[0] > 1 else "image",
                        grid=grid,
                        stage=MMReplayStage.PRE_PROJECTOR,
                        namespace=namespace,
                        model_revision=model_revision,
                        preprocess_version=preprocess_version,
                    )
                    hit = cache.acquire(spec, lease_id)
                    if hit is not None:
                        ordered_pre[idx] = hit
                        acquired_keys.append(build_scoped_media_key(spec))
                    else:
                        miss_order.append(idx)
                        dedup_id = f"{media_hash}:{grid}"
                        miss_to_unique_hash[idx] = dedup_id
                        if dedup_id not in unique_miss_by_hash:
                            unique_miss_by_hash[dedup_id] = (idx, spec, pix, grid)

                if unique_miss_by_hash:
                    unique_entries = list(unique_miss_by_hash.items())
                    miss_hidden = torch.cat([e[1][2] for e in unique_entries], dim=0)
                    miss_grids_list = [e[1][3] for e in unique_entries]
                    miss_grid_tensor = torch.tensor(miss_grids_list, dtype=grid_thw.dtype, device=grid_thw.device)
                    miss_patch_counts = [t * h * w for t, h, w in miss_grids_list]
                    total_miss_patches = sum(miss_patch_counts)

                    captured: list[torch.Tensor] = []

                    def _capture_merger_input(_mod: Any, inputs: tuple[Any, ...]) -> None:
                        if inputs and isinstance(inputs[0], torch.Tensor):
                            captured.append(inputs[0].detach())

                    hook = merger.register_forward_pre_hook(_capture_merger_input)
                    try:
                        with torch.no_grad():
                            raw_out = original_vision(miss_hidden, miss_grid_tensor)
                    finally:
                        hook.remove()

                    if returns_tuple_box[0] is None:
                        returns_tuple_box[0] = isinstance(raw_out, tuple)

                    if not captured:
                        return original_vision(*f_args, **f_kwargs)

                    pre_cat = captured[0]
                    pre_rows = pre_cat.shape[0]
                    if any((pre_rows * cnt) % total_miss_patches != 0 for cnt in miss_patch_counts):
                        return original_vision(*f_args, **f_kwargs)

                    computed_by_hash: dict[str, torch.Tensor] = {}
                    row_off = 0
                    for (dedup_id, (_idx, spec, _pix, _grid)), cnt in zip(
                        unique_entries, miss_patch_counts, strict=True
                    ):
                        item_rows = (pre_rows * cnt) // total_miss_patches
                        feat_dev = pre_cat[row_off : row_off + item_rows].detach()
                        row_off += item_rows
                        # Keep newly computed slices directly on the active device for this forward pass.
                        computed_by_hash[dedup_id] = feat_dev
                        nbytes = int(feat_dev.numel() * feat_dev.element_size())
                        if 0 < nbytes <= cache.max_bytes:
                            feat_host = _copy_to_pinned_cpu(feat_dev)
                            try:
                                key = cache.put_and_acquire(spec, feat_host, nbytes=nbytes, lease_id=lease_id)
                                acquired_keys.append(key)
                            except MemoryError:
                                pass

                    for idx in miss_order:
                        ordered_pre[idx] = computed_by_hash[miss_to_unique_hash[idx]]

                pre_full = torch.cat(
                    [
                        t if t.device == hidden_states.device else t.to(device=hidden_states.device, non_blocking=True)
                        for t in ordered_pre
                        if t is not None
                    ],
                    dim=0,
                )
                merged = merger(pre_full)
                if returns_tuple_box[0] is False:
                    return merged
                return merged, []
            finally:
                for key in acquired_keys:
                    cache.release(key, lease_id)

        model.forward = MethodType(model_forward_with_host_meta, model)
        vision.forward = MethodType(cached_vision_forward, vision)
        model._relax_pre_projector_cache = cache
        model._relax_pre_projector_cache_installed = True
        installed_cache = cache

    return installed_cache


def replay_layout(
    input_ids: torch.Tensor, replay: VisionReplayInput, image_token_id: int, video_token_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the original visual geometry without transporting pixel tensors.

    The zero-width carrier holds patch row counts only; the intercepted VE
    consumes the replay tensor instead. No fake pixels reach an encoder.
    """
    grids = [entry["grid"] for entry in replay.media]
    patches = sum(t * h * w for t, h, w in grids)
    rows = sum(t * h * w // 4 for t, h, w in grids)
    if (
        replay.embeddings.ndim != 2
        or replay.embeddings.shape[0] != rows
        or replay.embeddings.shape[1] not in supported_mm_embedding_widths(stage=MMReplayStage.POST_PROJECTOR)
        or replay.embeddings.dtype != torch.bfloat16
    ):
        raise ValueError("Replay embedding shape/dtype does not match the visual grid")
    device = replay.embeddings.device
    host_grid = torch.tensor(grids, dtype=torch.long, pin_memory=device.type == "cuda")
    grid = host_grid.to(device, non_blocking=True)
    mask = (input_ids == image_token_id) | (input_ids == video_token_id)
    return torch.empty((patches, 0), dtype=torch.bfloat16, device=device), grid, mask


class MMReplayReader:
    """One update's bounded immutable embeddings and explicit TQ reader
    leases."""

    def __init__(self, manager: Any, batch: dict[str, Any], region: Any, model: Any) -> None:
        self.store = manager.store()
        self.capacity_bytes = manager.config.materialization_bytes
        self.cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.cache_bytes = 0
        self.metrics = dict.fromkeys(
            (
                "logical_bytes",
                "unique_bytes",
                "read_bytes",
                "cache_hits",
                "cache_misses",
                "cache_evictions",
                "cache_peak_bytes",
                "read_cpu_seconds",
                "tp_broadcast_cpu_seconds",
            ),
            0,
        )
        self.refs: list[ReplayRef] = []
        self.leases: list[str] = []
        self.enabled = model is not None
        self.tp = None if model is None else model.pg_collection.tp
        if self.enabled and self.tp is None:
            raise ValueError("MM replay requires an explicit tensor-parallel process group")
        self.tp_rank = dist.get_rank(self.tp) if self.enabled and dist.is_initialized() else 0
        self.tp_size = dist.get_world_size(self.tp) if self.enabled and dist.is_initialized() else 1
        self.tp_source = dist.get_global_rank(self.tp, 0) if self.tp_size > 1 else None
        self.tp_control = self.tp
        self.device = torch.device("cuda", torch.cuda.current_device()) if self.enabled else torch.device("cpu")
        if not self.enabled:
            return
        install_vision_replay(model)
        seen = {}
        for manifests in batch["rollout_replay_refs"]:
            envelope = manifests.get("mm_embedding")
            validate_mm_envelope(envelope)
            for entry in envelope["media"]:
                ref = ReplayRef.from_dict(entry["ref"])
                if ref.topk != model.config.hidden_size:
                    raise ValueError("MM replay embedding width does not match the model")
                self.metrics["logical_bytes"] += ref.rows * ref.topk * 2
                if ref.record in seen and seen[ref.record] != ref:
                    raise ValueError("Conflicting MM replay manifests for one body")
                seen[ref.record] = ref
        self.metrics["unique_bytes"] = sum(ref.rows * ref.topk * 2 for ref in seen.values())
        if self.tp_rank == 0:
            self.refs = list(seen.values())
        if seen:
            if self.tp_size > 1 and dist.get_backend(self.tp) != "gloo":
                control = getattr(model, "_relax_mm_replay_control_group", None)
                if control is None:
                    raise RuntimeError("Initialize MM replay control groups before DCS weight synchronization")
                self.tp_control = control
            error = None
            if self.tp_rank == 0:
                try:
                    self.leases = self.store.acquire_many(self.refs, partition=region.partition)
                except Exception as exc:
                    error = exc
            try:
                self._check_source_error(error)
            except BaseException as primary:
                try:
                    self.close()
                except Exception as cleanup:
                    primary.add_note(f"MM replay lease release failed: {cleanup!r}")
                raise
        self._leases_by_record = {ref.record: lease for ref, lease in zip(self.refs, self.leases, strict=True)}

    def _check_source_error(self, error: Exception | None) -> None:
        """Check source I/O on CPU before entering any payload collective."""
        if self.tp_size > 1:
            failed = torch.tensor([error is not None], dtype=torch.uint8, device="cpu")
            dist.broadcast(failed, src=self.tp_source, group=self.tp_control)
            if failed[0]:
                details = [None if error is None else f"{type(error).__name__}: {error}"]
                dist.broadcast_object_list(details, src=self.tp_source, group=self.tp_control, device=failed.device)
                if error is None:
                    raise RuntimeError(f"MM replay source I/O failed: {details[0]}")
        if error is not None:
            raise error

    def load(self, media: list[dict[str, Any]]) -> torch.Tensor:
        from ..mm_embedding import read_mm_embedding

        outputs = []
        pending = []
        error = None
        for entry in media:
            ref = ReplayRef.from_dict(entry["ref"])
            tensor = self.cache.get(ref.record)
            if tensor is None:
                self.metrics["cache_misses"] += 1
                if self.tp_rank == 0:
                    started = perf_counter()
                    try:
                        tensor = read_mm_embedding(
                            self.store, entry, device=self.device, lease=self._leases_by_record[ref.record]
                        )
                    except Exception as exc:
                        error = exc
                        break
                    self.metrics["read_cpu_seconds"] += perf_counter() - started
                    self.metrics["read_bytes"] += ref.rows * ref.topk * 2
                else:
                    tensor = torch.empty((ref.rows, ref.topk), device=self.device, dtype=torch.bfloat16)
                pending.append(tensor)
                size = tensor.numel() * tensor.element_size()
                if size <= self.capacity_bytes:
                    while self.cache and self.cache_bytes + size > self.capacity_bytes:
                        _, removed = self.cache.popitem(last=False)
                        self.metrics["cache_evictions"] += 1
                        self.cache_bytes -= removed.numel() * removed.element_size()
                    self.cache[ref.record] = tensor
                    self.cache_bytes += size
                    self.metrics["cache_peak_bytes"] = max(self.metrics["cache_peak_bytes"], self.cache_bytes)
            elif ref.record in self.cache:
                self.metrics["cache_hits"] += 1
                self.cache.move_to_end(ref.record)
            outputs.append(tensor)
        if pending or error is not None:
            # All ranks traverse the same media and cache order. Confirm
            # every cold read once per microbatch before sharing embeddings.
            try:
                self._check_source_error(error)
            except BaseException:
                self.cache.clear()
                self.cache_bytes = 0
                raise
            if self.tp_size > 1:
                started = perf_counter()
                for tensor in pending:
                    dist.broadcast(tensor, src=self.tp_source, group=self.tp)
                self.metrics["tp_broadcast_cpu_seconds"] += perf_counter() - started
        return torch.cat(outputs, dim=0)

    def close(self) -> None:
        self.cache.clear()
        self.cache_bytes = 0
        if self.leases:
            self.store.release_many(self.refs, self.leases)
            self.leases = []
        if self.enabled and not getattr(self, "_logged_close", False):
            from relax.utils.logging_utils import get_logger

            # Streaming recreates this reader per microbatch; these are local
            # reader counters, never a mislabeled whole-update aggregate.
            get_logger(__name__).info("mm_replay_reader_closed tp=%s: %s", self.tp_rank, self.metrics)
            self._logged_close = True


def initialize_mm_replay_control_groups(models: Any, world_control: Any) -> None:
    """Create input-stage TP control groups collectively before DCS adds PGs.

    Every Actor rank participates, including non-input pipeline stages. DCS
    later registers a weight-update PG only on its source rank; creating a
    locally hashed group after that point gives TP peers different names.
    """
    inputs = [_model_module(model) for model in models if getattr(_model_module(model), "pre_process", False)]
    local = [tuple(dist.get_process_group_ranks(model.pg_collection.tp)) for model in inputs]
    gathered = [None] * dist.get_world_size(world_control)
    dist.all_gather_object(gathered, local, group=world_control)
    groups = sorted({ranks for entry in gathered for ranks in entry if len(ranks) > 1})
    for ranks in groups:
        control = dist.new_group(ranks=list(ranks), backend="gloo", use_local_synchronization=False)
        for model, model_ranks in zip(inputs, local, strict=True):
            if model_ranks == ranks:
                model._relax_mm_replay_control_group = control


def prepare_mm_replay(manager: Any, actor: Any, batch: dict[str, Any], region: Any) -> None:
    prepare_mm_replay_models(manager, actor.model, batch, region)


def prepare_mm_replay_models(manager: Any, models: Any, batch: dict[str, Any], region: Any) -> None:
    """Prepare the owning input stage from an Actor or streaming schedule."""
    close_mm_replay()
    models = [_model_module(model) for model in models]
    inputs = [model for model in models if getattr(model, "pre_process", False)]
    if len(inputs) > 1:
        raise ValueError("MM replay does not support multiple input pipeline chunks")
    reader = MMReplayReader(manager, batch, region, inputs[0] if inputs else None)
    _active_reader.set(reader)


def close_mm_replay() -> None:
    reader = _active_reader.get()
    if reader is not None:
        reader.close()
        _active_reader.set(None)


def bind_mm_replay_batch(batch: dict[str, Any], model_chunk: Any) -> None:
    reader = _active_reader.get()
    if reader is None:
        raise RuntimeError("MM replay batch has no active reference consumption region")
    if not reader.enabled or not _model_module(model_chunk).pre_process:
        return
    manifests = batch.get("rollout_replay_refs")
    if manifests is None:
        raise ValueError("MM replay batch is missing reference metadata")
    media = []
    for refs in manifests:
        envelope = refs.get("mm_embedding")
        validate_mm_envelope(envelope)
        media.extend(envelope["media"])
    if not media:
        if batch.get("multimodal_train_inputs"):
            grids = batch["multimodal_train_inputs"]
            if any(key in grids and grids[key].shape[0] for key in ("image_grid_thw", "video_grid_thw")):
                raise ValueError("Visual inputs have no MM replay references")
        return
    if batch.get("multimodal_train_inputs") is None:
        raise ValueError("MM replay requires retained visual layout metadata")
    batch["multimodal_train_inputs"][_INPUT_KEY] = VisionReplayInput(reader.load(media), tuple(media))


def log_mm_replay_metrics(args: Any, rollout_id: int) -> None:
    """Report local counters; CPU durations include enqueue/waits, not GPU
    elapsed time."""
    reader = _active_reader.get()
    if reader is None or not reader.enabled:
        return
    from megatron.core import mpu

    from relax.utils import tracking_utils
    from relax.utils.logging_utils import get_logger
    from relax.utils.metrics.metric_utils import compute_rollout_step

    metrics = {f"replay/mm_{key}": value for key, value in reader.metrics.items()}
    get_logger(__name__).info("mm_replay_consumer %s tp=%s: %s", rollout_id, reader.tp_rank, metrics)
    if reader.tp_rank == 0 and mpu.get_data_parallel_rank(with_context_parallel=True) == 0:
        # Input pipeline stage owns VE replay; the usual tracking rank is on
        # the last stage, so initialize its lightweight service adapter here.
        if args.use_metrics_service:
            from relax.utils.metrics.metrics_service_adapter import (
                get_metrics_service_adapter,
                init_metrics_service_adapter,
            )

            if get_metrics_service_adapter() is None:
                init_metrics_service_adapter(args)
            tracking_utils.log_direct(args, compute_rollout_step(args, rollout_id), metrics)
        # Without the shared metrics service, keep local logs instead of
        # creating another ClearML/W&B task on the input pipeline stage.
