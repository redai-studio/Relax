# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Frozen vision embeddings consumed through reference replay."""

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

from relax.utils.device import make_current_torch_device

from ..ref_data import ReplayRef, validate_mm_envelope


_active_reader: ContextVar[Any] = ContextVar("mm_embedding_replay_reader", default=None)
_vision_input: ContextVar[Any] = ContextVar("mm_embedding_replay_input", default=None)
_native_vision: ContextVar[bool] = ContextVar("native_vision_forward", default=False)
_INPUT_KEY = "_relax_mm_embedding_replay"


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


def _supports_decoder_input(model: Any) -> bool:
    # The packed Bridge exposes the unsplit word lookup separately from its MTP embedding.
    return callable(getattr(model, "_token_embedding", None)) and callable(
        getattr(model, "_combined_embeddings", None)
    )


def _media_positions(model: Any, tokens: Any, media: list[dict[str, Any]]) -> torch.Tensor:
    """Match each sample to its ordered media on the host, before microbatch packing."""
    ids = torch.as_tensor(tokens, device="cpu").reshape(-1)
    positions = ((ids == model.image_token_id) | (ids == model.video_token_id)).nonzero().flatten()
    expected = []
    for item in media:
        t, h, w = item["grid"]
        token_id = model.image_token_id if item["modality"] == "image" else model.video_token_id
        expected.extend([token_id] * (t * h * w // 4))
    if not torch.equal(ids[positions], ids.new_tensor(expected)):
        raise ValueError("Visual replay placeholder count or modality order does not match the sample")
    return positions


def _replay_decoder_input(model: Any, batch: dict[str, Any], features: torch.Tensor) -> torch.Tensor:
    """Merge frozen features into the differentiable word stream before the native SP scatter."""
    tokens = batch["tokens"]
    if tokens.ndim != 2 or tokens.size(0) != 1:
        raise ValueError("Visual replay expects a packed THD input")
    positions = batch["mm_replay_positions"]
    starts = batch["packed_seq_params"].cu_seqlens_q_cpu[: len(positions)]
    rows = torch.cat([idx + start for idx, start in zip(positions, starts, strict=True)])
    if features.shape != (rows.numel(), model.config.hidden_size) or features.dtype != torch.bfloat16:
        raise ValueError("Visual replay embedding shape or dtype does not match the packed media")
    words = model._token_embedding(input_ids=tokens, position_ids=None)
    if words.shape != (tokens.numel(), 1, model.config.hidden_size):
        raise ValueError("Visual replay requires unsharded token embeddings")
    return words.index_copy(0, rows.to(words.device, non_blocking=True), features.to(words.dtype).unsqueeze(1))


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
        raise ValueError("MM replay requires a vision config without DeepStack outputs")
    if model.config.hidden_size not in (2048, 2560) or model.config.context_parallel_size != 1:
        raise ValueError("MM replay requires supported visual width (2048 or 2560) and CP1")

    if _supports_decoder_input(model):
        # The conditional vision hook must skip dummy forwards on text-only ranks too.
        model._relax_mm_replay_installed = True
        return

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
        or replay.embeddings.shape[1] not in (2048, 2560)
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
        self.device = make_current_torch_device() if self.enabled else torch.device("cpu")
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
        # Check placeholders after validating all manifests and before acquiring any leases.
        # Hybrid training reuses the positions when it merges these mini-batches.
        host_tokens = batch.pop("mm_replay_tokens_cpu", None)
        if host_tokens is not None and _supports_decoder_input(model):
            batch["mm_replay_positions"] = [
                _media_positions(model, tokens, refs["mm_embedding"]["media"])
                for tokens, refs in zip(host_tokens, batch["rollout_replay_refs"], strict=True)
            ]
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

    def _load_missing(self, refs: list[ReplayRef]) -> list[torch.Tensor]:
        from ..mm_embedding import read_mm_embeddings

        error = None
        if self.tp_rank == 0:
            started = perf_counter()
            try:
                leases = [self._leases_by_record[ref.record] for ref in refs]
                tensors = read_mm_embeddings(self.store, refs, leases, device=self.device)
            except Exception as exc:
                error = exc
            self.metrics["read_cpu_seconds"] += perf_counter() - started
        else:
            tensors = [torch.empty((ref.rows, ref.topk), device=self.device, dtype=torch.bfloat16) for ref in refs]
        # No rank updates its cache or enters a payload collective on a failed read.
        self._check_source_error(error)
        if self.tp_rank == 0:
            self.metrics["read_bytes"] += sum(tensor.nbytes for tensor in tensors)
        if self.tp_size > 1:
            started = perf_counter()
            for tensor in tensors:
                dist.broadcast(tensor, src=self.tp_source, group=self.tp)
            self.metrics["tp_broadcast_cpu_seconds"] += perf_counter() - started
        return tensors

    def load(self, media: list[dict[str, Any]]) -> torch.Tensor:
        refs = [ReplayRef.from_dict(entry["ref"]) for entry in media]
        # Retain this microbatch's hits even if admitting new media evicts them.
        resolved = {ref.record: self.cache[ref.record] for ref in refs if ref.record in self.cache}
        missing = {ref.record: ref for ref in refs if ref.record not in resolved}
        if missing:
            tensors = self._load_missing(list(missing.values()))
            resolved.update(zip(missing, tensors, strict=True))
        self.metrics["cache_misses"] += len(missing)
        self.metrics["cache_hits"] += len(refs) - len(missing)

        outputs = []
        for ref in refs:
            tensor = resolved[ref.record]
            outputs.append(tensor)
            if ref.record in self.cache:
                self.cache.move_to_end(ref.record)
            elif tensor.nbytes <= self.capacity_bytes:
                while self.cache_bytes + tensor.nbytes > self.capacity_bytes:
                    _, removed = self.cache.popitem(last=False)
                    self.metrics["cache_evictions"] += 1
                    self.cache_bytes -= removed.nbytes
                self.cache[ref.record] = tensor
                self.cache_bytes += tensor.nbytes
                self.metrics["cache_peak_bytes"] = max(self.metrics["cache_peak_bytes"], self.cache_bytes)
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
    if media:
        inputs = batch.get("multimodal_train_inputs")
        if inputs is None:
            raise ValueError("MM replay requires retained visual layout metadata")
        features = reader.load(media)
        model = _model_module(model_chunk)
        if _supports_decoder_input(model):
            inputs["decoder_input"] = _replay_decoder_input(model, batch, features)
        else:
            inputs[_INPUT_KEY] = VisionReplayInput(features, tuple(media))
    elif grids := batch.get("multimodal_train_inputs"):
        if any(key in grids and grids[key].shape[0] for key in ("image_grid_thw", "video_grid_thw")):
            raise ValueError("Visual inputs have no MM replay references")
    batch.pop("mm_replay_positions", None)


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
