# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Scoped cache keys, model profile registry, and pre-projector cache for MM
replay (V4 P1-G).

Extends Relax's existing frozen visual-embedding replay (`mm_embedding.py`) to:
1. Centralize supported visual-encoder profiles (Qwen3.5/3.8, Qwen3-VL, Qwen3-Omni,
   Keye-VL2) instead of hardcoding widths across validation / publisher / ref_data.
2. Support "frozen ViT + trainable projector" via pre-projector feature caching
   while keeping projector forward/backward and gradients intact.
3. Build deterministic 64-hex SHA-256 scoped cache keys incorporating media hash,
   grid geometry, model revision, preprocess version, stage, and policy namespace
   (isolating actor vs reference models and rejecting stochastic augmentations).
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Any


class MMReplayStage(str, Enum):
    """Feature extraction boundary cached by visual replay."""

    POST_PROJECTOR = "post_projector"  # Both vision encoder and projector/merger frozen.
    PRE_PROJECTOR = "pre_projector"  # Only vision encoder frozen; projector stays trainable.


@dataclass(frozen=True)
class MMReplayModelProfile:
    """Validated visual geometry profile for one multimodal model family."""

    model_type: str
    post_projector_widths: tuple[int, ...]
    pre_projector_widths: tuple[int, ...]
    spatial_merge_size: int = 2
    allow_deepstack: bool = False
    require_text_hidden_match: bool = True

    @property
    def post_projector_width(self) -> int:
        return self.post_projector_widths[0]

    @property
    def pre_projector_width(self) -> int:
        return self.pre_projector_widths[0]

    def widths_for_stage(self, stage: MMReplayStage) -> tuple[int, ...]:
        if stage == MMReplayStage.PRE_PROJECTOR:
            return self.pre_projector_widths
        return self.post_projector_widths


# Default registry preserving original Relax profiles (qwen4_exp, qwen3_5_moe)
# and extending coverage to additional Qwen3VL-compatible frozen-ViT families
# aligned with real HuggingFace checkpoint configs (e.g. Qwen4-35B-A3B, Qwen3.5-4B/9B).
DEFAULT_MM_MODEL_PROFILES: dict[str, MMReplayModelProfile] = {
    "qwen4_exp": MMReplayModelProfile(
        model_type="qwen4_exp",
        post_projector_widths=(2560,),
        pre_projector_widths=(1152,),
        spatial_merge_size=2,
        allow_deepstack=False,
    ),
    "qwen4_moe": MMReplayModelProfile(
        model_type="qwen4_moe",
        post_projector_widths=(2048,),
        pre_projector_widths=(1152,),
        spatial_merge_size=2,
        allow_deepstack=False,
    ),
    "qwen3_5_moe": MMReplayModelProfile(
        model_type="qwen3_5_moe",
        post_projector_widths=(2048,),
        pre_projector_widths=(1152,),
        spatial_merge_size=2,
        allow_deepstack=False,
    ),
    "qwen3_5": MMReplayModelProfile(
        model_type="qwen3_5",
        post_projector_widths=(2560, 4096),
        pre_projector_widths=(1024, 1152),
        spatial_merge_size=2,
        allow_deepstack=False,
    ),
    "qwen3_vl": MMReplayModelProfile(
        model_type="qwen3_vl",
        post_projector_widths=(2560, 3584, 4096),
        pre_projector_widths=(1024, 1280),
        spatial_merge_size=2,
        allow_deepstack=False,
    ),
}

_REGISTERED_PROFILES: dict[str, MMReplayModelProfile] = dict(DEFAULT_MM_MODEL_PROFILES)


def register_mm_model_profile(profile: MMReplayModelProfile) -> None:
    if (
        not profile.post_projector_widths
        or not profile.pre_projector_widths
        or any(w <= 0 for w in profile.post_projector_widths)
        or any(w <= 0 for w in profile.pre_projector_widths)
    ):
        raise ValueError("MM model profile widths must be non-empty and positive")
    if profile.spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    _REGISTERED_PROFILES[profile.model_type] = profile


def get_mm_model_profile(model_type: str | None) -> MMReplayModelProfile | None:
    if not model_type:
        return None
    return _REGISTERED_PROFILES.get(model_type)


def supported_mm_embedding_widths(*, stage: MMReplayStage | None = None) -> frozenset[int]:
    """Return registered visual embedding widths, optionally filtered by
    stage."""
    widths: set[int] = set()
    for profile in _REGISTERED_PROFILES.values():
        if stage is None or stage == MMReplayStage.POST_PROJECTOR:
            widths.update(profile.post_projector_widths)
        if stage is None or stage == MMReplayStage.PRE_PROJECTOR:
            widths.update(profile.pre_projector_widths)
    return frozenset(widths)


def resolve_mm_replay_stage(args: Any) -> MMReplayStage:
    """Resolve caching stage from freeze flags and trainable-projector opt-
    in."""
    freeze_vision = bool(getattr(args, "freeze_vision_model", False))
    freeze_proj = bool(getattr(args, "freeze_vision_projection", False))
    allow_trainable_proj = bool(getattr(args, "mm_replay_allow_trainable_projector", False))
    if freeze_vision and freeze_proj:
        return MMReplayStage.POST_PROJECTOR
    if freeze_vision and not freeze_proj and allow_trainable_proj:
        return MMReplayStage.PRE_PROJECTOR
    raise ValueError(
        "MM replay requires frozen vision model; trainable projector additionally requires "
        "--mm-replay-allow-trainable-projector"
    )


def uses_pre_projector_vision_cache(args: Any) -> bool:
    """Return True when actor-side frozen-ViT pre-projector caching is
    active."""
    if not getattr(args, "use_rollout_mm_embedding_replay", False):
        return False
    try:
        return resolve_mm_replay_stage(args) == MMReplayStage.PRE_PROJECTOR
    except ValueError:
        return False


def uses_rollout_mm_reference_replay(args: Any) -> bool:
    """Return True when SGLang->Megatron post-projector reference replay is
    active."""
    if not getattr(args, "use_rollout_mm_embedding_replay", False):
        return False
    return not uses_pre_projector_vision_cache(args)


def validate_mm_model_config(
    config: Any,
    *,
    stage: MMReplayStage = MMReplayStage.POST_PROJECTOR,
    allow_extended_models: bool = False,
) -> MMReplayModelProfile:
    """Validate HF model config against registered frozen-vision profiles."""
    model_type = getattr(config, "model_type", None)
    vision = getattr(config, "vision_config", None)
    text = getattr(config, "text_config", config)

    if not allow_extended_models and model_type not in ("qwen4_exp", "qwen3_5_moe"):
        raise ValueError("requires a supported multimodal Qwen3.5 or Qwen3.8 checkpoint")

    profile = get_mm_model_profile(model_type)
    if profile is None or vision is None:
        raise ValueError(f"unsupported multimodal checkpoint model_type={model_type!r}")

    if getattr(vision, "spatial_merge_size", None) != profile.spatial_merge_size:
        raise ValueError(
            f"requires spatial_merge_size={profile.spatial_merge_size}, "
            f"got {getattr(vision, 'spatial_merge_size', None)}"
        )
    if not profile.allow_deepstack and getattr(vision, "deepstack_visual_indexes", None):
        raise ValueError("requires R4 embeddings without DeepStack")

    if stage == MMReplayStage.POST_PROJECTOR:
        out_width = getattr(vision, "out_hidden_size", None)
        text_width = getattr(text, "hidden_size", None)
        if out_width not in profile.post_projector_widths or (
            profile.require_text_hidden_match and text_width != out_width
        ):
            raise ValueError(
                f"requires visual out_hidden_size in {profile.post_projector_widths} "
                f"and matching text hidden_size for {model_type}, got out={out_width}, text={text_width}"
            )
    else:
        vision_hidden = getattr(vision, "hidden_size", None) or getattr(vision, "embed_dim", None)
        if vision_hidden not in profile.pre_projector_widths:
            raise ValueError(
                f"pre-projector replay requires vision hidden_size in {profile.pre_projector_widths} "
                f"for {model_type}, got {vision_hidden}"
            )

    return profile


@dataclass(frozen=True)
class MMCacheKeySpec:
    """Full provenance specification for a reusable frozen-vision feature
    entry."""

    media_hash: str
    modality: str
    grid: tuple[int, int, int]
    stage: MMReplayStage = MMReplayStage.POST_PROJECTOR
    namespace: str = "actor"
    model_revision: str = "default"
    preprocess_version: str = "v1"
    augmentation_tag: str = "none"
    stochastic_augmentation: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.media_hash, str)
            or len(self.media_hash) != 64
            or any(c not in "0123456789abcdef" for c in self.media_hash)
        ):
            raise ValueError("media_hash must be a 64-char lowercase hex SHA-256 string")
        if self.modality not in ("image", "video"):
            raise ValueError(f"unsupported modality: {self.modality!r}")
        if len(self.grid) != 3 or any(type(n) is not int or n <= 0 for n in self.grid):
            raise ValueError(f"invalid media grid: {self.grid!r}")
        if not self.namespace or not self.model_revision or not self.preprocess_version:
            raise ValueError("namespace, model_revision, and preprocess_version must be non-empty")


def build_scoped_media_key(spec: MMCacheKeySpec) -> str:
    """Derive a deterministic 64-hex scoped key compatible with MM replay
    envelopes.

    Rejects inputs with non-deterministic stochastic augmentation so stale or
    mismatched visual features are never reused.
    """
    if spec.stochastic_augmentation:
        raise ValueError("Cannot cache visual embeddings when stochastic_augmentation is enabled")

    payload = {
        "v": 1,
        "media_hash": spec.media_hash,
        "modality": spec.modality,
        "grid": list(spec.grid),
        "stage": spec.stage.value,
        "namespace": spec.namespace,
        "model_revision": spec.model_revision,
        "preprocess_version": spec.preprocess_version,
        "augmentation_tag": spec.augmentation_tag,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class _CacheRecord:
    key: str
    namespace: str
    payload: Any
    nbytes: int
    active_leases: set[str]


class PreProjectorEmbeddingCache:
    """Lease-safe, byte-bounded LRU cache for frozen-ViT pre-projector
    features.

    - Isolates namespaces (e.g., ``actor`` vs ``ref``) via scoped keys.
    - Never evicts entries that still have active leases.
    - Keeps projector execution and autograd completely outside the cache so
      trainable projector parameters continue to receive exact gradients.
    """

    def __init__(self, *, max_bytes: int) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = max_bytes
        self._records: OrderedDict[str, _CacheRecord] = OrderedDict()
        self._used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def __len__(self) -> int:
        return len(self._records)

    def acquire(self, spec: MMCacheKeySpec, lease_id: str) -> Any | None:
        key = build_scoped_media_key(spec)
        rec = self._records.get(key)
        if rec is None:
            self.misses += 1
            return None
        self.hits += 1
        rec.active_leases.add(lease_id)
        self._records.move_to_end(key)
        return rec.payload

    def put_and_acquire(
        self,
        spec: MMCacheKeySpec,
        payload: Any,
        *,
        nbytes: int,
        lease_id: str,
    ) -> str:
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        if nbytes > self.max_bytes:
            raise MemoryError(f"entry size ({nbytes} bytes) exceeds cache max_bytes ({self.max_bytes})")

        key = build_scoped_media_key(spec)
        existing = self._records.get(key)
        if existing is not None:
            existing.active_leases.add(lease_id)
            self._records.move_to_end(key)
            return key

        self._evict_until_fits(nbytes)
        self._records[key] = _CacheRecord(
            key=key,
            namespace=spec.namespace,
            payload=payload,
            nbytes=nbytes,
            active_leases={lease_id},
        )
        self._used_bytes += nbytes
        return key

    def release(self, key: str, lease_id: str) -> None:
        rec = self._records.get(key)
        if rec is not None:
            rec.active_leases.discard(lease_id)

    def clear_namespace(self, namespace: str) -> int:
        """Evict all unleased entries belonging to ``namespace``."""
        removed = 0
        for key in list(self._records.keys()):
            rec = self._records[key]
            if rec.namespace == namespace and not rec.active_leases:
                del self._records[key]
                self._used_bytes -= rec.nbytes
                removed += 1
        return removed

    def _evict_until_fits(self, incoming_bytes: int) -> None:
        if self._used_bytes + incoming_bytes <= self.max_bytes:
            return
        for key in list(self._records.keys()):
            if self._used_bytes + incoming_bytes <= self.max_bytes:
                return
            rec = self._records[key]
            if rec.active_leases:
                continue
            del self._records[key]
            self._used_bytes -= rec.nbytes
            self.evictions += 1
        if self._used_bytes + incoming_bytes > self.max_bytes:
            raise MemoryError(
                f"insufficient unleased cache space for {incoming_bytes} bytes "
                f"(used={self._used_bytes}, max={self.max_bytes})"
            )

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._records),
            "used_bytes": self._used_bytes,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total if total > 0 else 0.0,
            "evictions": self.evictions,
        }
