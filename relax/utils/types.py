# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch

from relax.utils.agentic_obs.records import UNASSIGNED_SAMPLE_EXPORT_ID
from relax.utils.logging_utils import get_logger
from relax.utils.sampling_mask import RolloutSamplingMask


if TYPE_CHECKING:
    import numpy as np


logger = get_logger(__name__)
_PREFIX_CACHE_WARNED_REASONS: set[str] = set()


def _warn_prefix_cache_once(reason: str) -> None:
    if reason not in _PREFIX_CACHE_WARNED_REASONS:
        _PREFIX_CACHE_WARNED_REASONS.add(reason)
        logger.warning("Skipping prefix cache attribution: %s", reason)


def _cache_count(value: Any) -> int | None:
    if value is None:
        return 0
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


_SPEC_TOKEN_COUNT_KEYS = (
    ("spec_num_correct_drafts", "spec_num_proposed_drafts"),
    ("spec_accepted_drafts", "spec_proposed_drafts"),
    ("spec_accept_token_num", "spec_draft_token_num"),
)


_SPEC_FIELDS = ("spec_accept_token_num", "spec_draft_token_num", "spec_verify_ct", "completion_token_num")


class _SpecCoverage(Enum):
    EMPTY = "empty"


def get_spec_counts(meta_info: dict[str, Any]) -> dict[str, int | None]:
    """Read counters without confusing missing observations with zero."""
    accept_key, draft_key = _SPEC_TOKEN_COUNT_KEYS[0]
    for keys in _SPEC_TOKEN_COUNT_KEYS:
        if any(key in meta_info for key in keys):
            accept_key, draft_key = keys
            break
    values = (
        meta_info.get(accept_key),
        meta_info.get(draft_key),
        meta_info.get("spec_verify_ct"),
        meta_info.get("completion_tokens"),
    )
    return {
        key: value if isinstance(value, int) and value >= 0 else None
        for key, value in zip(_SPEC_FIELDS, values, strict=True)
    }


@dataclass(frozen=True)
class WeightVersionSpan:
    """One backend generate attempt's committed tokens annotated with the
    engine's weight version at generation time.

    Coordinates are relative to the resp node's ``train_token_delta`` (the
    flattening into whole-response indices happens in ``build_sample``).
    ``version`` is None when the engine did not report a version; unknown
    versions are reported explicitly and never coerced to 0 or "latest".
    """

    version: str | None
    token_start: int
    token_end: int
    attempt_seq: int


@dataclass
class Sample:
    """The sample generated."""

    group_index: int | None = None
    index: int | None = None
    # prompt
    prompt: str | list[dict[str, str]] = ""
    prompt_token_ids: list[int] | None = None  # Native prompt IDs before multimodal expansion or generation.
    tokens: list[int] = field(default_factory=list)
    rollout_tokens: list[int] = field(default_factory=list)
    multimodal_inputs: dict[str, Any] | None = None  # raw multimodal data, e.g. images, videos, etc.
    multimodal_train_inputs: dict[str, Any] | None = None  # processed multimodal data, e.g. pixel_values, etc.
    # response
    response: str = ""
    response_length: int = 0
    label: str | None = None
    reward: float | dict[str, Any] | None = None
    custom_advantage: float | list[float] | list[list[float]] | None = None
    loss_mask: list[int] | None = None
    weight_versions: list[str] = field(default_factory=list)
    weight_version_spans: list[WeightVersionSpan] = field(default_factory=list)
    rollout_log_probs: list[float] | None = None  # Log probabilities from rollout engine
    rollout_topk_token_ids: np.ndarray | None = None  # [response_length, K], int32; -1 pads observations
    rollout_topk_log_probs: np.ndarray | None = None  # [response_length, K], float32; generation-time log-q
    rollout_topk_support_complete: np.ndarray | None = None  # [response_length], bool; verified sampler coverage
    rollout_routed_experts: np.ndarray | None = None  # [seq_len - 1, num_layers, topk]
    rollout_replay_refs: dict[str, Any] | None = None
    remove_sample: bool = False
    abort_count: int = 0  # Number of times this sample has been aborted

    teacher_log_probs: list[float] | None = None
    student_topk_token_ids: np.ndarray | None = None
    student_topk_log_probs: np.ndarray | None = None
    teacher_at_student_topk_log_probs: np.ndarray | None = None
    teacher_topk_token_ids: np.ndarray | None = None
    teacher_topk_log_probs: np.ndarray | None = None
    student_at_teacher_topk_log_probs: np.ndarray | None = None

    opd_topk_token_ids: list[np.ndarray] | None = None  # [R, K] or [R, max_K'](union pad)
    opd_topk_student_log_probs: list[np.ndarray] | None = None
    opd_topk_teacher_log_probs: list[np.ndarray] | None = None
    opd_topk_ksz: np.ndarray | None = None  # [only union]

    teacher_prompt: str | list[dict[str, str]] | None = None
    teacher_multimodal_inputs: dict[str, Any] | None = None
    teacher_tokens: list[int] | None = None  # expanded teacher_prompt_tokens + response_tokens
    teacher_rollout_tokens: list[int] | None = None  # collapsed teacher prompt + the same response tokens
    teacher_prompt_length: int | None = None  # number of teacher prompt tokens in teacher_tokens (expanded)
    teacher_image_data: dict[str, list] | None = None  # base64-encoded teacher media for SGLang payload

    class Status(Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"
        # Indicates a recoverable or non-critical failure during generation (e.g., tool call failure,
        # external API error, parsing error). Unlike ABORTED, FAILED samples may still contain partial
        # valid output and can be retried or handled gracefully.
        FAILED = "failed"

    status: Status = Status.PENDING

    metadata: dict = field(default_factory=dict)
    generate_function_path: str | None = None
    # metadata used during training, e.g., what loss to use for this sample.
    train_metadata: dict | None = None

    # Session affinity key for consistent_hashing and manual routing without a prompt group.
    session_id: str | None = None

    # Join key for agentic observability: stamped by the owning SessionShard at
    # export time and carried unchanged through reward, transfer and training so
    # the JSONL streams under --dump-agentic-obs can be joined. -1 means
    # "not an agentic export" (see relax.utils.agentic_obs.records).
    sample_export_id: int = UNASSIGNED_SAMPLE_EXPORT_ID
    agentic_group_id: str | None = None
    agentic_event_seq: int = 0
    agentic_terminal: bool = False
    # Immutable source snapshot shared by replicas; never sent through TQ.
    agentic_prompt_source: dict[str, Any] | None = None

    non_generation_time: float = 0.0  # time spent in non-generation steps
    rollout_sampling_mask: RolloutSamplingMask | None = None

    @property
    def response_key(self) -> int | str | None:
        return self.index if self.index is not None else self.session_id

    @dataclass
    class SpecInfo:
        spec_accept_token_num: int = 0
        spec_draft_token_num: int = 0
        spec_verify_ct: int = 0
        completion_token_num: int = 0
        # None means a legacy dump with unknown coverage. EMPTY has no attempts yet.
        missing_fields: list[str] | _SpecCoverage | None = _SpecCoverage.EMPTY

        @property
        def is_empty(self) -> bool:
            """Whether no backend attempt has contributed to this
            accumulator."""
            return self.missing_fields is _SpecCoverage.EMPTY

        def _missing_counter_names(self) -> list[str] | tuple[str, ...]:
            if self.missing_fields is None:
                return _SPEC_FIELDS
            if self.missing_fields is _SpecCoverage.EMPTY:
                return ()
            return self.missing_fields

        def add(self, meta_info: dict) -> None:
            """Accumulate one backend attempt, retaining incomplete fields."""
            counts = get_spec_counts(meta_info)
            missing = set(self._missing_counter_names())
            for key, value in counts.items():
                if value is None:
                    missing.add(key)
                else:
                    setattr(self, key, getattr(self, key) + value)
            self.missing_fields = sorted(missing)

        def merge(self, other: Sample.SpecInfo) -> None:
            """Merge accumulated counts without promoting partial sums to
            observations."""
            if other.missing_fields is _SpecCoverage.EMPTY:
                return
            missing = set(self._missing_counter_names()).union(other._missing_counter_names())
            for key in _SPEC_FIELDS:
                setattr(self, key, getattr(self, key) + getattr(other, key))
            self.missing_fields = sorted(missing)

        def observed_counts(self) -> dict[str, int | None]:
            """Return complete counters; None denotes unknown or partial
            values."""
            missing = self.missing_fields if isinstance(self.missing_fields, list) else _SPEC_FIELDS
            return {key: None if key in missing else getattr(self, key) for key in _SPEC_FIELDS}

        def to_dict(self) -> dict[str, Any]:
            data = {key: getattr(self, key) for key in _SPEC_FIELDS}
            if self.missing_fields is _SpecCoverage.EMPTY:
                data["missing_fields"] = None
            elif self.missing_fields is not None:
                data["missing_fields"] = list(self.missing_fields)
            return data

        @staticmethod
        def from_dict(data: dict) -> Sample.SpecInfo:
            info = Sample.SpecInfo()
            missing = data.get("missing_fields")
            for key in _SPEC_FIELDS:
                value = data.get(key)
                if isinstance(value, int) and value >= 0:
                    setattr(info, key, value)
                elif missing is not None:
                    missing = [*missing, key]
            if "missing_fields" not in data:
                info.missing_fields = None
            elif missing is not None:
                info.missing_fields = sorted(set(missing))
            return info

    spec_info: SpecInfo = field(default_factory=SpecInfo)
    spec_generations: list[dict[str, Any]] | None = None

    @dataclass
    class PrefixCacheInfo:
        cached_tokens: int = 0
        total_prompt_tokens: int = 0
        device_cached_tokens: int = 0
        host_cached_tokens: int = 0
        storage_cached_tokens: int = 0

        @property
        def prefix_cache_hit_rate(self) -> float:
            return self.cached_tokens / self.total_prompt_tokens if self.total_prompt_tokens > 0 else 0.0

        @staticmethod
        def parse_nonnegative_int(value: Any) -> int:
            return _cache_count(value) or 0

        @classmethod
        def parse_meta_info(cls, meta_info: Mapping[str, Any] | None) -> dict[str, int]:
            """Attribute one backend attempt before summing across retries or turns."""
            if not isinstance(meta_info, Mapping):
                return cls().to_dict()
            cached = _cache_count(meta_info.get("cached_tokens"))
            prompt = _cache_count(meta_info.get("prompt_tokens"))
            out = cls(cached_tokens=cached or 0, total_prompt_tokens=prompt or 0).to_dict()
            if cached is None or prompt is None:
                _warn_prefix_cache_once("invalid token totals")
                return out
            if not cached:
                return out

            details = meta_info.get("cached_tokens_details")
            if cached > prompt:
                _warn_prefix_cache_once("cached_tokens exceeds prompt_tokens")
                return out
            if details is None:
                _warn_prefix_cache_once("missing cached_tokens_details")
                return out
            if not isinstance(details, Mapping):
                _warn_prefix_cache_once("invalid cached_tokens_details type")
                return out

            device = _cache_count(details.get("device"))
            host = _cache_count(details.get("host"))
            storage = _cache_count(details.get("storage"))
            # A future tier must not silently count as complete attribution.
            unknown = any(
                key not in {"device", "host", "storage", "storage_backend"}
                and isinstance(value, int)
                and not isinstance(value, bool)
                and value != 0
                for key, value in details.items()
            )
            if unknown or device is None or host is None or storage is None or device + host + storage != cached:
                _warn_prefix_cache_once("invalid or inconsistent cached_tokens_details")
                return out
            out.update(device_cached_tokens=device, host_cached_tokens=host, storage_cached_tokens=storage)
            return out

        def add(self, meta_info: dict) -> None:
            for key, value in self.parse_meta_info(meta_info).items():
                setattr(self, key, getattr(self, key) + value)

        def to_dict(self) -> dict[str, int]:
            return {
                "cached_tokens": self.cached_tokens,
                "total_prompt_tokens": self.total_prompt_tokens,
                "device_cached_tokens": self.device_cached_tokens,
                "host_cached_tokens": self.host_cached_tokens,
                "storage_cached_tokens": self.storage_cached_tokens,
            }

        @classmethod
        def from_dict(cls, data: Mapping[str, Any] | None) -> Sample.PrefixCacheInfo:
            if not isinstance(data, Mapping):
                return cls()
            info = cls(**{key: cls.parse_nonnegative_int(data.get(key)) for key in cls.__dataclass_fields__})
            # Saved samples may combine attributed and unattributed attempts.
            attributed = info.device_cached_tokens + info.host_cached_tokens + info.storage_cached_tokens
            if attributed > min(info.cached_tokens, info.total_prompt_tokens):
                return cls(cached_tokens=info.cached_tokens, total_prompt_tokens=info.total_prompt_tokens)
            return info

    prefix_cache_info: PrefixCacheInfo = field(default_factory=PrefixCacheInfo)

    def to_dict(self):
        value = self.__dict__.copy()
        mask = value.pop("rollout_sampling_mask", None)
        if mask is not None:
            value["rollout_sampling_mask"] = {"ids": mask.ids.tolist(), "offsets": mask.offsets.tolist()}
        value["status"] = self.status.value
        value["spec_info"] = self.spec_info.to_dict()
        value["prefix_cache_info"] = self.prefix_cache_info.to_dict()
        value["weight_version_spans"] = [
            {
                "version": span.version,
                "token_start": span.token_start,
                "token_end": span.token_end,
                "attempt_seq": span.attempt_seq,
            }
            for span in self.weight_version_spans
        ]
        return value

    @staticmethod
    def from_dict(data: dict):
        data = dict(data)
        if isinstance(data.get("rollout_sampling_mask"), dict):
            data["rollout_sampling_mask"] = RolloutSamplingMask(**data["rollout_sampling_mask"])
        data["status"] = Sample.Status(data["status"])
        data["spec_info"] = Sample.SpecInfo.from_dict(data.get("spec_info", {}))
        data["prefix_cache_info"] = Sample.PrefixCacheInfo.from_dict(data.get("prefix_cache_info") or {})
        data["weight_version_spans"] = [
            WeightVersionSpan(**span) if isinstance(span, dict) else span
            for span in data.get("weight_version_spans", [])
        ]

        field_names = set(Sample.__dataclass_fields__.keys())
        init_data = {k: v for k, v in data.items() if k in field_names}
        sample = Sample(**init_data)

        for key, value in data.items():
            if key not in field_names:
                setattr(sample, key, value)

        return sample

    def get_reward_value(self, args) -> float:
        return self.reward if not args.reward_key else self.reward[args.reward_key]

    @property
    def effective_response_length(self):
        return sum(self.loss_mask) if self.loss_mask is not None else self.response_length

    def update_from_meta_info(self, args, meta_info: dict):
        """Update the sample with new information from meta_info returned by
        the rollout engine.

        And extract
        """
        finish_type = meta_info["finish_reason"]["type"]
        empty_abort = finish_type == "abort" and meta_info.get("completion_tokens") == 0
        if args.sglang_speculative_algorithm and not empty_abort:
            # cannot directly use spec info from sglang because of partial rollout.
            self.spec_info.add(meta_info=meta_info)

        # Collect prefix cache statistics
        self.prefix_cache_info.add(meta_info=meta_info)

        if "weight_version" in meta_info:
            self.weight_versions.append(meta_info["weight_version"])

        match finish_type:
            case "length":
                self.status = Sample.Status.TRUNCATED
            case "abort":
                self.status = Sample.Status.ABORTED
            case "stop":
                self.status = Sample.Status.COMPLETED


@dataclass(frozen=True)
class ParamInfo:
    name: str
    dtype: torch.dtype
    shape: torch.Size
    attrs: dict
    size: int
    src_rank: int


# A dict-based batch produced along the rollout -> training path
# In Megatron backend, several fields are converted to torch.Tensor lists on GPU
# before being consumed by data iterators (see megatron_utils.actor._get_rollout_data).
RolloutBatch = dict[str, list[torch.Tensor] | list[int] | list[float] | list[str]]

SFTBatch = dict[str, list[torch.Tensor] | list[int] | list[str] | dict | None]
"""SFT 训练 batch 的 dict alias。

Required keys（producer 必须填、consumer 必读）:
    - "input_ids":        list[torch.Tensor]    # packed token IDs，每条样本一个 1D tensor
    - "position_ids":     list[torch.Tensor]    # 每个 sample 的 position id
    - "loss_mask":        list[torch.Tensor]    # 1=参与 loss（assistant token），0=不参与
    - "cu_seqlens":       list[torch.Tensor]    # packing 边界，shape=(num_samples_in_pack+1,) int32
    - "total_lengths":    list[int]             # 每个 pack 的总 token 数（含 padding）
    - "response_lengths": list[int]             # 每个 pack 的 assistant token 数（用于 metric）
    - "metadata":         list[dict]            # sample-level 元信息（source_dataset、原始行号等）

Optional keys:
    - "multimodal_inputs":       list[dict] | None  # 图像/视频/音频特征（非多模态时为 None）
    - "multimodal_train_inputs": list[dict] | None  # processor_pool 处理后的可入模张量
"""


@dataclass
class MultimodalType:
    name: str  # Type identifier used in message content (e.g., "image")
    placeholder: str  # Placeholder token in conversation messages (e.g., "<image>")


class MultimodalTypes:
    IMAGE = MultimodalType(name="image", placeholder="<image>")
    VIDEO = MultimodalType(name="video", placeholder="<video>")
    AUDIO = MultimodalType(name="audio", placeholder="<audio>")

    @classmethod
    def all(cls) -> list[MultimodalType]:
        return [cls.IMAGE, cls.VIDEO, cls.AUDIO]

    @classmethod
    def get(cls, name: str) -> MultimodalType | None:
        return next((m for m in cls.all() if m.name == name), None)
