# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import torch

from relax.utils.agentic_obs.records import UNASSIGNED_SAMPLE_EXPORT_ID


_SPEC_TOKEN_COUNT_KEYS = (
    ("spec_num_correct_drafts", "spec_num_proposed_drafts"),
    ("spec_accepted_drafts", "spec_proposed_drafts"),
    ("spec_accept_token_num", "spec_draft_token_num"),
)


def get_spec_token_counts(meta_info: dict[str, Any]) -> tuple[int, int]:
    """Extract speculative decoding counts across SGLang metadata versions."""
    for accept_key, draft_key in _SPEC_TOKEN_COUNT_KEYS:
        if accept_key in meta_info and draft_key in meta_info:
            return int(meta_info.get(accept_key, 0) or 0), int(meta_info.get(draft_key, 0) or 0)
    return 0, 0


# Counter fields of ``Sample.SpecInfo`` and of every per-node record it exports.
SPEC_COUNTER_KEYS = (
    "spec_accept_token_num",
    "spec_draft_token_num",
    "spec_verify_ct",
    "completion_token_num",
)


def normalize_spec_counter_values(counters: dict[str, Any]) -> dict[str, int]:
    """Keep known non-negative integer counters, including explicit zeros."""
    normalized: dict[str, int] = {}
    for key in SPEC_COUNTER_KEYS:
        value = counters.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            count = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if count >= 0 and (isinstance(value, str) or value == count):
            normalized[key] = count
    return normalized


def get_spec_counter_values(meta_info: dict[str, Any]) -> dict[str, int]:
    """Normalize backend aliases without replacing missing counters with
    zero."""
    counters = {
        "spec_verify_ct": meta_info.get("spec_verify_ct"),
        "completion_token_num": meta_info.get("completion_tokens"),
    }
    for accept_key, draft_key in _SPEC_TOKEN_COUNT_KEYS:
        if accept_key in meta_info or draft_key in meta_info:
            counters["spec_accept_token_num"] = meta_info.get(accept_key)
            counters["spec_draft_token_num"] = meta_info.get(draft_key)
            break
    return normalize_spec_counter_values(counters)


def accumulate_spec_counter_values(previous: dict[str, int] | None, counters: dict[str, int]) -> dict[str, int]:
    """Sum only fields reported by every attempt of a generation request."""
    if previous is None:
        return dict(counters)
    return {key: previous[key] + counters[key] for key in SPEC_COUNTER_KEYS if key in previous and key in counters}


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

    @property
    def response_key(self) -> int | str | None:
        return self.index if self.index is not None else self.session_id

    @dataclass
    class SpecInfo:
        spec_accept_token_num: int = 0
        spec_draft_token_num: int = 0
        spec_verify_ct: int = 0
        completion_token_num: int = 0
        # Counters of every submitted generation node, keyed by node identity (the
        # agentic rollout request id). A submitted node whose backend reported no
        # counters keeps an empty record, so coverage can tell an explicit zero apart
        # from a missing report.
        nodes: dict[str, dict[str, int]] = field(default_factory=dict)
        # Whether the totals above come from a backend report. Non-agentic rollouts
        # carry no node identity and rely on this flag instead. ``None`` marks totals
        # deserialized from a dump written before this flag existed.
        counts_reported: bool | None = False
        # None supports callers that explicitly mark all integer totals as reported.
        # Serialized records preserve the exact known fields through JSON round trips.
        available_counters: list[str] | None = None

        @property
        def spec_accept_rate(self) -> float:
            return self.spec_accept_token_num / self.spec_draft_token_num if self.spec_draft_token_num > 0 else 0.0

        @property
        def spec_accept_length(self) -> float:
            return self.completion_token_num / self.spec_verify_ct if self.spec_verify_ct > 0 else 0.0

        def counter_values(self) -> dict[str, int]:
            """Return totals whose availability is known, without inventing
            zeros."""
            keys = self.available_counters
            if keys is None:
                keys = SPEC_COUNTER_KEYS if self.counts_reported is not False else ()
            return normalize_spec_counter_values({key: getattr(self, key) for key in keys})

        def add(self, meta_info: dict[str, Any]) -> None:
            counters = get_spec_counter_values(meta_info)
            previous = (
                self.counter_values()
                if self.available_counters is not None or self.counts_reported is not False
                else None
            )
            known_totals = accumulate_spec_counter_values(previous, counters)
            for key, value in counters.items():
                setattr(self, key, getattr(self, key) + value)
            self.available_counters = list(known_totals)
            self.counts_reported = any(key != "completion_token_num" for key in known_totals)

        def to_dict(self) -> dict[str, Any]:
            return {
                "spec_accept_token_num": self.spec_accept_token_num,
                "spec_draft_token_num": self.spec_draft_token_num,
                "spec_verify_ct": self.spec_verify_ct,
                "completion_token_num": self.completion_token_num,
                "nodes": {node_key: dict(record) for node_key, record in self.nodes.items()},
                "counts_reported": self.counts_reported,
                "available_counters": None if self.available_counters is None else list(self.available_counters),
            }

        @staticmethod
        def from_dict(data: dict[str, Any] | None) -> "Sample.SpecInfo":
            data = data or {}
            info = Sample.SpecInfo()
            counters = normalize_spec_counter_values(data)
            for key, value in counters.items():
                setattr(info, key, value)
            # Dumps written before node identities were exported carry neither key.
            info.nodes = {
                str(node_key): normalize_spec_counter_values(dict(record or {}))
                for node_key, record in (data.get("nodes") or {}).items()
            }
            counts_reported = data.get("counts_reported")
            info.counts_reported = None if counts_reported is None else bool(counts_reported)
            available = data.get("available_counters")
            if "available_counters" in data and available is None and info.counts_reported is False:
                # A fresh Sample has not seen an attempt. An empty list instead
                # means an earlier attempt made every field unavailable.
                info.available_counters = None
                return info
            if available is None:
                available = counters if info.counts_reported is not False else ()
            info.available_counters = [key for key in SPEC_COUNTER_KEYS if key in available and key in counters]
            return info

    spec_info: SpecInfo = field(default_factory=SpecInfo)

    @dataclass
    class PrefixCacheInfo:
        cached_tokens: int = 0
        total_prompt_tokens: int = 0

        @property
        def prefix_cache_hit_rate(self) -> float:
            return self.cached_tokens / self.total_prompt_tokens if self.total_prompt_tokens > 0 else 0.0

        def add(self, meta_info: dict):
            self.cached_tokens += meta_info.get("cached_tokens", 0)
            # new_tokens = input_tokens - cached_tokens
            self.total_prompt_tokens += meta_info.get("prompt_tokens", 0)

        def to_dict(self):
            return {
                "cached_tokens": self.cached_tokens,
                "total_prompt_tokens": self.total_prompt_tokens,
            }

        @staticmethod
        def from_dict(data: dict):
            info = Sample.PrefixCacheInfo()
            info.cached_tokens = data.get("cached_tokens", 0)
            info.total_prompt_tokens = data.get("total_prompt_tokens", 0)
            return info

    prefix_cache_info: PrefixCacheInfo = field(default_factory=PrefixCacheInfo)

    def to_dict(self):
        value = self.__dict__.copy()
        value["status"] = self.status.value
        value["spec_info"] = self.spec_info.to_dict()
        value["prefix_cache_info"] = self.prefix_cache_info.to_dict()
        return value

    @staticmethod
    def from_dict(data: dict):
        data = dict(data)
        data["status"] = Sample.Status(data["status"])
        spec_payload = data.get("spec_info")
        data["spec_info"] = (
            Sample.SpecInfo()
            if not spec_payload and data["status"] is Sample.Status.PENDING
            else Sample.SpecInfo.from_dict(spec_payload)
        )
        data["prefix_cache_info"] = Sample.PrefixCacheInfo.from_dict(data.get("prefix_cache_info", {}))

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
        if args.sglang_speculative_algorithm:
            # cannot directly use spec info from sglang because of partial rollout.
            self.spec_info.add(meta_info=meta_info)

        # Collect prefix cache statistics
        self.prefix_cache_info.add(meta_info=meta_info)

        if "weight_version" in meta_info:
            self.weight_versions.append(meta_info["weight_version"])

        match meta_info["finish_reason"]["type"]:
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
