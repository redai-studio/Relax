# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Generation settings included in the durable run identity."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from examples.specforge.config import AgentSparkConfig


class RejectedCompletion(ValueError):
    """A request or response to skip during regeneration."""


@dataclass(frozen=True)
class GenerationConfig:
    profile: str
    target_model_path: str
    model_revision: str
    reasoning: str = "save"
    history_reasoning: str | None = None
    reasoning_effort: str = "high"
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    max_new_tokens: int | None = 32768
    max_length: int | None = None
    seed: int = 42
    agentspark: AgentSparkConfig | None = None
    trust_remote_code: bool = True

    def __post_init__(self) -> None:
        if self.agentspark is not None and (self.profile != "kimi-k3-dflash" or self.drop_history_reasoning):
            raise ValueError("AgentSpark requires kimi-k3-dflash with preserved history")
        if self.profile not in ("qwen-dflash", "kimi-k3-dflash", "deepseek-v4-dspark"):
            raise ValueError("Unknown generation profile")
        if not self.target_model_path.strip() or not self.model_revision.strip():
            raise ValueError("target_model_path and model_revision must be nonempty")
        if self.reasoning not in ("save", "disable"):
            raise ValueError("reasoning must be save or disable")
        if self.history_reasoning not in (None, "preserve", "drop"):
            raise ValueError("history_reasoning must be preserve or drop")
        if self.reasoning_effort not in ("high", "max"):
            raise ValueError("reasoning_effort must be high or max")
        if self.max_length is not None and self.max_length <= 8:
            raise ValueError("max_length must exceed the 8-token safety margin")
        if self.max_new_tokens is not None and (
            self.max_new_tokens < 1 or (self.max_length is not None and self.max_length <= self.max_new_tokens)
        ):
            raise ValueError("max_length must exceed positive max_new_tokens")
        if self.max_new_tokens is None and self.max_length is None:
            raise ValueError("auto max_new_tokens requires an explicit max_length")
        if not all(
            math.isfinite(value)
            for value in (self.temperature, self.top_p, self.repetition_penalty, self.presence_penalty)
        ):
            raise ValueError("Sampling parameters must be finite")
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.repetition_penalty <= 0:
            raise ValueError("Invalid temperature, top_p or repetition_penalty")
        if self.top_k != -1 and self.top_k < 1:
            raise ValueError("top_k must be -1 or positive")
        if not -2 <= self.presence_penalty <= 2 or not 0 <= self.seed < 2**31:
            raise ValueError("Invalid presence_penalty or seed")

    @property
    def drop_history_reasoning(self) -> bool:
        return (self.history_reasoning or ("drop" if self.profile == "qwen-dflash" else "preserve")) == "drop"

    def identity(self) -> dict:
        settings = {**asdict(self), "history_reasoning": "drop" if self.drop_history_reasoning else "preserve"}
        settings.pop("trust_remote_code")  # Keep existing run identities across loading policy changes.
        settings.pop("agentspark")
        if self.agentspark is not None:
            settings["agentspark"] = self.agentspark.model_dump(exclude={"callback_host", "session_timeout"})
        return settings

    def generation_budget(self, prompt_tokens: int, limit: int | None = None) -> int:
        """Apply the callback limit before checking context space."""
        remaining = None if self.max_length is None else self.max_length - prompt_tokens - 8
        budget = remaining if self.max_new_tokens is None else self.max_new_tokens
        if limit is not None:
            budget = min(budget, limit)
        if prompt_tokens < 1 or budget < 1 or (remaining is not None and budget > remaining):
            raise RejectedCompletion("context_budget: prompt + generation budget + 8 exceeds max_length")
        return budget

    def sampling_params(self, event_id: str, *, prompt_tokens: int, limit: int | None = None) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "presence_penalty": self.presence_penalty,
            "max_new_tokens": self.generation_budget(prompt_tokens, limit),
            "sampling_seed": (self.seed + int(event_id[:8], 16)) % (2**31),
            "skip_special_tokens": False,
            "no_stop_trim": True,
        }
