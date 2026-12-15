# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Explicit deployment-owned provider registration; no vendor discovery."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from .contracts import EvaluationContext, GroupOutcome, GroupRequest, JudgeOutcome, JudgeRequest, canonical_json


class JudgeProvider(Protocol):
    async def evaluate(self, request: JudgeRequest, context: EvaluationContext) -> JudgeOutcome: ...


class GroupPolicy(Protocol):
    async def aggregate(
        self, group: GroupRequest, outcomes: tuple[JudgeOutcome, ...], context: EvaluationContext
    ) -> GroupOutcome: ...


ProviderFactory = Callable[[Mapping[str, Any]], JudgeProvider]


class ProviderRegistry:
    """Factories and import paths are trusted deployment configuration, never
    sample data."""

    def __init__(self) -> None:
        self._factories: dict[str, ProviderFactory] = {}

    def register(self, provider_id: str, factory: ProviderFactory) -> None:
        if type(provider_id) is not str or not provider_id.strip() or not callable(factory):
            raise ValueError("provider registration requires a name and callable factory")
        if provider_id in self._factories:
            raise ValueError("provider already registered")
        self._factories[provider_id] = factory

    def register_path(self, provider_id: str, trusted_dotted_path: str) -> None:
        """Import a deployment-selected module.factory; never evaluate Python
        expressions."""
        if type(trusted_dotted_path) is not str:
            raise ValueError("provider factory path must be a string")
        module_name, separator, name = trusted_dotted_path.rpartition(".")
        if not separator or not all(part.isidentifier() for part in trusted_dotted_path.split(".")):
            raise ValueError("provider factory requires a dotted import path")
        self.register(provider_id, getattr(importlib.import_module(module_name), name))

    def create(self, provider_id: str, config: Mapping[str, Any] | None = None) -> JudgeProvider:
        if provider_id not in self._factories:
            raise ValueError("unknown provider")
        if config is not None and not isinstance(config, Mapping):
            raise TypeError("provider configuration must be a mapping")
        settings = json.loads(canonical_json(dict(config or {})))
        provider = self._factories[provider_id](settings)
        if not callable(getattr(provider, "evaluate", None)):
            raise TypeError("provider must implement evaluate")
        return provider
