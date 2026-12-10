# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for consumed weight version source selection in the actor."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


try:
    from relax.distributed.checkpoint_service.backends import device_direct
except (ImportError, AssertionError) as exc:
    pytest.skip(f"relax weights management unavailable: {exc}", allow_module_level=True)


def test_published_version_joins_the_managed_sequence_not_attempts():
    """Managed LoRA publication labels generation with its own sequence.

    Generation reports ``session.lora_binding.version_id`` — the engine's
    committed default — so consumption must read the same confirmed version. A
    ``capacity_skipped`` publication leaves the default alone; reporting the
    attempt count instead would age the sample by versions training never
    consumed.
    """
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.weight_version = 5
    backend._managed_lora_publisher = None
    # Traditional path: no managed sequence exists, the published ordinal is it.
    assert backend.published_weight_version == 5

    backend._managed_lora_publisher = SimpleNamespace(published_version=2)
    assert backend.published_weight_version == 2

    # A skipped publication advances the attempt counter but not the default.
    backend._managed_lora_publisher.published_version = 2
    backend.weight_version = 6
    assert backend.published_weight_version == 2
