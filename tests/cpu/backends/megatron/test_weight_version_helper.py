# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for consumed weight version source selection in the actor."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


try:
    from relax.backends.megatron import actor as actor_module
    from relax.distributed.checkpoint_service.backends import device_direct
except (ImportError, AssertionError) as exc:
    pytest.skip(f"relax weights management unavailable: {exc}", allow_module_level=True)


def test_consumed_weight_version_helper_selects_source_by_mode():
    # Colocate/hybrid: the tensor-backuper weight_updater owns the counter.
    assert actor_module._consumed_weight_version(SimpleNamespace(weight_version=7), None) == "7"
    # Pure fully-async: the DCS backend owns the counter the rollout engine
    # echoes back in meta_info; join must use the same sequence.
    engine_client = SimpleNamespace(backend=SimpleNamespace(published_weight_version=3))
    assert actor_module._consumed_weight_version(None, engine_client) == "3"
    # Offline SFT: no weight publisher exists; the consumption point is unknown.
    assert actor_module._consumed_weight_version(None, None) is None
    # Backend published nothing yet: the property returns None, not a number.
    assert (
        actor_module._consumed_weight_version(
            None, SimpleNamespace(backend=SimpleNamespace(published_weight_version=None))
        )
        is None
    )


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
