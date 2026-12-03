# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from unittest.mock import Mock

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from relax.backends.megatron.weight_update import shard_p2p_source as source


PREFIX = "model.layers.0.mlp.experts."
GEOMETRY = dict(num_experts=1, hidden_size=4, intermediate_size=4, tp_size=2, source_rank=0)


def _views(version=0):
    flat = torch.arange(48, dtype=torch.bfloat16).reshape(3, 4, 4) + 64 * version
    return {f"{PREFIX}0.{part}_proj.weight": view for part, view in zip(("gate", "up", "down"), flat)}


def test_cached_expert_rectangles_rebind_without_replanning(monkeypatch):
    planner = Mock(wraps=source.plan_expert_views)
    monkeypatch.setattr(source, "plan_expert_views", planner)
    cache = source.ExpertViewPlanCache()
    old_sources, _ = cache.bind(_views(), **GEOMETRY)
    fresh = _views(1)
    sources = cache.bind_sources(fresh, **GEOMETRY)
    old, current = (next(iter(owner.values())) for owner in (old_sources, sources))
    assert old.data_ptr() != current.data_ptr()
    torch.testing.assert_close(current, old + 64, rtol=0, atol=0)
    planner.assert_called_once()
    old_storage = StorageWeakRef(old.untyped_storage())
    del old_sources, old
    planner.reset_mock()
    assert old_storage.expired()


@pytest.mark.parametrize("change", ["alias", "offset", "stride", "replica", "geometry"])
def test_cached_expert_layout_rejects_changes(change):
    cache = source.ExpertViewPlanCache()
    views, geometry = _views(), GEOMETRY.copy()
    cache.bind(views, qualification=(0,), **geometry)
    name, view = next(iter(views.items()))
    if change == "replica":
        replica = 1
    else:
        replica = 0
        if change == "geometry":
            geometry["tp_size"] = 1
        else:
            views[name] = {
                "alias": view.clone(),
                "offset": view.as_strided(view.shape, view.stride(), storage_offset=1),
                "stride": view.t(),
            }[change]
    with pytest.raises(ValueError, match="native reseeding"):
        cache.bind_sources(views, qualification=(replica,), **geometry)
