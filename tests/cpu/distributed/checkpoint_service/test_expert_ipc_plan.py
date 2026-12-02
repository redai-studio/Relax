# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron.weight_update import shard_p2p_source as source
from relax.distributed.checkpoint_service.backends.shard_p2p.ipc import copy_rectangle


PREFIX = "model.layers.0.mlp.experts."
GEOMETRY = dict(num_experts=1, hidden_size=4, intermediate_size=4, tp_size=2, source_rank=0)


def _views(version=0):
    flat = torch.arange(48, dtype=torch.bfloat16).reshape(3, 4, 4) + 64 * version
    return {f"{PREFIX}0.{part}_proj.weight": view for part, view in zip(("gate", "up", "down"), flat)}


def test_cached_expert_rectangles_rebind_without_replanning(monkeypatch):
    planner = Mock(wraps=source.plan_expert_views)
    monkeypatch.setattr(source, "plan_expert_views", planner)
    cache = source.ExpertViewPlanCache()
    old_sources, plans = cache.bind(_views(), **GEOMETRY)
    fresh = _views(1)
    sources = cache.bind_sources(fresh, **GEOMETRY)
    assert next(iter(old_sources.values())).data_ptr() != next(iter(sources.values())).data_ptr()
    gate, up, down = fresh.values()
    for tp, plan in enumerate(plans):
        targets = {
            PREFIX + "w13_weight": torch.full((1, 4, 4), float("nan"), dtype=torch.bfloat16),
            PREFIX + "w2_weight": torch.full((1, 4, 2), float("nan"), dtype=torch.bfloat16),
        }
        for write in plan:
            copy_rectangle(sources[write["source"]], targets[write["param"]], write)
        columns = slice(2 * tp, 2 * tp + 2)
        torch.testing.assert_close(targets[PREFIX + "w13_weight"][0], torch.cat((gate[columns], up[columns])))
        torch.testing.assert_close(targets[PREFIX + "w2_weight"][0], down[:, columns])
    planner.assert_called_once()
    assert "tensor(" not in repr(vars(cache))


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


def test_expert_first_plan_rejects_non_bf16():
    name = f"{PREFIX}0.gate_proj.weight"
    with pytest.raises(ValueError):
        source.plan_expert_views({name: torch.zeros(4, 4)}, **GEOMETRY)
