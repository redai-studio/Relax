# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the shared FSDPTurbo image's configuration and replay policies."""

import json
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
import yaml

from relax.backends.fsdp_turbo.turbo_config_utils import load_turbo_config


@pytest.mark.parametrize("inline", [False, True], ids=["yaml", "json"])
def test_expert_fsdp_local_rejects_quoted_false(tmp_path: Path, inline: bool) -> None:
    def load(value):
        payload = {"distributed": {"expert_fsdp_local": value}}
        if inline:
            return load_turbo_config(json.dumps(payload))
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(payload))
        return load_turbo_config(str(path))

    assert load(False).distributed.expert_fsdp_local is False
    with pytest.raises(ValueError, match="expert_fsdp_local must be a boolean"):
        load("false")


@pytest.mark.xdist_group("npu")
@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires an Ascend NPU")
@pytest.mark.parametrize("resident", [False, True])
def test_router_replay_residency_is_independent_of_label(resident: bool) -> None:
    # Turbo installs a process-wide accelerator proxy. Isolate it from other tests.
    mp.spawn(_check_router_replay, args=(resident,), nprocs=1)


def _check_router_replay(rank: int, resident: bool) -> None:
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayController, OpReplayScope, OpReplayScopeConfig
    from fsdp_turbo.memory.swap.slab_arena import SlabArena
    from fsdp_turbo.memory.swap.swap_core import SwapCache
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    torch.npu.set_device(rank)

    cfg = OpReplayScopeConfig(
        name="moe_router", save_rng=False, cache_ops=["aten.topk.default", "aten.gather.default"]
    )
    if resident:
        cfg.name = "renamed"
        cfg.keep_on_device = True
    scope = OpReplayScope.from_config(cfg)
    cache = SwapCache(cpu_arena=SlabArena.on_demand())
    controller = OpReplayController([scope], cache)
    record, replay = controller.make_context_fn()()
    scores = torch.tensor([[3.0, 1.0, 7.0]], device="npu")
    with controller.replay_zone(scope), record:
        indices = scores.topk(2).indices
        selected = scores.gather(1, indices)
    assert (cache.hbm_bytes == 0) == resident
    expected = selected.clone()
    if resident:
        selected.zero_()
    # A fresh top-k on the changed scores would choose different experts.
    changed = -scores
    with controller.replay_zone(scope), replay:
        replayed = changed.topk(2).indices
        actual = changed.gather(1, replayed)
    torch.testing.assert_close(replayed, indices)
    torch.testing.assert_close(actual, expected)
    assert cache.hbm_bytes == 0
