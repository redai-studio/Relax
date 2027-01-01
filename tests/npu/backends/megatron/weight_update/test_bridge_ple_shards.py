# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch

from tests.cpu.backends.megatron.weight_update.test_bridge_ple_shards import (
    _make_ple_converter,
    test_bridge_ple_shard_count_matches_mapping_and_rejects_non_ple,
    test_bridge_ple_shards_exports_on_owner_and_non_owner_pp_ranks,
    test_bridge_ple_shards_restores_pp_group_on_early_close,
)


__all__ = (
    "test_bridge_ple_shard_count_matches_mapping_and_rejects_non_ple",
    "test_bridge_ple_shards_exports_on_owner_and_non_owner_pp_ranks",
    "test_bridge_ple_shards_restores_pp_group_on_early_close",
)


@pytest.fixture
def ple_converter(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> tuple:
    from mindspeed_bridge.models.qwen4_exp.qwen4_exp_bridge import PLENGramEmbeddingMapping

    owner, row_rank = request.param
    # Keep TP distinct from EP so selecting the wrong collective cannot pass.
    ep_group = SimpleNamespace(size=lambda: 4, rank=lambda: row_rank)
    tp_group = SimpleNamespace(size=lambda: 2, rank=lambda: row_rank % 2)
    # MindSpeed allocates each assembly chunk on the current device.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    return _make_ple_converter(monkeypatch, PLENGramEmbeddingMapping, owner, tp_group, ep_group)
