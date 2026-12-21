# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update import train_offload


@pytest.fixture
def args() -> SimpleNamespace:
    return SimpleNamespace(
        offload_train=True,
        selective_offload=True,
        fp8="e4m3",
        fp8_recipe="blockwise",
        transformer_impl="transformer_engine",
        cuda_graph_impl="none",
        fp8_param_gather=False,
    )


@pytest.fixture
def projection() -> Iterator[torch.nn.Linear]:
    layer = torch.nn.Linear(4, 2, bias=False)
    weight = layer.weight
    before = weight.detach().clone()
    yield layer
    assert layer.weight is weight
    torch.testing.assert_close(weight, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"cuda_graph_impl": "transformer_engine"},
        {"fp8_param_gather": True},
        {"fp8_recipe": "delayed"},
        {"fp8": None},
    ],
)
def test_weight_sync_releases_only_eager_blockwise_workspaces(
    monkeypatch: pytest.MonkeyPatch, args: SimpleNamespace, projection: torch.nn.Linear, override: dict
) -> None:
    vars(args).update(override)
    projection._fp8_workspaces = {}
    offloader = train_offload.MegatronTrainStateOffloader([torch.nn.Sequential(projection)], None, args)
    # Workspaces are created lazily on the first forward, after the offloader.
    workspace = object()
    projection._fp8_workspaces["weight0"] = workspace

    def backup(weights: dict, *, overlap: bool) -> object:
        if override:
            assert projection._fp8_workspaces["weight0"] is workspace
        else:
            assert not projection._fp8_workspaces
        return event

    event = object()
    monkeypatch.setattr(offloader._strategy, "begin_weight_sync", backup)
    assert offloader.begin_weight_sync({}, overlap=False) is event


@pytest.mark.parametrize("fp8,expected", [("e4m3", ["clear", "empty_cache", "offload"]), (None, ["offload"])])
def test_tms_offload_releases_workspaces_before_pause(
    monkeypatch: pytest.MonkeyPatch,
    args: SimpleNamespace,
    projection: torch.nn.Linear,
    fp8: str | None,
    expected: list[str],
) -> None:
    events = []

    class Workspaces(dict):
        def clear(self) -> None:
            super().clear()
            events.append("clear")

    args.selective_offload = False
    args.fp8 = fp8
    projection._fp8_workspaces = Workspaces(weight0=object())
    monkeypatch.setattr(train_offload, "torch_memory_saver_preloaded", lambda: True)
    monkeypatch.setattr(
        train_offload.MegatronTrainStateOffloader, "_init_torch_memory_saver", staticmethod(lambda args: True)
    )
    monkeypatch.setattr(train_offload.device_module, "empty_cache", lambda: events.append("empty_cache"))
    offloader = train_offload.MegatronTrainStateOffloader([projection], None, args)
    assert offloader.uses_tms
    monkeypatch.setattr(offloader._strategy, "offload", lambda: events.append("offload"))

    offloader.offload()

    assert events == expected
