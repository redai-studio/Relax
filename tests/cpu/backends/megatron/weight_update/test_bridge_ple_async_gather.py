# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Keep streamed PLE tables outside ordinary batched TP weight gathers."""

import re
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "layout",
    [
        ("dense", "dense"),
        ("ple", "dense"),
        ("dense", "ple", "dense"),
        ("dense", "ple"),
        ("ple", "ple"),
        ("ple", "dense", "ple", "dense"),
    ],
)
def test_bridge_iterator_preserves_ple_shards_with_async_gather(
    monkeypatch, async_mode: bool, layout: tuple[str, ...]
) -> None:
    pytest.importorskip("megatron.bridge", exc_type=ImportError)
    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as module

    infos = [
        SimpleNamespace(
            name=f"decoder.layers.{index}."
            + ("per_layer_embedding.ple_embedding.ngram_embedding.weight" if kind == "ple" else "weight")
        )
        for index, kind in enumerate(layout)
    ]
    params = [torch.tensor([float(index)]) for index in range(len(layout))]
    dense_names = [info.name for info, kind in zip(infos, layout, strict=True) if kind == "dense"]
    gdn_split_sizes = {dense_names[0]: (1,)} if dense_names else {}
    async_calls, sync_calls, produced_shards = [], [], []

    def gather_async(pairs: list, *, gdn_split_sizes: dict) -> list[torch.Tensor]:
        assert gdn_split_sizes is actor._gdn_split_sizes
        assert [info.name for info, _ in pairs] == dense_names
        async_calls.append(dense_names)
        return [param + 100 for _, param in pairs]

    def gather_sync(args: SimpleNamespace, name: str, param: torch.Tensor) -> torch.Tensor:
        assert not async_mode and name in dense_names
        sync_calls.append(name)
        return param + 100

    def convert(name: str, param: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        assert name in dense_names
        return [(name, param)]

    def qwen_ple_shards(name: str, param: torch.Tensor, *, all_pp_stages: bool) -> Iterator[tuple[str, torch.Tensor]]:
        assert all_pp_stages and name not in dense_names
        for shard in range(2):
            produced_shards.append((name, shard))
            yield f"{name}.shard{shard}", param + shard

    converter = SimpleNamespace(
        init_tasks=lambda: None,
        broadcast_and_apply_configs=lambda: None,
        convert=convert,
        iter_ple_shards=qwen_ple_shards,
    )
    actor = object.__new__(module.HfWeightIteratorBridge)
    actor.__dict__.update(
        args=SimpleNamespace(update_weight_buffer_size=4),
        param_filter=WeightSyncFilter(SimpleNamespace(qwen_ple_skip_frozen_sync=False), []),
        _bridge_converter=converter,
        lora_merge_mode=False,
        _non_expert_buckets=[infos],
        _vanilla_key_map={},
        _async_weight_gather=async_mode,
        _gdn_split_sizes=gdn_split_sizes,
        host_ple_sources={},
        _bf16_expert_buckets=None,
        _expert_router=None,
        _expert_buckets=[],
        _expert_broadcast_caches=[],
        quantization_config=None,
    )
    actor.param_filter.patterns.append(re.compile(r"ngram_embedding\.weight$"))
    monkeypatch.setattr(module.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(module.dist, "get_rank", lambda *args, **kwargs: 1)
    monkeypatch.setattr(module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(module.device_module, "synchronize", lambda: None)
    monkeypatch.setattr(
        module, "_load_to_gpu", lambda bucket, *args, **kwargs: [params[infos.index(i)] for i in bucket]
    )
    monkeypatch.setattr(module, "_pp_broadcast", lambda *args: None)
    monkeypatch.setattr(module, "_ep_broadcast", lambda *args: None)
    monkeypatch.setattr(module, "all_gather_param", gather_sync)
    monkeypatch.setattr(module, "all_gather_params_async", gather_async)
    for skip_ple in (False, True):
        actor.param_filter.begin(("rollout",), object())
        selected = [
            (info, param, kind)
            for info, param, kind in zip(infos, params, layout, strict=True)
            if not (skip_ple and kind == "ple")
        ]
        async_calls.clear()
        sync_calls.clear()
        produced_shards.clear()
        stream = actor.get_hf_weight_chunks({})
        assert produced_shards == []
        expected_shards = []
        for info, param, kind in selected:
            for shard in range(2) if kind == "ple" else (None,):
                [(name, value)] = next(stream)
                if kind == "ple":
                    expected_shards.append((info.name, shard))
                    assert name == f"{info.name}.shard{shard}"
                    torch.testing.assert_close(value, param + shard)
                else:
                    assert name == info.name
                    torch.testing.assert_close(value, param + 100)
                assert produced_shards == expected_shards, "PLE shards must be produced only when consumed"
        with pytest.raises(StopIteration):
            next(stream)
        assert async_calls == ([dense_names] if async_mode and selected else [])
        assert sync_calls == ([] if async_mode else dense_names)
        actor.param_filter.complete(("rollout",))


@pytest.mark.parametrize("backup_pending", [False, True])
def test_mixed_host_ple_keeps_ordinary_gather_and_backup_fence(monkeypatch, backup_pending):
    from unittest.mock import Mock

    pytest.importorskip("megatron.core")
    pytest.importorskip("megatron.bridge")
    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge

    host, dense = (SimpleNamespace(name=name, src_rank=0, attrs={}) for name in ("host", "dense"))
    rows, weight = torch.arange(6).view(3, 2), torch.tensor([5])
    actor = bridge.HfWeightIteratorBridge.__new__(bridge.HfWeightIteratorBridge)
    actor.host_ple_sources = {"host": "host"}
    actor._vanilla_key_map = {"dense": "dense", "host": "host"}
    timeline = Mock()
    monkeypatch.setattr(bridge, "device_module", timeline.device)

    def gather(param, name):
        timeline.gather(name)
        return param

    monkeypatch.setattr(bridge, "fsdp_gather_local_param", gather)
    monkeypatch.setattr(bridge, "_pp_broadcast", lambda infos, params: timeline.pp([i.name for i in infos]))
    monkeypatch.setattr(bridge, "_ep_broadcast", lambda infos, params: timeline.ep([i.name for i in infos]))

    result = actor._load_non_expert_bucket(
        [host, dense],
        {"host": rows, "dense": weight},
        torch.device("cpu"),
        0,
        None,
        backup_done=object() if backup_pending else None,
        use_fsdp=True,
    )
    if backup_pending:
        timeline.device.current_stream.return_value.synchronize.assert_called_once()
        timeline.device.synchronize.assert_not_called()
    else:
        timeline.device.synchronize.assert_called_once()
        timeline.device.current_stream.assert_not_called()
    assert [c[0] for c in timeline.mock_calls if not c[0].startswith("device.")] == ["gather", "pp", "ep", "gather"]
    assert [c.args for c in timeline.gather.call_args_list] == [("dense",), ("host",)]
    timeline.pp.assert_called_once_with(["dense"])
    timeline.ep.assert_called_once_with(["dense"])
    assert result[0] is rows
    torch.testing.assert_close(result[1], weight)
