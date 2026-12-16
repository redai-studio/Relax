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

    def qwen_ple_shards(name: str, param: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
        assert name not in dense_names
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
        param_filter=WeightSyncFilter(SimpleNamespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), []),
        _bridge_converter=converter,
        lora_merge_mode=False,
        _non_expert_buckets=[infos],
        _vanilla_key_map={},
        _async_weight_gather=async_mode,
        _gdn_split_sizes=gdn_split_sizes,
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
