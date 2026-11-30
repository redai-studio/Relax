# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Keep streamed PLE tables outside ordinary batched TP weight gathers."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch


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
def test_bridge_iterator_preserves_ple_shards_with_async_gather(async_mode, layout, monkeypatch) -> None:
    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge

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

    def ple_shards(name: str, param: torch.Tensor, *, all_pp_stages: bool) -> Iterator[tuple[str, torch.Tensor]]:
        assert all_pp_stages and name not in dense_names
        for shard in range(2):
            produced_shards.append((name, shard))
            yield f"{name}.shard{shard}", param + shard

    converter = SimpleNamespace(
        init_tasks=lambda: None,
        broadcast_and_apply_configs=lambda: None,
        convert=convert,
        iter_ple_shards=ple_shards,
    )
    actor = bridge.HfWeightIteratorBridge.__new__(bridge.HfWeightIteratorBridge)
    actor.args = SimpleNamespace()
    actor._bridge_converter = converter
    actor.lora_merge_mode = False
    actor._non_expert_buckets = [infos]
    actor._vanilla_key_map = {}
    actor._async_weight_gather = async_mode
    actor._gdn_split_sizes = gdn_split_sizes
    monkeypatch.delenv("QWEN38_PLE_CPU_OFFLOAD", raising=False)
    monkeypatch.setattr(bridge.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(bridge.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(bridge, "_load_and_broadcast", lambda *args, **kwargs: params)
    monkeypatch.setattr(bridge, "all_gather_param", gather_sync)
    monkeypatch.setattr(bridge, "all_gather_params_async", gather_async)
    stream = actor._iter_hf_params({}, include_experts=False)
    assert produced_shards == []
    expected_shards = []
    for info, param, kind in zip(infos, params, layout, strict=True):
        for shard in range(2) if kind == "ple" else (None,):
            name, value = next(stream)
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
    assert async_calls == ([dense_names] if async_mode else [])
    assert sync_calls == ([] if async_mode else dense_names)
