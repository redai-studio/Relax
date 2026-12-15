# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Isolated int16 feature checks; real replay logic with in-memory remote
I/O."""

import numpy as np
import pytest
import torch

from relax.distributed.replay_manager.codecs import moe_route_codec
from relax.distributed.replay_manager.config import ReplayConfig
from relax.distributed.replay_manager.consumer import ConsumerBatchLayout, ConsumerLayerReader, ConsumerTensorCache
from relax.distributed.replay_manager.core import ReplayInventory
from relax.distributed.replay_manager.ref_data import decode_refs, encode_refs
from relax.distributed.replay_manager.storage import TQReplayStorage
from tests.cpu.distributed.replay_manager.test_reference import MemoryBody


@pytest.mark.parametrize("cache_bytes", [0, 4096, 1 << 20])
def test_qwen_512_expert_routes_round_trip_and_body_bytes_halve(cache_bytes, record_property):
    rows, layers, topk = 1025, 48, 10
    values = (np.arange(rows * layers * topk, dtype=np.int32) % 512).reshape(rows, layers, topk)
    original = values.copy()
    assert moe_route_codec(512) == "int16"
    actual_bytes, decoded = {}, {}
    coordinates = np.array([[0, 1024], [0, 0], [-1, 0], [0, 257], [0, 513], [0, 256]])
    layout = ConsumerBatchLayout.from_coordinates(coordinates)
    for codec, element_bytes in (("int32", 4), (moe_route_codec(512), 2)):
        config = ReplayConfig(
            delivery="reference",
            run_id="a",
            chunk_rows=257,
            capacity_bytes=rows * layers * topk * element_bytes,
        )
        body = MemoryBody()
        inventory = ReplayInventory(config, body.delete)
        store = TQReplayStorage(config, inventory=inventory)
        store._backend = body
        sources = []
        try:
            publication = store.begin_publication(kind="moe", layers=layers, topk=topk, codec=codec)
            for start in range(0, rows, config.chunk_rows):
                stop = min(rows, start + config.chunk_rows)
                publication.append(
                    stop - start,
                    lambda layer, start=start, stop=stop: values[start:stop, layer].copy(order="C"),
                )
            ref = publication.finish(list(range(rows + 1)))
            assert decode_refs(encode_refs({"moe": ref.to_dict()})) == {"moe": ref.to_dict()}
            actual_bytes[codec] = sum(block.nbytes for block in body.blocks.values())
            assert inventory._used_bytes == config.capacity_bytes == actual_bytes[codec]
            expected_dtype = np.int32 if codec == "int32" else np.int16
            assert all(block.dtype == expected_dtype for block in body.blocks.values())
            store.attach([ref], "train_0")
            store.commit([ref])
            cache = ConsumerTensorCache(cache_bytes)
            with store.reader([ref], partition="train_0") as reader:
                sources = [
                    ConsumerLayerReader(
                        reader, layout, layer=layer, kind="moe", device="cpu", num_experts=512, cache=cache
                    )
                    for layer in range(layers)
                ]
            store.retire_partition("train_0")
            assert body.blocks, "reader leases must preserve data through recomputation"
            expected = np.empty((len(coordinates), layers, topk), dtype=np.int64)
            for index, (sample, token) in enumerate(coordinates):
                if sample == 0:
                    expected[index] = original[token]
                else:
                    expected[index] = np.arange(layers * topk).reshape(layers, topk) % 512
            for phase in range(3):
                actual = torch.stack([source.read() for source in sources], dim=1)
                assert actual.dtype == torch.int64
                np.testing.assert_array_equal(actual.numpy(), expected)
                if phase == 0:
                    decoded[codec] = actual.numpy().copy()
                actual.fill_(-123)  # Consumers cannot mutate cached immutable routes.
            record_property(f"{codec}_body_bytes", actual_bytes[codec])
        finally:
            for source in sources:
                source.release()
            store.close_run()
        assert not body.blocks and inventory._used_bytes == 0
    np.testing.assert_array_equal(values, original)
    np.testing.assert_array_equal(decoded["int16"], decoded["int32"])
    assert actual_bytes["int16"] * 2 == actual_bytes["int32"]


@pytest.mark.parametrize("invalid_id", [-1, 32768, 65535, 2**32 + 511])
def test_int16_rejects_invalid_indices_without_wrapping(invalid_id):
    config = ReplayConfig(delivery="reference", run_id="a")
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    try:
        publication = store.begin_publication(kind="moe", layers=1, topk=2, codec="int16")
        with pytest.raises(ValueError, match="indices must be in"):
            publication.append(1, lambda _: np.array([[0, invalid_id]], dtype=np.int64))
        assert not body.blocks and inventory._used_bytes == 0
        publication.abort()
    finally:
        store.close_run()


@pytest.mark.parametrize("cache_bytes", [0, 128, 4096])
def test_int16_preserves_signed_boundary_ids_and_padding_through_recompute(cache_bytes):
    values = np.array(
        [[[0, 255, 511], [256, 32767, 1]], [[32767, 256, 0], [255, 0, 511]], [[256, 3, 32767], [511, 1, 0]]],
        dtype=np.int32,
    )
    config = ReplayConfig(delivery="reference", run_id="a", chunk_rows=2, capacity_bytes=36)
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    sources = []
    try:
        publication = store.begin_publication(kind="moe", layers=2, topk=3, codec="int16")
        for start, count in ((0, 2), (2, 1)):
            publication.append(count, lambda layer, start=start, count=count: values[start : start + count, layer])
        ref = publication.finish([10, 11, 12, 13])
        assert inventory._used_bytes == sum(block.nbytes for block in body.blocks.values()) == 36
        store.attach([ref], "train_0")
        store.commit([ref])
        layout = ConsumerBatchLayout.from_coordinates(np.array([[0, 2], [-1, 0], [0, 0], [0, 1]]))
        cache = ConsumerTensorCache(cache_bytes)
        with store.reader([ref], partition="train_0") as reader:
            sources = [
                ConsumerLayerReader(
                    reader, layout, layer=layer, kind="moe", device="cpu", num_experts=32768, cache=cache
                )
                for layer in range(2)
            ]
        store.retire_partition("train_0")
        assert body.blocks
        for _phase in range(3):
            for layer, source in enumerate(sources):
                result = source.read()
                assert result.dtype == torch.int64
                np.testing.assert_array_equal(
                    result.numpy(),
                    np.stack([values[2, layer], np.arange(layer * 3, layer * 3 + 3), *values[:2, layer]]),
                )
                result.fill_(-1)
    finally:
        for source in sources:
            source.release()
        store.close_run()
    assert not body.blocks and inventory._used_bytes == 0
