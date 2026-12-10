# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real CUDA QSA capture/transport/decoder ownership and missing-row
contract."""

import numpy as np
import pytest
import torch

from relax.distributed.replay_manager._bitmap import encode_qsa_tokens_into
from relax.distributed.replay_manager._qsa_source import QSABitmapReadState, QSABitmapSource
from relax.distributed.replay_manager.codecs import QSA_BITMAP
from relax.distributed.replay_manager.config import ReplayConfig
from relax.distributed.replay_manager.consumer import ConsumerBatchLayout
from relax.distributed.replay_manager.core import ReplayInventory
from relax.distributed.replay_manager.storage import TQReplayStorage


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@pytest.mark.parametrize("pipeline", [False, True])
def test_qsa_bitmap_source_roundtrip_cache_missing_rows_and_release(pipeline):
    # Hand-defined policy: the most recent <=512 complete R4 blocks. The
    # incomplete causal tail never belongs to the historical block bitmap.
    count = 8192
    positions = torch.arange(count, dtype=torch.int32, device="cuda")
    complete = (positions + 1) // 4
    ids = (complete[:, None] - 512).clamp_min(0) + torch.arange(512, device="cuda")
    ids = torch.where(ids < complete[:, None], ids, -1).int()
    tokens = (ids[:, :, None] * 4 + torch.arange(4, device="cuda")).flatten(1)
    tokens = torch.where(ids.repeat_interleave(4, 1) >= 0, tokens, -1).int()
    tail = complete[:, None] * 4 + torch.arange(3, device="cuda")
    tail = torch.where(tail <= positions[:, None], tail, -1).int()
    tokens = torch.cat((tokens, tail), dim=1)
    packed = torch.empty((count, 65), dtype=torch.int32, device="cuda")
    encode_qsa_tokens_into(tokens, positions, packed)
    host = packed.cpu().numpy()
    bodies = {}
    reads = []
    from types import SimpleNamespace

    backend = SimpleNamespace(
        write_many=lambda keys, values: bodies.update(
            (key, value.copy()) for key, value in zip(keys, values, strict=True)
        ),
        read=lambda keys: reads.extend(keys) or [bodies[key] for key in keys],
        delete=lambda keys: [bodies.pop(key, None) for key in keys],
    )
    config = ReplayConfig(delivery="reference", run_id="abcd1234", chunk_rows=256)
    store = TQReplayStorage(config, inventory=ReplayInventory(config, backend.delete))
    store._backend = backend
    store._device_reads = False
    publication = store.begin_publication(kind="indexer", layers=1, topk=512, codec=QSA_BITMAP.name)
    for start in range(0, count, 256):
        stop = min(start + 256, count)
        width = 1 if stop // 4 <= 512 else 1 + (stop // 4 + 31) // 32
        publication.append(
            stop - start,
            lambda _, start=start, stop=stop, width=width: host[start:stop, :width].copy(),
            encoded_width=width,
        )
    ref = publication.finish(list(range(count + 1)))
    store.attach([ref], "train")
    store.commit([ref])
    coordinates = np.array([[0, 0], [0, 2047], [0, 2051], [0, 8191], [-1, 0]])
    layout = ConsumerBatchLayout.from_coordinates(coordinates)
    state = QSABitmapReadState()
    with store.reader([ref], partition="train") as reader:
        source = QSABitmapSource(reader, layout, 0, "cuda", state)
    store.retire_partition("train")
    try:
        if pipeline:
            state.start()
        actual, mask = source.read()
        expected = torch.cat((ids[[0, 2047, 2051, 8191]], torch.full((1, 512), -1, device="cuda", dtype=torch.int32)))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert mask.tolist() == [True, True, True, True, False]
        assert actual._relax_indexer_missing_rows == (4,)
        first_reads = len(reads)
        actual.zero_()
        for block in bodies.values():
            block.fill(0)
        second, _ = source.read()
        torch.testing.assert_close(second, expected, rtol=0, atol=0)
        assert len(reads) == first_reads
        assert state.cache_hits > 0 and state.cache.bytes <= state.cache.capacity_bytes
    finally:
        source.release()
        if store._writer is not None:
            store._writer.close()
    assert state.cache.bytes == 0 and not bodies
