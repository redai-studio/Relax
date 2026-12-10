# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from relax.distributed.replay_manager._qsa_source import QSABitmapReadState, QSABitmapSource
from relax.distributed.replay_manager.codecs import QSA_BITMAP
from relax.distributed.replay_manager.config import ReplayConfig
from relax.distributed.replay_manager.consumer import ConsumerBatchLayout
from relax.distributed.replay_manager.core import ReplayInventory
from relax.distributed.replay_manager.storage import TQReplayStorage


def test_failed_pipeline_close_releases_all_qsa_reader_holds_and_cache():
    bodies = {}
    backend = SimpleNamespace(
        write_many=lambda keys, values: bodies.update(zip(keys, values, strict=True)),
        read=lambda keys: [bodies[key] for key in keys],
        delete=lambda keys: [bodies.pop(key, None) for key in keys],
    )
    config = ReplayConfig(delivery="reference", run_id="abcd4567")
    store = TQReplayStorage(config, inventory=ReplayInventory(config, backend.delete))
    store._backend = backend
    publication = store.begin_publication(kind="indexer", layers=2, topk=512, codec=QSA_BITMAP.name)
    publication.append(1, lambda _: np.array([[-1]], dtype=np.int32), encoded_width=1)
    ref = publication.finish([10, 11])
    store.attach([ref], "train")
    store.commit([ref])
    layout = ConsumerBatchLayout.from_coordinates(np.array([[0, 0]]))
    state = QSABitmapReadState()
    with store.reader([ref], partition="train") as reader:
        sources = [QSABitmapSource(reader, layout, layer, "cpu", state) for layer in range(2)]
    store.retire_partition("train")
    key = ("qsa-host", "test")
    state.cache.put(key, (torch.ones(8, dtype=torch.int32), None))
    state.keys.add(key)

    class FailedPipeline:
        closed = False

        def close(self):
            if not self.closed:
                self.closed = True
                raise RuntimeError("producer failed")

    state.pipeline = FailedPipeline()
    try:
        with pytest.raises(RuntimeError, match="producer failed"):
            sources[0].release()
        assert sources[0].released and bodies
        sources[1].release()
        assert sources[1].released
        assert not bodies and not state.sources and state.cache.bytes == 0
    finally:
        for source in sources:
            source.release()
        if store._writer is not None:
            store._writer.close()


def test_qsa_checkpoint_consumes_backward_once_without_reading_again(monkeypatch):
    from relax.models.qwen3_8 import qsa_cp
    from relax.models.qwen3_8.ops.qsa_mixed_ops import selector
    from relax.utils.training.indexer_replay import IndexerReplay

    captured = torch.tensor([[2, 0, -1]], dtype=torch.int32)
    mask = torch.tensor([True])
    calls = []
    selection = object()

    def expensive_selector(indexer, *args, replay_data=None, **kwargs):
        # Substitute only GPU selection computation. The real manager channel,
        # checkpoint tape and forward/backward cursors execute below.
        calls.append(replay_data)
        torch.testing.assert_close(replay_data[0], captured)
        return selection

    monkeypatch.setattr(selector, "forward", expensive_selector)
    IndexerReplay.begin_step([4])
    IndexerReplay.record(4, captured, mask)
    indexer = SimpleNamespace(layer_number=4)
    run = qsa_cp._with_replay(lambda: qsa_cp._reference_indexer_forward(indexer))
    try:
        IndexerReplay.set_stage("replay_forward")
        assert run() is selection
        IndexerReplay.set_stage("replay_backward")
        assert run() is selection
        assert len(calls) == 1
        assert IndexerReplay._layers[4].forward_index == 1
        assert IndexerReplay._layers[4].backward_index == 1
        IndexerReplay.finish_step(expect_backward=True)
    finally:
        IndexerReplay.clear()


def test_qsa_capture_rejects_truncated_output_before_launching_kernel():
    from relax.distributed.replay_manager._bitmap import encode_qsa_tokens_into

    # A sliced scratch buffer can have fewer rows than a full prefill. The
    # encoder must reject this before its kernel writes past the allocation.
    tokens = torch.zeros((3, 2051), dtype=torch.int32)
    positions = torch.arange(3, dtype=torch.int32)
    output = torch.empty((2, 65), dtype=torch.int32)
    with pytest.raises(ValueError, match="output rows"):
        encode_qsa_tokens_into(tokens, positions, output)


def test_qsa_capturer_rejects_non_r4_geometry_before_allocating():
    from relax.distributed.replay_manager.backend.qwen38 import QSABitmapCapturer

    with pytest.raises(ValueError, match="512 R4 blocks"):
        QSABitmapCapturer(SimpleNamespace(indexer_compress_ratio=8, indexer_budget=4096), 8, 8, 8192, "cuda")
