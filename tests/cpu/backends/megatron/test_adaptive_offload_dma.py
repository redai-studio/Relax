# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from contextlib import nullcontext
from threading import Event, get_ident

import pytest
import torch

from relax.backends.megatron import adaptive_offload_dma as dma


def test_bidirectional_dma_limits_across_submissions_and_waits_for_the_tail(monkeypatch):
    # Fake only CUDA primitives. Hold the first credit until we have checked
    # that the worker cannot enqueue a third copy or expose an unrecorded fence.
    release, blocked = Event(), Event()
    caller = get_ident()

    class Credit:
        def __init__(self, **kwargs):
            self.recorded = False

        def synchronize(self):
            assert self.recorded and get_ident() != caller
            blocked.set()
            assert release.wait(5)

        def query(self):
            return self.recorded

    class Stream:
        device = "cpu"

        def record_event(self, event=None):
            event = event or Credit()
            event.recorded = True
            return event

        def wait_event(self, event):
            assert event.recorded

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Credit)
    monkeypatch.setattr(dma, "CHUNK_BYTES", 16)
    out, back = dma.ChunkedDMA(Stream()), dma.ChunkedDMA(Stream())
    src = torch.arange(53, dtype=torch.uint8) + 1
    host, restored = torch.zeros_like(src), torch.zeros_like(src)
    try:
        out.submit(host[:16], src[:16], [])
        written = out.submit(host[16:], src[16:], [])
        loaded = back.submit(restored, host, [], written)
        assert blocked.wait(5)
        assert not written.query() and not loaded.query()
        assert torch.equal(src[:32], host[:32]) and not host[32:].any()
        assert not restored.any()
        release.set()
        loaded.wait(Stream())
        assert loaded.query() and torch.equal(src, restored)
    finally:
        release.set()
        out.worker.shutdown()
        back.worker.shutdown()


def test_submission_failure_surfaces_before_consumption():
    from concurrent.futures import Future
    from unittest.mock import Mock

    job = Future()
    job.set_exception(RuntimeError("transfer failed"))
    with pytest.raises(RuntimeError, match="transfer failed"):
        dma.PendingCopy(job).wait(Mock())
