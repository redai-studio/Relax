# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Microbatch-local checkpoint copies for long HY4 sequences."""

import weakref

import torch


class StagedTensor:
    """Keep a pinned value until its consumer joins the copy stream."""

    def __init__(self, x, stream, previous=None):
        self.previous = weakref.ref(previous) if previous is not None else None
        self.stream = stream
        self.prefetched = None
        self.host = torch.empty_like(x, device="cpu", pin_memory=True)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            self.host.copy_(x.detach(), non_blocking=True)
            x.record_stream(stream)
            self.written = stream.record_event()

    def prefetch(self):
        if self.prefetched is None:
            with torch.cuda.stream(self.stream):
                value = self.host.to(self.stream.device, non_blocking=True)
                self.prefetched = value, self.stream.record_event()

    def restore(self):
        self.prefetch()
        value, ready = self.prefetched
        self.prefetched = None
        stream = torch.cuda.current_stream(value.device)
        stream.wait_event(ready)
        value.record_stream(stream)
        previous = self.previous() if self.previous else None
        if previous is not None:
            previous.prefetch()
        return value

    def hooks(self, x):
        # Only replace the checkpoint input. Retaining x in these closures
        # would keep the full residual resident until backward.
        key = id(x)

        def pack(t):
            return self if id(t) == key else t.detach()

        def unpack(saved):
            return saved.restore() if isinstance(saved, StagedTensor) else saved

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)
