# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Stage local training storages on the host between colocated RL phases."""

from itertools import chain

import torch
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves


def model_storages(model):
    return _storages(chain(model.parameters(), model.buffers()))


def optimizer_storages(optimizer):
    return _storages(t for state in optimizer.state.values() for t in tree_leaves(state))


def _storages(tensors):
    result = set()
    for tensor in tensors:
        if isinstance(tensor, DTensor):
            tensor = tensor.to_local()
        if not isinstance(tensor, torch.Tensor) or tensor.device.type in ("meta", "cpu"):
            continue
        result.add(tensor.untyped_storage())
    return result


class HostBackups:
    def __init__(self):
        self.copies = {}

    def offload(self, storages):
        for storage in storages:
            if storage in self.copies or not storage.nbytes():
                continue
            # Copy all bytes: tied parameters and sliced DTensors can share this allocation.
            host = torch.UntypedStorage(storage.nbytes(), device="cpu")
            host.copy_(storage)
            self.copies[storage] = host
            storage.resize_(0)

    def restore(self):
        for storage in list(self.copies):
            host = self.copies[storage]
            storage.resize_(host.nbytes())
            storage.copy_(host)
            del self.copies[storage]
