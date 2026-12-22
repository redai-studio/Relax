# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Stage local training storages on the host between colocated RL phases."""

import os
import time
from itertools import chain

import torch
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

# Reuse pinned host buffers across offload/restore cycles: pinned sources and
# destinations enable DMA copies in both directions, and skipping fresh
# allocations removes the allocator from the weight-switch critical path.
# Pinned pages are unswappable, so the resident budget (model + optimizer
# bytes per rank) is env-gated: set RELAX_FSDPTURBO_HOST_POOL=0 to fall back
# to fresh pageable copies on hosts without spare RAM.
_HOST_POOL_ENABLED = os.environ.get("RELAX_FSDPTURBO_HOST_POOL", "1").lower() not in ("0", "false", "off")

# Pinning can fail transiently during colocate weight switches (host memory
# pressure from inference-engine backups). A failure must only downgrade the
# current allocation to pageable: disabling the pool entirely would force a
# fresh multi-GiB allocation (and its reclaim) into every later switch, while
# the pooled pageable buffer still serves the copy at pageable speed. Retry
# pinning after this backoff instead of abandoning it for the whole run.
_PIN_RETRY_INTERVAL_S = 60.0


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
        self._host_pool = {} if _HOST_POOL_ENABLED else None
        self._pinned_bytes = 0
        self._pinned_bytes_logged = False
        # Storages whose pooled backup is pageable (pin failed when it was
        # allocated); retried for re-pinning once the backoff window expires.
        self._pageable_keys = set()
        self._pin_retry_not_before = 0.0

    def _try_pinned(self, nbytes):
        """Fresh pinned host storage when pooling is active; pinned pages make
        both the D2H offload and the H2D restore DMA transfers.

        Returns None while pinning is unavailable (no pin allocator, or a
        failure inside the retry backoff window) so the caller falls back to
        pageable without losing pool reuse.
        """
        if self._host_pool is None or time.monotonic() < self._pin_retry_not_before:
            return None
        try:
            host = torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True).untyped_storage()
        except (RuntimeError, TypeError):
            self._pin_retry_not_before = time.monotonic() + _PIN_RETRY_INTERVAL_S
            logger.warning(
                f"[fsdp_turbo] pin_memory failed for a {nbytes / 2**30:.2f} GiB host backup "
                f"({self._pinned_bytes / 2**30:.2f} GiB pinned so far); using pageable and "
                f"retrying pinned in {_PIN_RETRY_INTERVAL_S:.0f}s"
            )
            return None
        self._pinned_bytes += nbytes
        if not self._pinned_bytes_logged:
            self._pinned_bytes_logged = True
            logger.info(
                f"[fsdp_turbo] host backup pool pinned {self._pinned_bytes / 2**30:.2f} GiB "
                "(set RELAX_FSDPTURBO_HOST_POOL=0 to disable)"
            )
        return host

    def _repin_if_due(self, storage, host):
        """Swap a pooled pageable backup for a pinned one once the backoff
        window has expired and pinning succeeds again.

        The caller overwrites the returned buffer with the device copy, so the
        stale pageable bytes do not need to be carried over.
        """
        if storage not in self._pageable_keys:
            return host
        if self._host_pool is None or time.monotonic() < self._pin_retry_not_before:
            return host
        repinned = self._try_pinned(host.nbytes())
        if repinned is None:
            return host
        self._pageable_keys.discard(storage)
        logger.info(f"[fsdp_turbo] re-pinned a {host.nbytes() / 2**30:.2f} GiB host backup after a pageable fallback")
        return repinned

    def offload(self, storages):
        for storage in storages:
            if storage in self.copies or not storage.nbytes():
                continue
            # Copy all bytes: tied parameters and sliced DTensors can share this allocation.
            host = None
            if self._host_pool is not None:
                candidate = self._host_pool.pop(storage, None)
                if candidate is not None and candidate.nbytes() == storage.nbytes():
                    host = self._repin_if_due(storage, candidate)
            if host is None:
                host = self._try_pinned(storage.nbytes())
            if host is None:
                host = torch.UntypedStorage(storage.nbytes(), device="cpu")
                if self._host_pool is not None:
                    self._pageable_keys.add(storage)
            host.copy_(storage)
            self.copies[storage] = host
            storage.resize_(0)

    def restore(self):
        for storage in list(self.copies):
            host = self.copies[storage]
            storage.resize_(host.nbytes())
            storage.copy_(host)
            del self.copies[storage]
            if self._host_pool is not None:
                self._host_pool[storage] = host
