# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Stage local training storages on the host between colocated RL phases."""

import time
from itertools import chain

import torch
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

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
        self._host_pool = {} if Envs.RELAX_FSDPTURBO_HOST_POOL else None
        self._pinned_bytes = 0
        self._pinned_bytes_logged = False
        # Storages whose pooled backup is pageable (pin failed when it was
        # allocated); retried for re-pinning once the backoff window expires.
        self._pageable_keys = set()
        self._pin_retry_not_before = 0.0
        # Smallest allocation that failed pinning inside the current backoff
        # window: only requests at least this large are skipped while the
        # window is open, so one oversized storage cannot starve smaller ones
        # that would still fit in pinned memory.
        self._pin_failed_min_bytes = 0

    def _try_pinned(self, nbytes):
        """Fresh pinned host storage when pooling is active; pinned pages make
        both the D2H offload and the H2D restore DMA transfers.

        Returns None while pinning is unavailable (pool disabled, or an
        allocation of at least this size failed inside the retry backoff
        window) so the caller falls back to pageable without losing pool reuse.
        """
        if self._host_pool is None:
            return None
        now = time.monotonic()
        if now >= self._pin_retry_not_before:
            self._pin_failed_min_bytes = 0
        elif nbytes >= self._pin_failed_min_bytes:
            return None
        try:
            host = torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True).untyped_storage()
        except (RuntimeError, TypeError):
            # A failed multi-GiB pin can itself stall for a long time (host
            # memory reclaim before the driver gives up); start the backoff
            # window at the failure's return, not at the request, so a slow
            # failure cannot burn through the cooldown.
            self._pin_retry_not_before = time.monotonic() + _PIN_RETRY_INTERVAL_S
            self._pin_failed_min_bytes = min(self._pin_failed_min_bytes or nbytes, nbytes)
            logger.warning(
                f"[fsdp_turbo] pin_memory failed for a {nbytes / 2**30:.2f} GiB host backup "
                f"({self._pinned_bytes / 2**30:.2f} GiB pinned so far); using pageable and skipping "
                f"pin attempts >= {self._pin_failed_min_bytes} B for {_PIN_RETRY_INTERVAL_S:.0f}s"
            )
            return None
        self._pinned_bytes += nbytes
        return host

    def _repin_if_due(self, storage, host):
        """Swap a pooled pageable backup for a pinned one once the backoff
        window has expired and pinning succeeds again.

        The caller overwrites the returned buffer with the device copy, so the
        stale pageable bytes do not need to be carried over.
        """
        if storage not in self._pageable_keys:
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
        # The offload walks many storages (norm/bias to expert shards); logging
        # inside _try_pinned would only report the first one it pinned.
        if not self._pinned_bytes_logged and self._pinned_bytes:
            self._pinned_bytes_logged = True
            logger.info(
                f"[fsdp_turbo] host backup pool pinned {self._pinned_bytes / 2**30:.2f} GiB "
                "(set RELAX_FSDPTURBO_HOST_POOL=0 to disable)"
            )

    def restore(self):
        for storage in list(self.copies):
            host = self.copies[storage]
            storage.resize_(host.nbytes())
            storage.copy_(host)
            del self.copies[storage]
            if self._host_pool is not None:
                self._host_pool[storage] = host
