# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Backend contract for the optional ``draft`` role.

The ``draft`` role trains a speculative-decoding draft model independently or alongside RL. Relax
owns the *role* (placement, lifecycle, health, non-fatal semantics) but not the
*trainer*: DSpark/EAGLE3/dflash draft training lives in SpecForge, and the
integration that wires it up lives under ``examples/specforge``.

So this module defines only the seam. ``relax/components/draft.py`` loads a
factory by dotted path (``--draft-backend-factory-path``, mirroring
``--rollout-function-path``) and drives it through the four methods below.
Relax therefore never imports ``examples.specforge``; the dependency runs one
way, and a different draft trainer can be substituted without touching Relax.

Why a Protocol and not a base class: the backend runs inside a Ray Serve
replica and owns its own Ray actors, so inheriting from anything Relax-side
would drag import-time dependencies into the backend's process. Duck typing
keeps ``examples/`` importable on a CPU-only box.
"""

from argparse import Namespace
from typing import Any, Callable, Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class DraftTrainerBackend(Protocol):
    """A draft-model trainer driven by the ``draft`` role.

    Lifecycle: ``prepare()`` once, then ``train_forever()``, with ``stop()``
    allowed to race it from the Serve event loop. When ``resource`` contains
    other roles, draft training runs in the background and degrades on error.
    With only draft resources, the caller waits and errors propagate to the
    job. ``get_metrics()`` may be called at any time.

    Every method must be safe against a partially-initialised backend: the
    ``draft`` role is deliberately non-fatal (a draft failure must not take down
    RL), so it calls ``stop()`` even when ``prepare()`` raised.
    """

    def prepare(self, *, pgs: Any, num_gpus: int) -> None:
        """Validate config and allocate resources (worker group, feature
        store).

        ``pgs`` is Relax's placement-group tuple
        ``(pg, reordered_bundle_indices, reordered_gpu_ids)`` as built by
        ``relax/core/service.py:create_placement_group`` — the backend places its
        own actors on those bundles, since ``RayTrainGroup`` is Megatron-only and
        a draft trainer is FSDP. It is None when the role was given no GPUs.

        Raised exceptions follow the resource configuration: degraded for an
        auxiliary RL role and fatal for a standalone finite job.
        """
        ...

    def train_forever(self) -> None:
        """Run the training loop until ``stop()`` or the feature stream ends.

        Blocking is expected. The component decides whether to call this in a
        background thread (auxiliary) or in its awaited Serve request
        (standalone).
        """
        ...

    def stop(self) -> None:
        """Request shutdown and release resources.

        Must be idempotent.
        """
        ...

    def get_metrics(self) -> Dict[str, Any]:
        """Return a JSON-serialisable snapshot for ``/metrics``.

        Must not block on the training loop: it is served on the Serve event
        loop while ``train_forever()`` holds the GPUs.
        """
        ...


DraftBackendFactory = Callable[[Namespace, Optional[dict]], DraftTrainerBackend]
"""Signature of the factory named by ``--draft-backend-factory-path``.

Receives the full Relax config namespace and the Ray ``runtime_env`` (so the
backend can propagate it to actors it creates itself), and returns a
:class:`DraftTrainerBackend`.
"""
