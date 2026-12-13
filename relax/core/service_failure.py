# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Decide which service responses allow Controller recovery."""

import asyncio

from relax.distributed.settlement import InferenceUnavailableError, UnsafeInferenceError


def _ray_cause(error: BaseException) -> BaseException:
    from ray.exceptions import RayTaskError

    while isinstance(error, RayTaskError):
        error = error.cause
    return error


def is_service_cancellation(error: BaseException) -> bool:
    from ray.exceptions import TaskCancelledError

    # Ray Serve's RequestCancelledError is a TaskCancelledError.
    return isinstance(_ray_cause(error), (asyncio.CancelledError, TaskCancelledError))


def is_service_failure(error: BaseException) -> bool:
    """Only a lost service or unsafe distributed work warrants recovery.

    Unwrap Ray transport envelopes only. An application error can itself chain
    a network or storage error without losing the serving process.
    """
    from ray.exceptions import NodeDiedError, RayActorError, WorkerCrashedError
    from ray.serve.exceptions import DeploymentUnavailableError, ReplicaUnavailableError

    error = _ray_cause(error)
    if isinstance(error, RayActorError):
        return not error.actor_init_failed
    return isinstance(
        error,
        (
            WorkerCrashedError,
            NodeDiedError,
            DeploymentUnavailableError,
            ReplicaUnavailableError,
            InferenceUnavailableError,
            UnsafeInferenceError,
        ),
    )
