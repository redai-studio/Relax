# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Settlement of distributed operations before resources can be reused."""

import ray


class InferenceUnavailableError(RuntimeError):
    """Generation cannot proceed because the inference service is
    unavailable."""


class UnsafeInferenceError(RuntimeError):
    """An unknown old operation cannot participate in local recovery."""


def is_service_failure(error: BaseException) -> bool:
    """Only a lost service or unsafe distributed work warrants recovery.

    Unwrap Ray transport envelopes only. An application error can itself chain
    a network or storage error without losing the serving process.
    """
    from ray.exceptions import NodeDiedError, RayActorError, RayTaskError, WorkerCrashedError
    from ray.serve.exceptions import DeploymentUnavailableError, ReplicaUnavailableError

    while isinstance(error, RayTaskError):
        error = error.cause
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


def wait_all(refs: list, timeout: float = 600) -> list:
    """An exception from one rank does not prove its peers have stopped."""
    if not refs:
        return []
    ready, pending = ray.wait(refs, num_returns=len(refs), timeout=timeout)
    if pending:
        raise UnsafeInferenceError(f"{len(pending)} inference operations still running; require global restart")
    results, errors = [], []
    for ref in refs:
        try:
            results.append(ray.get(ref))
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[0]
    return results
