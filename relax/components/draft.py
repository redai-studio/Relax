# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optional ``draft`` role: trains a speculative-decoding draft model beside
RL.

Design constraints this component exists to satisfy (see the SpecForge draft
design doc, "Draft 进入 Relax 的 RL 闭环"):

The resource configuration determines the role's lifecycle:

- When other roles are present, training runs on a background thread and a
  failure degrades only this role.
- When draft is the only role, ``run()`` blocks until the
  backend finishes and propagates failures to the job entrypoint.

An auxiliary role never calls ``healthy.report_error``. That would flip the role unhealthy,
   the HealthChecker would restart it, and the *third* restart escalates to a
   full global restart (``controller.py``: ``restart_count >= 3``) — i.e. a
   crashing draft trainer would eventually reinitialise the whole job. Instead
   the failure is recorded locally as ``ServiceState.DEGRADED`` and surfaced on
   ``/health`` and ``/metrics``, where an operator (or a dashboard) can see it
   without RL noticing.

The trade-off is deliberate and worth stating plainly: a silently degraded
draft role means speculative decoding quietly stops improving. ``/metrics``
exposes ``degraded`` and ``degraded_reason`` precisely so that is monitorable.

The actual trainer is injected: ``draft_backend_factory_path`` names a factory
returning a ``relax.core.draft_backend.DraftTrainerBackend``. Relax owns the
role and its offline backend drives the installed SpecForge training library.

The factory can be supplied through ``--draft-backend-factory-path`` or custom
configuration. Draft-only jobs use the shared Relax parser without importing
Megatron argument code.
"""

import asyncio
import threading
import time
from argparse import Namespace
from typing import Any, Dict, Optional

from fastapi import FastAPI
from ray import serve

from relax.components.base import Base, ServiceState, ServiceStatus
from relax.core.optional_roles import is_draft_only
from relax.utils.misc import load_function


app = FastAPI()

DRAFT_ROLE = "draft"


@serve.deployment
@serve.ingress(app)
class Draft(Base):
    """Ray Serve replica supervising a draft-model trainer backend."""

    def __init__(
        self,
        healthy: Any,
        pgs: Optional[Any],
        num_gpus: int,
        config: Namespace,
        role: str,
        runtime_env: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.healthy = healthy
        self.role = role
        self.num_gpus = num_gpus
        self._draft_only = is_draft_only(config)

        self._pgs = pgs
        self._state = ServiceState.CREATED
        self._degraded_reason: Optional[str] = None
        self._stop_event = threading.Event()
        self._backend_stop_lock = threading.Lock()
        self._run_thread: Optional[threading.Thread] = None
        self._backend = None

        # Backend construction is itself fallible (bad config, missing SpecForge
        # checkout). Degrade rather than raise: raising here would fail the Serve
        # deployment, which the Controller *does* surface as a job failure —
        # defeating the whole point of a non-critical role.
        try:
            factory_path = getattr(config, "draft_backend_factory_path", None)
            if not factory_path:
                raise ValueError(
                    "draft role requires --draft-backend-factory-path (dotted path to a "
                    "DraftBackendFactory, e.g. relax.backends.specforge.offline_backend.create_backend)"
                )
            self._backend = load_function(factory_path)(config, runtime_env)
            self._logger.info(f"[draft] backend built from {factory_path}")
        except Exception as e:
            if self._draft_only:
                raise
            self._degrade(f"backend construction failed: {type(e).__name__}: {e}")

    # --- lifecycle ---------------------------------------------------------

    async def run(self) -> None:
        """Wait for draft-only jobs; start auxiliary training in background."""
        if self._draft_only:
            await self._run_critical()
            return None

        if self._backend is None:
            self._logger.warning("[draft] no backend; role is a no-op this run")
            return None
        if self._run_thread is not None and self._run_thread.is_alive():
            return None

        self._state = ServiceState.STARTING
        self._run_thread = threading.Thread(target=self._background_run, name="draft-trainer", daemon=True)
        self._run_thread.start()
        return None

    async def _run_critical(self) -> None:
        """Block the caller until the backend finishes, without blocking the
        replica's event loop.

        The controller awaits this handle for the whole job (`controller.py`:
        `[await task_ref for task_ref in task_refs]`), so it must not return
        early. But an offline draft run is hours long, and running it inline
        would pin the Serve replica's user event loop for that entire time:
        Serve probes that loop and marks the replica UNHEALTHY after three
        consecutive timeouts, killing the trainer mid-run ("User event loop
        unresponsive: probe failed 3 consecutive times"). It would also take
        `/health`, `/metrics` and `/stop_service` down with it.

        So the blocking work goes on its own thread and this coroutine polls
        it. As in `stop()`, a raw thread rather than `asyncio.to_thread` —
        Ray's process-wide executor hooks have hung there before.
        """
        if self._backend is None:
            raise RuntimeError("standalone draft backend was not constructed")
        self._state = ServiceState.STARTING
        failure: list[BaseException] = []

        def _train() -> None:
            try:
                self._run_backend()
            except BaseException as e:  # noqa: BLE001 — re-raised on the caller's thread below
                failure.append(e)

        self._run_thread = threading.Thread(target=_train, name="draft-trainer", daemon=True)
        self._run_thread.start()
        while self._run_thread.is_alive():
            await asyncio.sleep(0.5)

        if failure:
            self._state = ServiceState.ERROR
            self._degraded_reason = f"{type(failure[0]).__name__}: {failure[0]}"
            raise failure[0]

    def _background_run(self) -> None:
        try:
            self._run_backend()
        except Exception as e:
            # Terminal for the draft role, invisible to RL by design.
            self._logger.exception(f"[draft] trainer failed: {e}")
            self._degrade(f"{type(e).__name__}: {e}")

    def _run_backend(self) -> None:
        """Execute shared stages; the caller owns failure handling."""
        try:
            self._backend.prepare(pgs=self._pgs, num_gpus=self.num_gpus)
            if self._stop_event.is_set():
                self._logger.info("[draft] stop requested during prepare(); not starting the trainer")
                self._state = ServiceState.STOPPED
                return
            self._state = ServiceState.RUNNING
            self._logger.info("[draft] trainer starting")
            self._backend.train_forever()
            self._state = ServiceState.STOPPED
            self._logger.info("[draft] trainer finished")
        finally:
            self._stop_backend()

    def _stop_backend(self) -> None:
        """Clean up without masking a training error or waiting on another
        stop.

        An external stop may wait for training to finish. Its concurrent call
        must therefore own cleanup while the training thread exits its finally
        block. Later calls can retry after partially completed preparation.
        """
        if self._backend is None or not self._backend_stop_lock.acquire(blocking=False):
            return
        try:
            self._backend.stop()
        except Exception as e:
            self._logger.warning(f"[draft] backend stop() raised (ignored): {e}")
        finally:
            self._backend_stop_lock.release()

    def _degrade(self, reason: str) -> None:
        self._state = ServiceState.DEGRADED
        self._degraded_reason = reason
        # `_healthy` stays True on purpose: Base.get_status() derives state from
        # it, and the health system must keep seeing this role as fine.
        self._logger.error(f"[draft] DEGRADED — RL continues without draft refresh: {reason}")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._backend is not None:
            # Do not use asyncio.to_thread here. Ray installs process-wide
            # executor hooks and shutdown has hung in that default executor.
            stop_thread = threading.Thread(target=self._stop_backend, name="draft-backend-stop", daemon=True)
            stop_thread.start()
            deadline = time.monotonic() + 120
            while stop_thread.is_alive() and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            if stop_thread.is_alive():
                self._logger.warning("[draft] backend stop() still running after 120s")
        if self._run_thread is not None:
            # A draft optimizer step is bounded by one FSDP step, far shorter
            # than an actor step, so this does not need actor_fwd's 600s ladder.
            deadline = time.monotonic() + 120
            while self._run_thread.is_alive() and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            if self._run_thread.is_alive():
                self._logger.warning("[draft] trainer thread still alive after 120s; leaking it")
        if self._state not in (ServiceState.DEGRADED, ServiceState.ERROR):
            self._state = ServiceState.STOPPED

    # --- status ------------------------------------------------------------

    def get_status(self) -> ServiceStatus:
        return ServiceStatus(
            role=self.role,
            state=self._state,
            step=self.step,
            healthy=self._state != ServiceState.ERROR,
            error_message=self._degraded_reason,
            metrics=self.get_metrics(),
        )

    def get_metrics(self) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {
            "state": str(self._state),
            "degraded": self._state == ServiceState.DEGRADED,
            "degraded_reason": self._degraded_reason,
            "profile": "standalone" if self._draft_only else "auxiliary",
        }
        if self._backend is not None:
            try:
                metrics.update(self._backend.get_metrics() or {})
            except Exception as e:
                metrics["metrics_error"] = f"{type(e).__name__}: {e}"
        return metrics

    # --- HTTP endpoints (Service.restart drives these directly) ------------

    @app.get("/get_step")
    def http_get_step(self) -> dict:
        return {"step": self.get_step()}

    @app.post("/set_step")
    def http_set_step(self, step: int) -> dict:
        self.set_step(step)
        return {"status": "ok"}

    @app.post("/stop_service")
    async def http_stop(self) -> dict:
        await self.stop()
        return {"status": "ok"}

    @app.get("/health")
    async def http_health(self) -> dict:
        return {
            "status": "degraded" if self._state == ServiceState.DEGRADED else "healthy",
            "service": self.role,
            "reason": self._degraded_reason,
        }

    @app.get("/metrics")
    async def http_metrics(self) -> dict:
        return self.get_metrics()
