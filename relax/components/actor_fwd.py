# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import threading
from argparse import Namespace
from typing import Any

import ray
from fastapi import FastAPI
from ray import serve

from relax.components.background_loop import BackgroundLoopRunner
from relax.components.base import Base
from relax.components.recovery import ROLE_DRAINED, RecoveryGate
from relax.distributed.ray.placement_group import allocate_train_group
from relax.distributed.settlement import UnsafeInferenceError, wait_all
from relax.utils.tq.lifecycle import attach_tq_client


app = FastAPI()


@serve.deployment
@serve.ingress(app)
class ActorFwd(Base):
    def __init__(
        self,
        healthy: Any,
        pgs: Any | None,
        num_gpus: int,
        config: Namespace,
        role: str,
        runtime_env: dict | None = None,
    ) -> None:
        super().__init__()

        self.config = config
        self._lock = threading.RLock()
        self.healthy = healthy
        self.role = role
        self._recovery = RecoveryGate(config, role)

        # Threading primitives so the computation loop doesn't block the Serve/FastAPI thread
        self._stop_event = threading.Event()
        self._loop_runner = BackgroundLoopRunner()
        self.data_system_client = attach_tq_client(
            self.config.tq_config,
            role=self.role,
        )
        self.actor_model = allocate_train_group(
            args=config, num_gpus=num_gpus, pg=pgs, runtime_env=runtime_env, role=self.role
        )
        self.actor_model.init_and_wait(config, role=self.role, with_ref=False)
        self.step = 0

    async def run(self) -> str | None:
        await self._loop_runner.run(self._background_run, before_start=self._reset_consumption)
        return ROLE_DRAINED if self._recovery.drained else None

    def _reset_consumption(self) -> None:
        self.data_system_client.reset_consumption(
            partition_id=f"train_{self.step}",
            task_name="actor_log_probs" if self.role == "actor_fwd" else "ref_log_probs",
        )

    def _background_run(self) -> None:
        try:
            while True:
                if self._stop_event.is_set():
                    self._logger.info(f"{self.role} background loop stopping by request")
                    break

                with self._lock:
                    local_step = self.step

                if local_step >= self.config.num_rollout:
                    self._logger.info(f"All {self.role} steps finished")
                    break

                fields = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
                if getattr(self.config, "multimodal_keys", None) is not None:
                    fields.append("multimodal_train_inputs")
                local_step = self._recovery.admit(local_step, self.data_system_client, fields, self._stop_event)
                if local_step is None:
                    break
                self.step = local_step
                try:
                    self._logger.info(
                        f"{self.role} model computing log prob for step {local_step}/{self.config.num_rollout}"
                    )
                    if self.role == "actor_fwd":
                        self.compute_actor_log_prob(local_step)
                    else:
                        self.compute_ref_log_prob(local_step)
                    self._logger.info(
                        f"{self.role} model computed log prob for step {local_step}/{self.config.num_rollout}"
                    )
                    try:
                        self.healthy.update_heartbeat.remote(self.role, local_step + 1)
                    except Exception:
                        pass
                    with self._lock:
                        self.step = local_step + 1
                except Exception as exc:
                    self._recovery.fail(exc)
                    raise
                finally:
                    self._recovery.leave()

                # Re-check stop flag after the long blocking compute call.
                # This minimises the window between stop() and actual termination.
                if self._stop_event.is_set():
                    self._logger.info(f"{self.role} stop detected after compute, discarding step {local_step} result")
                    break

        except Exception as e:
            error_msg = f"{self.role} failed at step {self.step}: {type(e).__name__}: {e!s}"
            self._logger.exception(error_msg)
            self.healthy.report_error.remote(self.role, error_msg)
            if self._recovery.state is not None or not getattr(self.config, "use_health_check", False):
                raise

    async def stop(self) -> None:
        self._stop_event.set()
        if not await self._loop_runner.join(timeout=5):
            self._logger.warning(
                f"{self.role} background thread did not stop within 5s "
                "(likely blocked in compute/recv_weight), waiting longer..."
            )
            # Wait for the current compute/NCCL operation; timeout does not cancel it.
            if not await self._loop_runner.join(timeout=600):
                self._logger.error(
                    f"{self.role} background thread still alive after 600s. "
                    "Proceeding with restart anyway — stale thread may leak."
                )

    def disconnect_actor(self) -> None:
        wait_all(self.actor_model.async_inference_call("disconnect_actor"))

    async def stop_for_recovery(self, timeout: float = 30) -> list[Any]:
        self._stop_event.set()
        if not await self._loop_runner.join(timeout=timeout):
            raise TimeoutError(f"{self.role} still owns a forward/receive operation")
        wait_all(self.actor_model.async_inference_call("unregister_inference_transport"))
        return self.actor_model.get_recovery_children()

    def recv_weight_fully_async(self, recovery_token: dict | None = None, sync_step: int = 0) -> None:
        from relax.utils.fault_events.receipts import emit_receipt

        operation = "reference_recv" if self.role == "reference" else "actor_fwd_recv"
        try:
            self._recovery.wait_for_maintenance(
                self.actor_model.async_inference_call("recv_weight_fully_async", sync_step)
            )
        except Exception:
            emit_receipt(self, recovery_token, operation, "failed")
            raise
        emit_receipt(self, recovery_token, operation, "succeeded")

    # --- HTTP endpoints for restart / recovery (bypass Ray Serve handle) ---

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

    @app.post("/recv_weight_fully_async")
    def http_recv_weight_fully_async(self) -> dict:
        self.recv_weight_fully_async()
        return {"status": "ok"}

    def compute_actor_log_prob(self, step: int) -> None:
        self._recovery.wait(self.actor_model.async_compute_actor_log_prob(step))
        self._receive_after_forward(step)

    def compute_ref_log_prob(self, step: int) -> None:
        self._recovery.wait(self.actor_model.async_compute_ref_log_prob(step))
        self._receive_after_forward(step)

    def _receive_after_forward(self, step: int) -> None:
        state = self._recovery.state if self.role == "actor_fwd" else None
        if state is not None:
            if ray.get(state.set_fwd_ready.remote(True)) is False:
                return
        try:
            self._recovery.wait(self.actor_model.async_inference_call("recv_weight_fully_async", step))
        except Exception as exc:
            raise UnsafeInferenceError("Forward weight receive failed; require global restart") from exc
        finally:
            if state is not None:
                ray.get(state.set_fwd_ready.remote(False))
        self._recovery.wait(self.actor_model.async_inference_call("finish_forward_metrics", step))
