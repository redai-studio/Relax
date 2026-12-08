# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU workload host.

GPU handles and Router processes belong to the Manager.
"""

import asyncio
from concurrent.futures import Future
from typing import Any

import ray

from relax.engine.inference.phase_plans import PHASE_GENERATE
from relax.engine.rollout.base_types import RolloutCleanupUnconfirmed
from relax.engine.rollout.workload import RolloutWorkload
from relax.utils.http_utils import init_http_client
from relax.utils.tq.lifecycle import attach_tq_client, detach_tq_client
from relax.utils.tracking_utils import init_tracking


@ray.remote(num_cpus=1, num_gpus=0)
class RolloutWorker:
    def __init__(self, args: Any, data_source: Any, manager: Any) -> None:
        self.args = args
        self.manager = manager
        self._close_task: asyncio.Task | None = None
        self.coordinator = args._inference_phase_coordinator
        self._active: set[asyncio.Future] = set()
        init_tracking(args, primary=False)
        init_http_client(args)
        client = attach_tq_client(args.tq_config, role="rollout_worker")
        self._agentic_started = False
        try:
            if getattr(args, "use_agentic_rollout", False):
                from relax.agentic.rollout import bind_agentic_router, init_agentic_resident_pipeline

                init_agentic_resident_pipeline(args, data_source, client)
                self._agentic_started = True
                bind_agentic_router(args.sglang_router_ip, args.sglang_router_port)
            self.workload = RolloutWorkload(args, data_source, client)
        except BaseException:
            if self._agentic_started:
                from relax.agentic.rollout import shutdown_agentic_resident_pipeline

                shutdown_agentic_resident_pipeline()
            detach_tq_client()
            raise

    def configure(self, num_rollout: int, num_rollout_per_epoch: int) -> None:
        self.args.num_rollout = num_rollout
        self.args.num_rollout_per_epoch = num_rollout_per_epoch

    async def _run(self, method: str, *args: Any, **kwargs: Any) -> Any:
        # Resolve the ContextVar inside the worker. Ray serializes actor methods by value.
        from relax.engine.rollout.base_types import rollout_group_cleanup

        if self._close_task is not None:
            raise RuntimeError("Rollout worker is closed")
        worker_loop = asyncio.get_running_loop()

        def track_cleanup(cleanup: asyncio.Future) -> None:
            async def wait_for_cleanup() -> None:
                await cleanup

            # Rollout generation may run on the rollout loop in another
            # thread. Publish ownership before it can return to the worker.
            completion = asyncio.run_coroutine_threadsafe(wait_for_cleanup(), cleanup.get_loop())
            worker_loop.call_soon_threadsafe(self._track_group_cleanup, completion)

        token = rollout_group_cleanup.set(track_cleanup)
        try:
            task = asyncio.create_task(getattr(self.workload, method)(*args, **kwargs))
        finally:
            rollout_group_cleanup.reset(token)
        self._active.add(task)
        try:
            # A caller cancellation must not hide a still-running generation
            # thread from close(), which owns the TransferQueue attachment.
            return await asyncio.shield(task)
        finally:
            if task.done():
                self._active.discard(task)
            else:
                task.add_done_callback(self._active.discard)

    def _track_group_cleanup(self, completion: Future[None]) -> None:
        cleanup = asyncio.wrap_future(completion)
        self._active.add(cleanup)
        cleanup.add_done_callback(self._active.discard)

    async def generate(self, rollout_id: int) -> bool | None:
        await self.coordinator.begin_round.remote()
        await self.manager.begin_rollout.remote(rollout_id)
        complete = await self._run("generate", rollout_id)
        await self.coordinator.complete_round.remote()
        return complete

    async def bind_lora_runtime(self, host: Any) -> None:
        from relax.agentic.rollout import bind_agentic_lora_runtime

        await asyncio.to_thread(bind_agentic_lora_runtime, host)

    async def eval(self, rollout_id: int) -> None:
        await self.coordinator.switch.remote(PHASE_GENERATE)
        await self.manager.begin_rollout.remote(rollout_id)
        await self._run("eval", rollout_id)

    async def drain_eval_judges(self, *args, **kwargs) -> None:
        await self._run("drain_eval_judges", *args, **kwargs)

    def reset_data_window(self, timeout: float = 30.0) -> None:
        from relax.engine.rollout.sglang_rollout import reset_data_window

        if self._active:
            raise RuntimeError("Rollout worker must be idle before resetting its data window")
        reset_data_window(timeout)

    async def run_predict(self, train_step: int) -> None:
        await self.coordinator.switch.remote(PHASE_GENERATE)
        await self.manager.begin_rollout.remote(train_step)
        if self.args.offload_rollout:
            await self.manager.pool_call.remote("onload_kv")
        await self._run("run_predict", train_step)

    async def save(self, rollout_id: int) -> None:
        await self._run("save", rollout_id)

    async def load(self, rollout_id: int | None = None) -> None:
        await self._run("load", rollout_id)

    def get_num_rollout_per_epoch(self) -> int:
        return self.workload.get_num_rollout_per_epoch()

    def get_dynamic_global_batch_size(self) -> int:
        return self.workload.get_dynamic_global_batch_size()

    def reload_function_by_name(self, module_name: str) -> dict:
        return self.workload.reload_function_by_name(module_name)

    def reload_all_functions(self) -> dict:
        return self.workload.reload_all_functions()

    def reload_module(self, module_name: str, module_path: str | None = None) -> dict:
        return self.workload.reload_module(module_name, module_path)

    def get_loaded_modules(self) -> dict:
        return self.workload.get_loaded_modules()

    def get_loaded_functions_info(self) -> dict:
        return self.workload.get_loaded_functions_info()

    async def close(self) -> None:
        if self._close_task is None or (
            self._close_task.done() and isinstance(self._close_task.exception(), RolloutCleanupUnconfirmed)
        ):
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 20.0
        while self._active:
            done, pending = await asyncio.wait(tuple(self._active), timeout=max(0.0, deadline - loop.time()))
            for task in done:
                if not task.cancelled():
                    task.exception()
            self._active.difference_update(done)
            if pending:
                raise RolloutCleanupUnconfirmed(
                    f"Rollout worker cleanup is unconfirmed: {len(pending)} active task(s)"
                )
        try:
            try:
                await self.workload.close()
            finally:
                if getattr(self, "_agentic_started", False):
                    from relax.agentic.rollout import shutdown_agentic_resident_pipeline

                    await asyncio.to_thread(shutdown_agentic_resident_pipeline)
                    self._agentic_started = False
        finally:
            detach_tq_client()
