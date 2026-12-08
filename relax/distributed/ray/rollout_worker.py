# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU workload host.

GPU handles and Router processes belong to the Manager.
"""

import asyncio
from typing import Any

import ray

from relax.engine.inference.phase_plans import PHASE_GENERATE
from relax.engine.rollout.workload import RolloutWorkload
from relax.utils.http_utils import init_http_client
from relax.utils.tq.lifecycle import attach_tq_client, detach_tq_client
from relax.utils.tracking_utils import init_tracking


@ray.remote(num_cpus=1, num_gpus=0)
class RolloutWorker:
    def __init__(self, args: Any, data_source: Any, manager: Any) -> None:
        self.args = args
        self.manager = manager
        self._closed = False
        self.coordinator = args._inference_phase_coordinator
        self._active: set[asyncio.Task] = set()
        init_tracking(args, primary=False)
        init_http_client(args)
        client = attach_tq_client(args.tq_config, role="rollout_worker")
        try:
            self.workload = RolloutWorkload(args, data_source, client)
        except BaseException:
            detach_tq_client()
            raise

    def configure(self, num_rollout: int, num_rollout_per_epoch: int) -> None:
        self.args.num_rollout = num_rollout
        self.args.num_rollout_per_epoch = num_rollout_per_epoch

    async def _run(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if self._closed:
            raise RuntimeError("Rollout worker is closed")
        task = asyncio.create_task(getattr(self.workload, method)(*args, **kwargs))
        self._active.add(task)
        task.add_done_callback(self._active.discard)
        # close() must still see the work if its caller is cancelled.
        return await asyncio.shield(task)

    async def generate(self, rollout_id: int) -> bool | None:
        await self.coordinator.begin_round.remote()
        await self.manager.begin_rollout.remote(rollout_id)
        complete = await self._run("generate", rollout_id)
        await self.coordinator.complete_round.remote()
        return complete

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
        self._closed = True
        if self._active:
            await asyncio.gather(*tuple(self._active), return_exceptions=True)
        try:
            await self.workload.close()
        finally:
            detach_tq_client()
