# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU seams for full production orchestration and real local Ray/Serve.

Model construction, datasets, placement and external managers are substituted.
The real Controller/Service classes, health actor/checker, training scheduler,
task cancellation, component completion methods and RayTrainGroup wait methods
run directly.
"""

import asyncio
import time
from argparse import Namespace
from types import SimpleNamespace

import ray
from ray import serve

from relax.components.actor import Actor
from relax.components.actor_fwd import ActorFwd
from relax.components.recovery import RecoveryGate
from relax.core import controller as controller_module
from relax.core import service as service_module
from relax.distributed.ray.actor_group import RayTrainGroup
from relax.utils.async_utils import run as training_run
from relax.utils.async_utils import shutdown_async_loop
from relax.utils.health_system import HealthChecker, HealthManager


SEND = Actor.func_or_class.__mro__[1].update_weights_fully_async
RECV = ActorFwd.func_or_class.__mro__[1].recv_weight_fully_async


@ray.remote(num_cpus=0)
class WeightGate:
    def __init__(self):
        self._release = asyncio.Event()
        self._entered = set()

    async def wait(self, role):
        self._entered.add(role)
        await self._release.wait()

    def entered(self):
        return sorted(self._entered)

    def release(self):
        self._release.set()


@ray.remote(num_cpus=0.05)
class CPUWeightWorker:
    def __init__(self, role, fail, gate):
        self.role, self.fail, self.gate = role, fail, gate

    def weight(self):
        if self.gate is not None:
            ray.get(self.gate.wait.remote(self.role))
        if self.fail:
            raise RuntimeError("injected CPU weight operation failure")

    def update_weights_fully_async(self, *args, **kwargs):
        self.weight()

    def recv_weight_fully_async(self, *args):
        self.weight()


@serve.deployment(
    ray_actor_options={"num_cpus": 0.1}, graceful_shutdown_timeout_s=0.1, graceful_shutdown_wait_loop_s=0.1
)
class CPUReplica:
    def __init__(self, healthy, role, fail_weights=False, gate=None):
        self.healthy, self.role = healthy, role
        self.step = 0
        self.done = asyncio.Event()
        self.actor_model = object.__new__(RayTrainGroup)
        self.actor_model._actor_handlers = [CPUWeightWorker.remote(role, fail_weights, gate)]
        self._recovery = RecoveryGate(Namespace(), role)

    def update_weights_fully_async(self, **kwargs):
        return SEND(self, **kwargs)

    def recv_weight_fully_async(self, **kwargs):
        return RECV(self, **kwargs)

    async def run(self):
        await self.done.wait()

    async def finish(self):
        self.done.set()

    def report_fault(self):
        return ray.get(self.healthy.report_error.remote(self.role, "CPU component fault"))

    def get_step(self):
        return self.step

    def set_step(self, step):
        self.step = step


class ControlledHealthManager(HealthManager):
    def start(self, on_unhealthy, on_fatal=None):
        self._checker = HealthChecker(
            self.status,
            on_unhealthy,
            on_fatal=on_fatal,
            check_interval=0.01,
            fault_events=self._fault_events,
        )


def cpu_controller_class(ray_adapter, serve_adapter, *, native=False, monkeypatch=None):
    async def noop(*args, **kwargs):
        return None

    patch = monkeypatch.setattr if monkeypatch is not None else setattr
    controller_bindings = {
        "ray": ray_adapter,
        "serve": serve_adapter,
        "HealthManager": HealthManager if native else ControlledHealthManager,
        "require_control_plane_resource": lambda _: None,
        "with_control_plane_affinity": lambda *args: {},
        "resolve_sft_num_rollout": lambda _: None,
        "create_dcs_deployment": lambda **kwargs: (None, "unused"),
        "shutdown_async_loop": shutdown_async_loop if native else (lambda: None),
        "tq": SimpleNamespace(close=lambda: None),
        "close_tq_owner": lambda _owner: None,  # Data-system initialization is also replaced below.
        "recovery_load_path": lambda _: None,
        "time": SimpleNamespace(sleep=lambda _: None, monotonic=time.monotonic),
        "resolve_sft_algo_key": lambda _: "cpu",
        "ALGOS": {"cpu": {role: CPUReplica for role in ("actor", "actor_fwd", "reference", "advantages")}},
        "register_extra_roles": lambda *args: None,
        "run": training_run if native else asyncio.run,
        "set_managed_opd_teacher_on_actor_service": noop,
    }
    for attr, value in controller_bindings.items():
        patch(controller_module, attr, value)

    service_bindings = {
        "recovery_load_path": lambda _: None,
        "time": SimpleNamespace(sleep=lambda _: None),
    }
    for attr, value in service_bindings.items():
        patch(service_module, attr, value)

    class _CPUController(controller_module.Controller):
        # These cases isolate global recovery; local admission has its own runtime tests.
        def _create_inference_recovery_state(self):
            return None

        def _initialize_data_system(self):
            return None

        def _shutdown_agentic_rollout_services(self):
            return None

        def _cleanup_s3_model_weights_after_init(self, *args, **kwargs):
            return None

        def _report_error_to_metrics_service(self, *args, **kwargs):
            return None

        def register_all_serve(self):
            self._cpu_gate = WeightGate.remote() if getattr(self.config, "hold_weights", False) else None
            for role in self.config.cpu_roles:
                self._health_manager.mark_healthy(role)
                svc = object.__new__(service_module.Service)
                svc.role, svc.healthy, svc.config = role, self._health_manager.status, self.config
                svc._start_heartbeat = lambda: None
                svc._stop_heartbeat_thread = lambda: None
                svc._ensure_placement_group = lambda: None
                svc._task_ref = None

                def deploy(pgs=None, svc=svc):
                    svc.handle = serve.run(
                        CPUReplica.bind(
                            svc.healthy, svc.role, getattr(self.config, "fail_weights", False), self._cpu_gate
                        ),
                        name=svc.role,
                        route_prefix=None,
                    )

                def http(role, path, svc=svc, **kwargs):
                    if path == "/get_step":
                        return {"step": 0}
                    if path == "/set_step" and getattr(svc.config, "fail_step", False):
                        raise RuntimeError("injected step restore failure")
                    return {"status": "ok"}

                svc._deploy, svc._http_call = deploy, http
                svc._deploy()
                self.serve_dict[role] = svc

    return _CPUController


def config(**kwargs):
    values = dict(
        use_health_check=True,
        max_global_restart=3,
        use_metrics_service=False,
        use_agentic_rollout=False,
        debug_train_only=False,
        debug_rollout_only=False,
        fully_async=True,
        hybrid=False,
        loss_type=None,
        autoscaler_config=None,
        enable_affinity=True,
        train_backend="megatron",
    )
    return Namespace(**{**values, **kwargs})
