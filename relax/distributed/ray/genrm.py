# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM Manager for Generative Reward Model Service.

This module implements a simplified manager for genRM engines, built on top of
``MultiEngineManager`` (parallel bring-up, health check, dead-engine recovery,
onload/offload) with GenRM-specific placement and engine wiring.
"""

import copy
import logging
import secrets
import time
from collections.abc import Callable
from functools import partial
from threading import Event, Thread
from uuid import uuid4

import ray

from relax.backends.sglang.genrm_config import genrm_engine_env_vars, genrm_inherits_rollout_config
from relax.backends.sglang.genrm_router import GenRMRoute, ManagedGenRMRouter
from relax.backends.sglang.sglang_engine import GenRMEngine
from relax.core.node_group_affinity import (
    genrm_elastic_enabled,
    get_genrm_scale_out_node_group,
    with_control_plane_affinity,
)
from relax.distributed.ray.engine_env import finalize_engine_env
from relax.distributed.ray.genrm_elastic import (
    MAX_CONCURRENT_STARTUPS,
    ElasticReplica,
    GenRMElasticPool,
    allocate_replica,
    remaining,
    wait_for_replica,
)
from relax.distributed.ray.multi_engine_manager import MultiEngineManager, _is_engine_dead  # noqa: F401
from relax.distributed.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, Lock
from relax.utils.env import Envs
from relax.utils.genrm_client import GenRMUnavailable
from relax.utils.http_utils import init_http_client
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_ray_accelerator_kwargs


logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = get_logger(__name__)

_GENRM_PORT_BASE = 16000
_GENRM_PORT_WINDOW_SIZE = 1000
_MAX_PORT = 65535


def _genrm_dist_ports(config):
    config = config or {}
    return 30 + config.get("dp_size", 1) * config.get("attn_dp_size", 1)


def _engines_per_node(args):
    return max(1, min(args.num_gpus_per_node, args.genrm_num_gpus) // args.genrm_num_gpus_per_engine)


def _baseline_port_budget(args):
    # Compute once, before the elastic pool substitutes its own engine topology.
    fixed = _engines_per_node(args) * (2 + _genrm_dist_ports(args.genrm_engine_config))
    per_slot = 2 + _genrm_dist_ports(args.genrm_elastic_config["engine_config"])
    spare = _GENRM_PORT_WINDOW_SIZE - fixed - MAX_CONCURRENT_STARTUPS * per_slot
    if spare < 0:
        raise ValueError("GenRM baseline and concurrent elastic startups exceed the per-instance port window")
    # Leave both sides room to skip occupied ports.
    return fixed + spare // 2


class _GenRMEnginePool(MultiEngineManager):
    def __init__(
        self,
        args,
        pg,
        bundle_offset: int = 0,
        port_window_index: int = 0,
        *,
        elastic_replica: bool = False,
        startup_slot: int = 0,
        baseline_ports: int | None = None,
        wait_for_startup: Callable | None = None,
    ):
        if not elastic_replica:
            init_http_client(args)

        num_gpu_per_engine = min(args.genrm_num_gpus_per_engine, args.num_gpus_per_node)
        num_slots = 0 if args.debug_train_only else args.genrm_num_gpus // num_gpu_per_engine
        nodes_per_engine = max(1, args.genrm_num_gpus_per_engine // args.num_gpus_per_node)

        self.pg = pg
        self.num_gpu_per_engine = num_gpu_per_engine
        self.bundle_offset = bundle_offset
        self.port_window_index = port_window_index
        self._elastic_replica = elastic_replica
        self._startup_slot = startup_slot
        self._baseline_ports = baseline_ports
        if baseline_ports is not None:
            args = copy.copy(args)
            args.genrm_engine_config = {"enable_metrics": True, **(args.genrm_engine_config or {})}
        self._placement_hosts = None
        self._placement_nodes: tuple[str, ...] = ()
        self._elastic_drained = False
        self._shutdown_refs: dict[int, ray.ObjectRef] = {}
        self._wait_for_startup = wait_for_startup or ray.get

        super().__init__(
            args,
            num_slots=num_slots,
            nodes_per_engine=nodes_per_engine,
            engine_actor_cls=GenRMEngine,
            skip_init=args.debug_train_only or elastic_replica,
            startup_timeout_s=args.rollout_engine_init_timeout,
            log_prefix="GenRM",
        )

    def get_engine_hosts_ports(self):
        """Return a list of (host, port) tuples for each live genRM engine.

        Elastic leases use physical endpoints. The fixed pool uses get_genrm_route.

        The host/port information is captured during engine initialization
        from the addr_and_ports dict passed to ``_allocate_engine_addr_and_ports``.

        ``all_engines`` holds one entry per *node*, so a multi-node engine
        (genrm_num_gpus_per_engine > num_gpus_per_node) occupies
        ``nodes_per_engine`` consecutive ranks. Only node_rank 0 of each group
        runs the SGLang HTTP server -- the followers are compute-only workers
        and answer /generate with 404 -- so stride the same way the
        ``engines`` property does and return head nodes only.

        Dead engines are omitted.
        """
        return list(self._baseline_endpoints().values())

    def _baseline_endpoints(self) -> dict[int, tuple[str, int]]:
        results = {}
        for rank in range(0, len(self.all_engines), self.nodes_per_engine):
            engine = self.all_engines[rank]
            if engine is not None and rank in self._engine_addr_and_ports:
                info = self._engine_addr_and_ports[rank]
                results[rank // self.nodes_per_engine] = (info["host"], info["port"])
        return results

    # ------------------------------------------------------------------
    # MultiEngineManager hooks.
    # ------------------------------------------------------------------

    def _resolve_placement(self, rank):
        gpu_idx = rank * self.num_gpu_per_engine + self.bundle_offset
        shared_with_rollout = getattr(self.args, "_genrm_colocate_with_rollout", False)
        if self.args.colocate and not self.args.fully_async and not shared_with_rollout:
            gpu_idx += self.args.rollout_num_gpus

        return self.pg, False, gpu_idx

    def _ray_resource_kwargs(self, rank):
        # Lower default fractional-GPU footprint when sharing bundles with
        # rollout (rollout uses 0.2 per actor; 0.2 + 0.2 risks Ray scheduler
        # rejection).
        shared_with_rollout = getattr(self.args, "_genrm_colocate_with_rollout", False)
        default_ray_num_gpus = 0.1 if shared_with_rollout else 0.2
        num_gpus = getattr(self.args, "genrm_ray_num_gpus", default_ray_num_gpus)
        return {"num_cpus": num_gpus, **get_ray_accelerator_kwargs(num_gpus)}

    def _build_engine_env_vars(self) -> dict[str, str]:
        env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST} | {
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            # See rollout.py: recent SGLang reads SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK
            # (default True) and the deprecation shim value-copies SGL_DISABLE_* into it,
            # so the old DISABLE vars re-enable the check. Set ENABLE=false directly.
            "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
            # NOTE: disable custom all-reduce-v2, same as rollout.py — avoids
            # custom_all_reduce.cuh:37: CUDA error: invalid argument during CUDA graph capture.
            "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2": "0",
        }
        engine_config = self.args.genrm_engine_config or {}
        if genrm_inherits_rollout_config(engine_config) and getattr(self.args, "fp16", False):
            env_vars["SGLANG_MAMBA_CONV_DTYPE"] = "float16"
        # GenRM-only memory/CANN knobs (e.g. SGLANG_NPU_SLEEP_COMM=1 drops the graph
        # pool and HCCL comms on release) stay scoped to the GenRM engines; the
        # rollout engines and training actors must not inherit them.
        for spec in Envs.RELAX_GENRM_EXTRA_ENV_VARS.split(","):
            name, sep, value = spec.strip().partition("=")
            if name:
                env_vars[name] = value
        env_vars.update(genrm_engine_env_vars(engine_config))
        if directory := Envs.RELAX_GENRM_REWARD_BACKUP_DIR:
            # Only frozen reward engines can restore the same snapshot across replicas.
            env_vars["SGLANG_NPU_REWARD_BACKUP_DIR"] = directory
        return finalize_engine_env(env_vars)

    def _allocate_engine_addr_and_ports(self, *, new_engines, deadline: float | None = None):
        return _allocate_genrm_engine_addr_and_ports(
            args=self.args,
            new_engines=new_engines,
            port_window_index=self.port_window_index,
            baseline_ports=self._baseline_ports,
            startup_slot=self._startup_slot if self._elastic_replica else None,
            deadline=deadline,
            wait_for_startup=self._wait_for_startup,
        )

    def _build_engine_ctor_kwargs(self, rank: int) -> dict:
        return {"register_sigterm_handler": True} if self._elastic_replica else {}

    def start_elastic(self, deadline: float) -> None:
        wait = self._wait_for_startup
        self._init_engines(
            list(range(len(self.all_engines))), deadline=deadline, cleanup_on_failure=False, wait_for_init=wait
        )
        # Record every node's session before any rank can load the model.
        timeout = remaining(deadline)
        self._placement_hosts = wait(
            [engine.get_elastic_server_info.remote(timeout=timeout) for engine in self.all_engines], timeout=timeout
        )
        timeout = remaining(deadline)
        wait([engine.start_elastic_server.remote(timeout=timeout) for engine in self.all_engines], timeout=timeout)
        while not wait(self.engines[0].wait_elastic_server.remote(), timeout=remaining(deadline)):
            remaining(deadline)
        if not wait(self.engines[0].health_generate.remote(), timeout=remaining(deadline)):
            raise RuntimeError("New GenRM replica failed its health check")

    def eviction_requested(self, *, require_response: bool = False) -> bool:
        try:
            refs = [engine.requires_elastic_retirement.remote() for engine in self.all_engines if engine is not None]
            if len(refs) != len(self.all_engines):
                return True
            ready, pending = ray.wait(refs, num_returns=len(refs), timeout=2)
            return any(ray.get(ref) for ref in ready) or (require_response and bool(pending))
        except ray.exceptions.RayActorError:
            return True
        except ray.exceptions.RayError:
            logger.warning("Could not verify GenRM replica eviction intent", exc_info=True)
            return require_response

    def recover_elastic(self, request_ids: list[str], deadline: float) -> bool:
        if self.eviction_requested(require_response=True):
            return False
        head = self.engines[0]
        recovered = ray.get(
            head.recover_elastic.remote(request_ids, timeout=remaining(deadline)),
            timeout=remaining(deadline),
        )
        return recovered is True and not self.eviction_requested(require_response=True)

    def retire_elastic(
        self, deadline: float, *, drain: bool, fence: bool, force: bool = False, poll: Callable[[], None] | None = None
    ) -> None:
        if drain and not self._elastic_drained:
            head = self.engines[0]
            if head is not None and force:
                # Let SGLang report an abort/prefix when possible, then stop even
                # if a stalled backend cannot acknowledge the pause.
                timeout = min(2.0, remaining(deadline) / 2)
                try:
                    ray.get(head.pause_generation.remote(timeout=timeout), timeout=timeout)
                except Exception:
                    logger.warning("Could not pause GenRM before forced retirement", exc_info=True)
            elif head is not None:
                try:
                    # Share a backend drain only within this retirement attempt.
                    drain_id = uuid4().hex if poll is not None else None
                    while True:
                        if poll is not None:
                            poll()
                        ref = head.drain_elastic.remote(fence=fence, timeout=remaining(deadline), drain_id=drain_id)
                        if poll is None:
                            ray.get(ref, timeout=remaining(deadline))
                            break
                        if wait_for_replica(ref, timeout=remaining(deadline), poll=poll):
                            break
                except ray.exceptions.RayActorError:
                    # A vanished actor's node or server session is verified below.
                    pass
                except ConnectionError:
                    # A dead server will never answer a drain. Its process
                    # session is still checked by shutdown_elastic below.
                    if ray.get(head.elastic_server_alive.remote(), timeout=remaining(deadline)):
                        raise
            self._elastic_drained = True
        for rank, engine in enumerate(self.all_engines):
            if engine is None:
                continue
            try:
                # Before every session is recorded, no launch gate can open.
                # A gated child dies with its actor, so don't queue shutdown
                # behind a blocked cache warmup or session handshake.
                if not self._elastic_replica or self._placement_hosts is not None:
                    self._shutdown_engine(rank, engine, deadline, poll)
            except ray.exceptions.RayActorError:
                if not self._confirmed_gone(rank, deadline):
                    raise
            else:
                ray.kill(engine)
            self.all_engines[rank] = None

    def _shutdown_engine(self, rank: int, engine, deadline: float, poll: Callable[[], None] | None) -> None:
        # Scale-in and close() share one lane. Keep the RPC across interruptions and local wait timeouts.
        inherited = rank in self._shutdown_refs
        while True:
            if poll is not None:
                poll()
            timeout = remaining(deadline)
            if rank not in self._shutdown_refs:
                self._shutdown_refs[rank] = engine.shutdown_elastic.remote(timeout=timeout)
            try:
                ray.get(self._shutdown_refs[rank], timeout=min(0.05, timeout) if poll is not None else timeout)
            except ray.exceptions.GetTimeoutError:
                if poll is None:
                    raise
                continue
            except Exception as exc:
                del self._shutdown_refs[rank]
                # Only a completed RPC can be retried with the new owner's deadline.
                if inherited and isinstance(exc, TimeoutError):
                    inherited = False
                    continue
                raise
            del self._shutdown_refs[rank]
            return

    def _confirmed_gone(self, rank: int, deadline: float) -> bool:
        from relax.utils.process_utils import check_server_session_exit

        if self._placement_hosts is None:
            # The dead actor could only have spawned a gated child. It cannot
            # start SGLang and the parent-death guard terminates it.
            return True
        node_id = self._placement_nodes[rank]
        if not any(node["Alive"] and node["NodeID"] == node_id for node in ray.nodes()):
            return True
        return check_server_session_exit(self._placement_hosts[rank], timeout=remaining(deadline))


@ray.remote(concurrency_groups={"genrm_scale": 1, "genrm_routing": 1, "prewarm": 1})
class GenRMManager(_GenRMEnginePool):
    """Run baseline phase changes and elastic operations independently."""

    _router: ManagedGenRMRouter | None = None

    def __init__(self, args, pg, bundle_offset: int = 0, port_window_index: int = 0):
        baseline_ports = _baseline_port_budget(args) if genrm_elastic_enabled(args) else None
        super().__init__(args, pg, bundle_offset, port_window_index, baseline_ports=baseline_ports)
        self.num_new_engines = len(self.engines)
        self.genrm_engine_lock = Lock.options(
            **with_control_plane_affinity(self.args, {"num_cpus": 1, "num_gpus": 0})
        ).remote()
        self._elastic = (
            GenRMElasticPool(
                len(self.engines),
                {},
                keep_partial=args.scale_out_partial_success_policy == "keep_partial",
            )
            if genrm_elastic_enabled(args)
            else None
        )
        if self._elastic is None:
            self._router = ManagedGenRMRouter()
        self._publish_baseline(offloaded=False)
        self._maintenance_stop = Event()
        self._maintenance: Thread | None = None

    def begin_deferred_scoring(self):
        if not getattr(self.args, "_pool_defer_genrm", False):
            raise RuntimeError("GenRM has not entered the shared pool")
        self._onload_and_publish(None)

    @ray.method(concurrency_group="prewarm")
    def prewarm_judges(self, pg_id, bundles, target):
        """Build an isolated prefix.

        Keep get_engine_hosts_ports responsive for existing judges.
        """
        from relax.hot_tune.rollout.colocate import prewarm_judges

        prewarm_judges(self, pg_id, bundles, target)

    def resize_offloaded_pool(self, pg_id, bundles, target):
        """Keep the suffix of the shared PG.

        Surviving judges never change physical GPUs.
        """
        from relax.hot_tune.rollout.colocate import resize_offloaded_pool

        return resize_offloaded_pool(self, pg_id, bundles, target)

    def get_genrm_engines_and_lock(self):
        return self.engines, self.genrm_engine_lock, self.num_new_engines

    def get_genrm_route(self) -> GenRMRoute:
        """Resolve one stable router per instance, including after onload recovery."""
        if self._router is None:
            raise RuntimeError("Elastic GenRM requests must use an engine lease")
        if not self._onloaded:
            raise GenRMUnavailable("GenRM engines are offloaded")
        if self._router.running and self._router.route is not None:
            return self._router.route
        heads = [engine for engine in self.engines if engine is not None]
        if not heads:
            raise RuntimeError("No GenRM engines available")
        worker_key = secrets.token_urlsafe(32)
        workers = ray.get([head.get_genrm_worker.remote(worker_key) for head in heads], timeout=60)
        relays, engines, models, widths = zip(*workers, strict=True)
        if len(set(models)) != 1 or len(set(widths)) != 1:
            raise RuntimeError("GenRM workers must agree on served model and attention DP size")
        return self._router.start(
            list(relays), worker_key=worker_key, model=models[0], dp_size=widths[0], engine_urls=engines, timeout=120
        )

    def _retire_engines(self, ranks: list[int]) -> None:
        # A rebuilt head can move to another port. Never leave its old relay registered.
        if ranks and self._router is not None:
            self._router.pause()
        super()._retire_engines(ranks)

    def recover(self) -> set:
        rebuilt = super().recover()
        # A degraded pool may already be routing to the surviving heads.
        if rebuilt and self._router is not None:
            self._router.pause()
        return rebuilt

    def health_check(self) -> bool:
        if self._router is not None and self._router.route is not None and not self._router.running:
            return False
        return super().health_check()

    def _publish_baseline(self, *, offloaded: bool) -> None:
        if self._elastic is not None:
            endpoints = self._baseline_endpoints()
            # A rebuilt head can reuse both the rank and the listening port.
            ids = {rank: self.all_engines[rank * self.nodes_per_engine]._actor_id.hex() for rank in endpoints}
            self._elastic.publish_baseline(endpoints, offloaded=offloaded, instance_ids=ids)

    def onload(self, tags: list[str] | None = None) -> None:
        if getattr(self.args, "_pool_defer_genrm", False):
            return
        self._onload_and_publish(tags)

    def _onload_and_publish(self, tags: list[str] | None) -> None:
        super().onload(tags)
        if self._router is not None and any(head is not None for head in self.engines):
            self.get_genrm_route()
        self._publish_baseline(offloaded=False)

    def offload(self) -> None:
        # Serve replicas cache the endpoint. Stop accepting requests before
        # any head releases memory, including when all engines are healthy.
        if self._router is not None:
            self._router.pause()
        self._publish_baseline(offloaded=True)
        super().offload()
        self._publish_baseline(offloaded=True)

    @ray.method(concurrency_group="genrm_routing")
    def admit_genrm_request(
        self, request_id: str, *, with_rank: bool = False
    ) -> tuple[str, int] | tuple[str, int, int] | None:
        return self._elastic.admit(request_id, with_rank=with_rank) if self._elastic is not None else None

    @ray.method(concurrency_group="genrm_routing")
    def finish_genrm_request(self, request_id: str, uncertain: bool = False) -> bool:
        return self._elastic is not None and self._elastic.finish(request_id, uncertain=uncertain)

    @ray.method(concurrency_group="genrm_routing")
    def describe_genrm(self) -> dict:
        if self._elastic is not None:
            return self._elastic.describe()
        return {
            "engines": [
                {"rank": rank, "url": f"http://{host}:{port}", "status": "active", "elastic": False}
                for rank, (host, port) in self._baseline_endpoints().items()
            ],
            "current_replicas": len(self.engines),
            "min_replicas": len(self.engines),
            "offloaded_replicas": 0,
            "active_requests": 0,
            "draining_replicas": 0,
        }

    @ray.method(concurrency_group="genrm_routing")
    def get_scale_status(self, direction: str, request_id: str) -> dict | None:
        return self._elastic.status(direction, request_id) if self._elastic is not None else None

    @ray.method(concurrency_group="genrm_routing")
    def list_genrm_scale_requests(self, direction: str, status: str | None = None) -> list[dict]:
        return self._elastic.list_requests(direction, status) if self._elastic is not None else []

    @ray.method(concurrency_group="genrm_routing")
    def cancel_genrm_scale_out(self, request_id: str) -> dict | None:
        return self._elastic.cancel_scale_out(request_id) if self._elastic is not None else None

    @ray.method(concurrency_group="genrm_routing")
    def cancel_genrm_scale_out_requests(self, status: str | None, dry_run: bool) -> dict:
        if self._elastic is None:
            return {"succeeded": [], "skipped": []}
        return self._elastic.cancel_scale_out_requests(status, dry_run)

    @ray.method(concurrency_group="genrm_routing")
    def request_scale(
        self,
        direction: str,
        target: int,
        timeout: float,
        *,
        engine_urls: tuple[str, ...] = (),
        force: bool = False,
        dry_run: bool = False,
    ) -> dict:
        if self._elastic is None or self.args.rollout_external:
            return {"status": "INVALID", "error_message": "Use --genrm-elastic with local GenRM engines"}
        receipt, launch = self._elastic.reserve(
            direction, target, timeout, engine_urls=engine_urls, force=force, dry_run=dry_run
        )
        if launch is not None:
            manager = ray.get_runtime_context().current_actor
            manager.execute_genrm_scale.remote(launch)
            if self._maintenance is None:
                interval = getattr(self.args, "eviction_check_interval", 10.0)
                self._maintenance = Thread(target=self._maintain, args=(manager, interval), daemon=True)
                self._maintenance.start()
        return receipt

    def _maintain(self, manager, interval: float) -> None:
        cleanup = None
        while not self._maintenance_stop.wait(interval):
            try:
                # Fence a signalled replica even while the scale lane waits for GPUs.
                self._elastic.fence_evicted_replicas()
                if cleanup is not None and ray.wait([cleanup], timeout=0)[0]:
                    ray.get(cleanup)
                    cleanup = None
                if cleanup is None and self._elastic.needs_cleanup():
                    cleanup = manager.maintain_genrm_replicas.remote()
            except ray.exceptions.RayActorError:
                return
            except Exception:
                cleanup = None
                logger.exception("GenRM elastic maintenance failed")

    @ray.method(concurrency_group="genrm_scale")
    def maintain_genrm_replicas(self) -> None:
        self._elastic.retry_cleanup()

    @ray.method(concurrency_group="genrm_scale")
    def execute_genrm_scale(self, request_id: str) -> None:
        self._elastic.execute(request_id, self._bring_up_elastic)

    def _bring_up_elastic(self, replica: ElasticReplica, deadline: float) -> None:
        wait = partial(wait_for_replica, poll=lambda: self._elastic.poll_scale_out(deadline))
        elastic_config = self.args.genrm_elastic_config
        width = elastic_config["num_gpus_per_engine"]
        binding = allocate_replica(
            replica,
            width,
            self.args.num_gpus_per_node,
            get_genrm_scale_out_node_group(self.args),
            deadline,
            wait,
        )
        if replica.startup_timeout_secs is not None:
            remaining(deadline)  # Reject a late placement before starting actors.
            # The polling closure above follows this deadline through initialization and health checks.
            deadline = time.monotonic() + replica.startup_timeout_secs
            logger.info("GenRM rank=%s placed, startup timeout=%.1fs", replica.rank, replica.startup_timeout_secs)
        config = copy.copy(self.args)
        config.genrm_num_gpus = width
        config.genrm_num_gpus_per_engine = width
        config.genrm_engine_config = elastic_config["engine_config"]
        config._genrm_colocate_with_rollout = False
        config.colocate = False
        config._genrm_elastic_replica = True
        replica.pool = _GenRMEnginePool(
            config,
            binding,
            port_window_index=self.port_window_index,
            elastic_replica=True,
            startup_slot=replica.startup_slot,
            baseline_ports=self._baseline_ports,
            wait_for_startup=wait,
        )
        replica.pool._placement_nodes = replica.nodes
        replica.pool.start_elastic(deadline)
        (replica.endpoint,) = replica.pool.get_engine_hosts_ports()

    @ray.method(concurrency_group="genrm_routing")
    def stop_genrm_admission(self) -> None:
        self._maintenance_stop.set()
        if self._elastic is not None:
            self._elastic.stop_admission()

    @ray.method(concurrency_group="genrm_scale")
    def shutdown_elastic_replicas(self, deadline: float, *, force: bool = False) -> None:
        self._elastic.close(timeout=remaining(deadline), force=force)

    def shutdown(self, *, force: bool = False) -> None:
        self.stop_genrm_admission()
        closing = None
        try:
            try:
                if self._router is not None:
                    self._router.stop()
            finally:
                if getattr(self, "_standby", None) is not None:
                    from relax.hot_tune.rollout.colocate import discard_standby_judges

                    discard_standby_judges(self)
            if self._elastic is not None:
                manager = ray.get_runtime_context().current_actor
                closing = manager.shutdown_elastic_replicas.remote(time.monotonic() + 60, force=force)
        finally:
            super().shutdown()
        if closing is not None:
            ray.get(closing)


def _allocate_genrm_engine_addr_and_ports(
    *,
    args,
    new_engines,
    port_window_index=0,
    baseline_ports: int | None = None,
    startup_slot: int | None = None,
    deadline=None,
    wait_for_startup: Callable | None = None,
):
    """Allocate network addresses and ports for genRM engines.

    Similar to _allocate_rollout_engine_addr_and_ports_normal but for genRM.

    ``port_window_index`` selects a disjoint range per GenRM instance (multi-instance
    --genrm-instances): every instance is a separate GenRMManager that probes
    for free ports independently and in parallel during Serve replica
    initialization, so two instances starting from the same base port can both
    see a given port as free (probe-then-bind race) and then collide when
    their SGLang servers actually bind it.
    """
    # The judge has its own topology, independent of the rollout policy.
    dist_ports = _genrm_dist_ports(getattr(args, "genrm_engine_config", None))
    window_start = _GENRM_PORT_BASE + port_window_index * _GENRM_PORT_WINDOW_SIZE
    window_end = window_start + _GENRM_PORT_WINDOW_SIZE - 1
    if port_window_index < 0 or window_end > _MAX_PORT:
        raise ValueError(
            f"GenRM port window index {port_window_index} is out of range; "
            f"at most {(_MAX_PORT - _GENRM_PORT_BASE + 1) // _GENRM_PORT_WINDOW_SIZE} instances are supported."
        )
    if baseline_ports is not None:
        if startup_slot is None:
            window_end = window_start + baseline_ports - 1
        else:
            size = (_GENRM_PORT_WINDOW_SIZE - baseline_ports) // MAX_CONCURRENT_STARTUPS
            window_start += baseline_ports + startup_slot * size
            window_end = window_start + size - 1

    def get(ref):
        return (wait_for_startup or ray.get)(ref, timeout=None if deadline is None else remaining(deadline))

    # A colocated pool can start partway through a node. Rank alone cannot identify the host.
    addr_and_ports = {}
    next_port = {}

    def allocate(engine, host, consecutive=1):
        _, port = get(
            engine._get_current_node_ip_and_free_port.remote(
                start_port=next_port.get(host, window_start), consecutive=consecutive, max_port=window_end
            )
        )
        next_port[host] = port + consecutive
        return port

    for rank, engine in new_engines:
        host, _ = get(engine._get_current_node_ip_and_free_port.remote())
        addr_and_ports[rank] = dict(host=host, port=allocate(engine, host), nccl_port=allocate(engine, host))

    nodes_per_engine = max(1, args.genrm_num_gpus_per_engine // args.num_gpus_per_node)
    for rank, engine in new_engines:
        if rank % nodes_per_engine == 0:
            host = addr_and_ports[rank]["host"]
            address = f"{host}:{allocate(engine, host, dist_ports)}"
            for i in range(nodes_per_engine):
                addr_and_ports.setdefault(rank + i, {})["dist_init_addr"] = address

    for rank, _ in new_engines:
        for key in ["port", "nccl_port", "dist_init_addr"]:
            assert key in addr_and_ports[rank], f"GenRM engine rank={rank} {key} is not set."
        logger.info(f"Ports for genRM engine rank={rank}: {addr_and_ports[rank]}")

    return addr_and_ports
