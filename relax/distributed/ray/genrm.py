# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM Manager for Generative Reward Model Service.

This module implements a simplified manager for genRM engines, built on top of
``MultiEngineManager`` (parallel bring-up, health check, dead-engine recovery,
onload/offload) with GenRM-specific placement and engine wiring.
"""

import copy
import logging

import ray

from relax.backends.sglang.genrm_config import genrm_engine_env_vars, genrm_inherits_rollout_config
from relax.backends.sglang.sglang_engine import GenRMEngine
from relax.core.node_group_affinity import with_control_plane_affinity
from relax.distributed.ray.engine_env import finalize_engine_env
from relax.distributed.ray.multi_engine_manager import MultiEngineManager, _is_engine_dead  # noqa: F401
from relax.distributed.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, Lock
from relax.utils.env import Envs
from relax.utils.http_utils import init_http_client
from relax.utils.logging_utils import get_logger


logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = get_logger(__name__)

_GENRM_PORT_BASE = 16000
_GENRM_PORT_WINDOW_SIZE = 1000
_MAX_PORT = 65535


@ray.remote(concurrency_groups={"prewarm": 1})
class GenRMManager(MultiEngineManager):
    """Manager for GenRM engines.

    This is a simplified version of RolloutManager focused on:
    - Initializing genRM engines
    - Health checking
    - Onload/offload operations
    """

    def __init__(self, args, pg, bundle_offset: int = 0, port_window_index: int = 0):
        init_http_client(args)

        num_gpu_per_engine = min(args.genrm_num_gpus_per_engine, args.num_gpus_per_node)
        num_slots = 0 if args.debug_train_only else args.genrm_num_gpus // num_gpu_per_engine
        nodes_per_engine = max(1, args.genrm_num_gpus_per_engine // args.num_gpus_per_node)

        self.pg = pg
        self.num_gpu_per_engine = num_gpu_per_engine
        self.bundle_offset = bundle_offset
        self.port_window_index = port_window_index

        super().__init__(
            args,
            num_slots=num_slots,
            nodes_per_engine=nodes_per_engine,
            engine_actor_cls=GenRMEngine,
            skip_init=args.debug_train_only,
            startup_timeout_s=args.rollout_engine_init_timeout,
            log_prefix="GenRM",
        )
        self.num_new_engines = len(self.engines)
        self.genrm_engine_lock = Lock.options(
            **with_control_plane_affinity(self.args, {"num_cpus": 1, "num_gpus": 0})
        ).remote()

    def onload(self, tags=None):
        # In shared mode Actor's post-sync wake only restores policy engines.
        if not getattr(self.args, "_pool_defer_genrm", False):
            super().onload(tags)

    def begin_deferred_scoring(self):
        if not getattr(self.args, "_pool_defer_genrm", False):
            raise RuntimeError("GenRM has not entered the shared pool")
        super().onload()

    @ray.method(concurrency_group="prewarm")
    def prewarm_judges(self, pg_id, bundles, target):
        """Build an isolated prefix.

        Keep get_engine_hosts_ports responsive for existing judges.
        """
        from relax.hot_tune.rollout import update_directory
        from relax.hot_tune.rollout.colocate import WIDTH, retire_slots

        count = target.genrm_replicas - len(self.all_engines)
        if (
            update_directory(self.args) is None
            or count <= 0
            or not self._onloaded
            or target.genrm_defer
            or getattr(self, "_standby", None) is not None
            or self.pg[0].id != pg_id
            or list(self.pg[1]) != list(bundles)
            or (target.rollout_replicas + target.genrm_replicas) * WIDTH != len(bundles)
            or self.args.rollout_num_gpus != (target.rollout_replicas + count) * WIDTH
        ):
            raise RuntimeError("GenRM prewarm does not match the released prefix")
        shadow = copy.copy(self)
        shadow.args = copy.copy(self.args)
        shadow.args.rollout_num_gpus = target.rollout_replicas * WIDTH
        shadow.args.genrm_num_gpus = target.genrm_replicas * WIDTH
        shadow._engine_placements = {}
        shadow._engine_addr_and_ports = {}
        shadow.all_engines = [None] * count
        slots = list(range(count))
        shadow._init_engines(slots)
        try:
            ray.get([engine.release_memory_occupation.remote() for engine in shadow.all_engines], timeout=300)
        except Exception:
            retire_slots(shadow.all_engines, slots)
            raise
        self._standby = (target, shadow)

    def resize_offloaded_pool(self, pg_id, bundles, target):
        """Keep the suffix of the shared PG.

        Surviving judges never change physical GPUs.
        """
        from relax.hot_tune.rollout import update_directory
        from relax.hot_tune.rollout.colocate import WIDTH, retire_slots

        if (
            update_directory(self.args) is None
            or self._onloaded
            or self.bundle_offset
            or self.nodes_per_engine != 1
            or self.num_gpu_per_engine != WIDTH
            or self.pg[0].id != pg_id
            or list(self.pg[1]) != list(bundles)
            or (target.genrm_replicas + (0 if target.genrm_defer else target.rollout_replicas)) * WIDTH != len(bundles)
            or (target.genrm_defer and target.rollout_replicas != target.genrm_replicas)
        ):
            raise RuntimeError("Expected an idle, offloaded GenRM on the same fixed TP8 pool")
        count = target.genrm_replicas
        size = len(self.all_engines)
        config = self.args.genrm_engine_config
        rebuild = config.get("attn_dp_size", 1) != target.genrm_dp
        if not rebuild and count == size and all(e is not None for e in self.all_engines):
            return False
        keep = 0 if rebuild else min(size, count)
        retire_slots(self.all_engines, range(size - keep))
        self.all_engines = [None] * (count - keep) + self.all_engines[size - keep :]
        for attr in ("_engine_placements", "_engine_addr_and_ports"):
            old = getattr(self, attr)
            setattr(self, attr, {k + count - size: v for k, v in old.items() if k >= size - keep})
        self.args.rollout_num_gpus = target.rollout_replicas * WIDTH
        self.args.genrm_num_gpus = count * WIDTH
        self.args._pool_defer_genrm = self.args._genrm_colocate_with_rollout = target.genrm_defer
        self.args.genrm_engine_config = dict(config, attn_dp_size=target.genrm_dp)
        if getattr(self, "_standby", None) is not None:
            expected, shadow = self._standby
            if expected != target or count - keep != len(shadow.all_engines):
                raise RuntimeError("Unexpected GenRM standby layout")
            self.all_engines[: count - keep] = shadow.all_engines
            self._engine_placements.update(shadow._engine_placements)
            self._engine_addr_and_ports.update(shadow._engine_addr_and_ports)
            self._standby = None
        missing = [i for i, e in enumerate(self.all_engines) if e is None]
        self.num_new_engines = self._init_engines(missing)
        try:
            ray.get([self.all_engines[i].release_memory_occupation.remote() for i in missing], timeout=300)
        except Exception:
            retire_slots(self.all_engines, missing)
            raise
        return True

    def get_genrm_engines_and_lock(self):
        return self.engines, self.genrm_engine_lock, self.num_new_engines

    def get_engine_hosts_ports(self):
        """Return a list of (host, port) tuples for each live genRM engine.

        This is used by the GenRM service to send HTTP generation requests
        directly to the underlying SGLang servers.

        The host/port information is captured during engine initialization
        from the addr_and_ports dict passed to ``_allocate_engine_addr_and_ports``.

        ``all_engines`` holds one entry per *node*, so a multi-node engine
        (genrm_num_gpus_per_engine > num_gpus_per_node) occupies
        ``nodes_per_engine`` consecutive ranks. Only node_rank 0 of each group
        runs the SGLang HTTP server -- the followers are compute-only workers
        and answer /generate with 404 -- so stride the same way the
        ``engines`` property does and return head nodes only.

        The list is also compacted over dead engines, so callers must swap it
        and any derived round-robin state together.
        """
        results = []
        for rank in range(0, len(self.all_engines), self.nodes_per_engine):
            engine = self.all_engines[rank]
            if engine is not None and rank in self._engine_addr_and_ports:
                info = self._engine_addr_and_ports[rank]
                results.append((info["host"], info["port"]))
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
        return {"num_cpus": num_gpus, "num_gpus": num_gpus}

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
        return finalize_engine_env(env_vars)

    def _allocate_engine_addr_and_ports(self, *, new_engines):
        return _allocate_genrm_engine_addr_and_ports(
            args=self.args,
            new_engines=new_engines,
            port_window_index=self.port_window_index,
        )


def _allocate_genrm_engine_addr_and_ports(*, args, new_engines, port_window_index=0):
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
    config = getattr(args, "genrm_engine_config", None) or {}
    dist_ports = 30 + config.get("dp_size", 1) * config.get("attn_dp_size", 1)
    window_start = _GENRM_PORT_BASE + port_window_index * _GENRM_PORT_WINDOW_SIZE
    window_end = window_start + _GENRM_PORT_WINDOW_SIZE - 1
    if port_window_index < 0 or window_end > _MAX_PORT:
        raise ValueError(
            f"GenRM port window index {port_window_index} is out of range; "
            f"at most {(_MAX_PORT - _GENRM_PORT_BASE + 1) // _GENRM_PORT_WINDOW_SIZE} instances are supported."
        )

    num_engines_per_node = max(1, min(args.num_gpus_per_node, args.genrm_num_gpus) // args.genrm_num_gpus_per_engine)
    addr_and_ports = {}

    visited_nodes = set()
    for rank, engine in new_engines:
        if rank // num_engines_per_node in visited_nodes:
            continue
        visited_nodes.add(rank // num_engines_per_node)
        num_engines_on_this_node = num_engines_per_node - (rank % num_engines_per_node)

        def get_addr_and_ports(engine):
            # Use a different, bounded port range from rollout (15000).
            start_port = window_start

            def port(consecutive=1):
                nonlocal start_port
                _, port = ray.get(
                    engine._get_current_node_ip_and_free_port.remote(
                        start_port=start_port,
                        consecutive=consecutive,
                        max_port=window_end,
                    )
                )
                start_port = port + consecutive
                return port

            def addr():
                addr, _ = ray.get(engine._get_current_node_ip_and_free_port.remote())
                return addr

            return addr, port

        get_addr, get_port = get_addr_and_ports(engine)

        for i in range(num_engines_on_this_node):
            current_rank = rank + i
            addr_and_ports.setdefault(current_rank, {})
            addr_and_ports[current_rank]["host"] = get_addr()
            addr_and_ports[current_rank]["port"] = get_port()
            addr_and_ports[current_rank]["nccl_port"] = get_port()

        if args.genrm_num_gpus_per_engine > args.num_gpus_per_node:
            num_node_per_engine = args.genrm_num_gpus_per_engine // args.num_gpus_per_node
            if rank % num_node_per_engine == 0:
                # First node in the engine, allocate dist_init_addr port
                dist_init_addr = f"{get_addr()}:{get_port(dist_ports)}"
                for i in range(num_node_per_engine):
                    addr_and_ports.setdefault(rank + i, {})
                    addr_and_ports[rank + i]["dist_init_addr"] = dist_init_addr
        else:
            for i in range(num_engines_on_this_node):
                addr_and_ports.setdefault(rank + i, {})
                addr_and_ports[rank + i]["dist_init_addr"] = f"{get_addr()}:{get_port(dist_ports)}"

    for rank, _ in new_engines:
        for key in ["port", "nccl_port", "dist_init_addr"]:
            assert key in addr_and_ports[rank], f"GenRM engine rank={rank} {key} is not set."
        logger.info(f"Ports for genRM engine rank={rank}: {addr_and_ports[rank]}")

    return addr_and_ports
