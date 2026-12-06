# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fixed-weight target replicas, scheduled through the shared Ray manager."""

from __future__ import annotations

import json
import secrets
import threading
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import ray
from ray.util.placement_group import placement_group

from examples.specforge.config import GenerationServerError, ServerConfig
from relax.backends.sglang.sglang_engine import SGLangEngine
from relax.distributed.ray.multi_engine_manager import MultiEngineManager
from relax.distributed.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST
from relax.utils.logging_utils import get_logger

from .placement import release_placement


logger = get_logger(__name__)


class TargetEnginePool(MultiEngineManager):
    """Driver-owned manager; only the engine slots are Ray actors."""

    def __init__(
        self,
        model_path: str,
        seed: int,
        config: ServerConfig,
        concurrency: int,
        cancel: threading.Event,
        *,
        overrides: dict,
        env_vars: dict[str, str] | None = None,
        scheduler_entrypoint=None,
    ) -> None:
        self.config, self.cancel = config, cancel
        self.scheduler_entrypoint = scheduler_entrypoint
        self.pg = None
        self.env_vars = env_vars or {}
        self.bundle = {"CPU": 1, "GPU": config.tp_size // config.nnodes}
        if node_group := getattr(config, "node_group", None):
            self.bundle.update({f"{node_group}_cpu": 1, f"{node_group}_gpu": self.bundle["GPU"]})
        self.urls: list[str] = []
        self._cleanup_errors: list[Exception] = []
        if concurrency < config.num_replicas:
            raise ValueError("concurrency must be at least num_replicas")
        self._deadline = 0.0
        self.local_gpus = config.tp_size // config.nnodes
        self._api_key = secrets.token_hex(32)
        self.headers = {"Authorization": f"Bearer {self._api_key}"}
        # Construct an inference namespace instead of inheriting policy/teacher
        # defaults (dummy weights, LoRA, offload, routing replay or speculation).
        args = Namespace(
            hf_checkpoint=model_path,
            seed=seed,
            num_gpus_per_node=self.local_gpus,
            rollout_num_gpus_per_engine=config.tp_size,
            sglang_pp_size=1,
            sglang_dp_size=1,
            sglang_ep_size=1,
            offload_rollout=False,
            rollout_external=False,
            fully_async=False,
            train_backend=None,
            sglang_router_ip="",
            sglang_router_port=0,
            sglang_external_model_package=None,
            warm_hf_checkpoint_page_cache=False,
            enable_mtp_training=False,
            optimize_routing_replay=False,
            use_rollout_routing_replay=False,
            use_rollout_indexer_replay=False,
            fp16=False,
        )
        self.overrides = {
            "load_format": "auto",
            "dtype": "auto",
            "base_gpu_id": 0,
            "api_key": self._api_key,
            "allow_auto_truncate": False,
            "max_running_requests": (concurrency + config.num_replicas - 1) // config.num_replicas,
            "mem_fraction_static": config.mem_fraction_static,
            "chunked_prefill_size": config.chunked_prefill_size,
            "moe_runner_backend": config.moe_runner_backend or "auto",
            **overrides,
        }
        super().__init__(
            args,
            num_slots=config.num_replicas * config.nnodes,
            nodes_per_engine=config.nnodes,
            engine_actor_cls=SGLangEngine,
            skip_init=True,
            log_prefix="[SpecForge target]",
            engine_shutdown_timeout=config.shutdown_timeout + 10,
        )

    def _check_startup(self, deadline: float) -> None:
        if self.cancel.is_set():
            raise GenerationServerError("Target startup cancelled; set data_preparation.resume=true to continue")
        if time.monotonic() >= deadline:
            raise GenerationServerError("Target startup timed out; check Ray resources and SGLang worker logs")

    def _wait(self, handles: list[Any], *, deadline: float | None = None) -> list[Any]:
        deadline = self._deadline if deadline is None else deadline
        pending = list(handles)
        while pending:
            self._check_startup(deadline)
            ready, pending = ray.wait(pending, num_returns=1, timeout=max(0, min(0.2, deadline - time.monotonic())))
            for handle in ready:
                ray.get(handle, timeout=0)  # Surface failures before waiting for other nodes.
        self._check_startup(deadline)
        return ray.get(handles, timeout=0)

    def start(self) -> str:
        if not ray.is_initialized():
            raise GenerationServerError("the target pool requires an attached Ray driver")
        # SGLang otherwise falls back to a generic Transformers model without K3.1 capture hooks.
        if json.loads((Path(self.args.hf_checkpoint) / "config.json").read_text()).get("model_type") == "kimi_k31":
            from sglang.srt.models.registry import ModelRegistry

            arch = "KimiK31ForConditionalGeneration"
            if not ModelRegistry.is_arch_supported(arch):
                raise GenerationServerError(f"Kimi K3.1 requires native SGLang support for {arch}")
        self._deadline = time.monotonic() + self.config.startup_timeout
        try:
            self._check_startup(self._deadline)
            # Reserve the whole phase atomically, so concurrent jobs cannot each
            # claim half the replicas while waiting for the other's GPUs.
            bundles = []
            for assignment in self._plan_capacity():
                for node in assignment:
                    bundle = self.bundle.copy()
                    if self.config.nnodes > 1 and self.config.num_replicas > 1:
                        key = f"node:{node['NodeManagerAddress']}"
                        if key not in node["Resources"]:
                            raise GenerationServerError(f"Ray node lacks its placement resource {key}")
                        bundle[key] = 0.001
                    bundles.append(bundle)
            strategy = "PACK"
            if self.config.num_replicas == 1:
                strategy = "STRICT_SPREAD" if self.config.nnodes > 1 else "STRICT_PACK"
            self.pg = placement_group(bundles, strategy=strategy)
            self._wait([self.pg.ready()])
            self._init_engines(list(range(len(self.all_engines))))
            self.urls = self._wait([engine.get_url.remote() for engine in self.engines])
            logger.info(
                f"Target pool ready: replicas={self.config.num_replicas}, TP={self.config.tp_size}, "
                f"nodes/replica={self.config.nnodes}, GPUs={self.config.num_replicas * self.config.tp_size}"
            )
            return self.urls[0]
        except BaseException:
            try:
                self.close()
            except Exception:
                logger.exception("Target cleanup failed after startup failure")
            raise

    def _resolve_placement(self, rank: int) -> tuple[tuple, bool, int]:
        self._check_startup(self._deadline)
        return (self.pg, [rank], [0]), False, 0

    def _plan_capacity(self) -> list[list[dict]]:
        # Check total topology, not a transient available_resources snapshot.
        # PG readiness remains the authority for resources occupied by other jobs.
        live_nodes = [node for node in ray.nodes() if node.get("Alive")]
        capacities = [
            min(int(node["Resources"].get(key, 0)) // count for key, count in self.bundle.items())
            for node in live_nodes
        ]
        replicas, nodes = self.config.num_replicas, self.config.nnodes
        if sum(min(capacity, replicas) for capacity in capacities) < replicas * nodes:
            raise GenerationServerError(
                f"Insufficient Ray node capacity for {replicas} replicas x {nodes} nodes x "
                f"{self.local_gpus} GPUs (one CPU per slot); node slot capacities={capacities}"
            )
        assignments = []
        for _ in range(replicas):
            selected = sorted(range(len(capacities)), key=lambda index: (-capacities[index], index))[:nodes]
            assignments.append([live_nodes[index] for index in selected])
            for index in selected:
                capacities[index] -= 1
        return assignments

    def _ray_resource_kwargs(self, rank: int) -> dict:
        # Reserve every GPU in the node bundle; Ray then maps arbitrary physical
        # GPU IDs to a contiguous CUDA_VISIBLE_DEVICES range for this actor.
        # A second actor thread permits shutdown while init waits for readiness.
        return {"num_cpus": 1, "num_gpus": self.local_gpus, "max_concurrency": 2}

    def _build_engine_env_vars(self) -> dict[str, str]:
        return dict.fromkeys(NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, "0") | {
            "RELAX_OPTIMIZE_ROUTING_REPLAY": "0",
            "RELAX_OPD_PREEXPANDED_PATCH": "0",
            "RELAX_OPD_PER_POS_TOKEN_IDS": "0",
            "RELAX_REPLAY_REFERENCES": "0",
            **self.env_vars,
        }

    def _build_engine_ctor_kwargs(self, rank: int) -> dict:
        self._check_startup(self._deadline)
        return {
            "sglang_overrides": self.overrides,
            "num_gpus_per_engine": self.config.tp_size,
            "startup_timeout": max(0.001, self._deadline - time.monotonic()),
            "shutdown_timeout": self.config.shutdown_timeout,
            "isolate_process_group": True,
            "scheduler_entrypoint": self.scheduler_entrypoint,
        }

    def _allocate_engine_addr_and_ports(self, *, new_engines: list[tuple]) -> dict[int, dict]:
        # Independent jobs can reach allocation before either server binds.
        # Spread probes over bounded windows instead of all starting at 20000.
        # Each replica has a disjoint port window. Its followers are on different
        # hosts; replicas may share a host and must never probe the same window.
        width = min(100, 10000 // self.config.num_replicas)
        start_port = 20000 + secrets.randbelow(10001 - width * self.config.num_replicas)
        handles = [
            engine._get_current_node_ip_and_free_port.remote(
                start_port=start_port + (rank // self.config.nnodes) * width,
                consecutive=3,
                max_port=start_port + (rank // self.config.nnodes + 1) * width - 1,
            )
            for rank, engine in new_engines
        ]
        addresses = self._wait(handles)
        heads = {}
        for (rank, _), (host, port) in zip(new_engines, addresses, strict=True):
            if rank % self.config.nnodes == 0:
                host = f"[{host}]" if ":" in host else host
                heads[rank // self.config.nnodes] = f"{host}:{port + 2}"
        return {
            rank: {
                "host": host,
                "port": port,
                "nccl_port": port + 1,
                "dist_init_addr": heads[rank // self.config.nnodes],
            }
            for (rank, _), (host, port) in zip(new_engines, addresses, strict=True)
        }

    def _build_engine_init_kwargs(self, rank: int, addr_and_ports: dict) -> dict:
        self._check_startup(self._deadline)
        return {
            **addr_and_ports,
            "router_ip": "",
            "router_port": 0,
            "skip_router_registration": True,
            "skip_dcs_registration": True,
        }

    def _wait_for_initialization(self, handles: list[Any]) -> None:
        self._wait(handles)

    def check_health(self) -> None:
        try:
            results = self._wait(
                [engine.is_server_alive.remote() for engine in self.all_engines],
                deadline=time.monotonic() + 5,
            )
            if not all(results):
                raise GenerationServerError(
                    "A target server process exited; set data_preparation.resume=true to restart"
                )
        except Exception as error:
            raise GenerationServerError(f"Target engine unavailable: {error}") from error

    def _shutdown_slots(self, ranks: list[int]) -> None:
        # Submit all shutdowns first and share one deadline across the pool.
        # In particular, cancellation must not take replicas * timeout seconds.
        deadline = time.monotonic() + self._engine_shutdown_timeout
        handles = {}
        for rank in ranks:
            engine = self.all_engines[rank]
            if engine is not None:
                try:
                    handles[rank] = engine.shutdown.remote()
                except Exception as error:
                    self._cleanup_errors.append(error)
        for rank in ranks:
            engine = self.all_engines[rank]
            if engine is not None:
                try:
                    if rank in handles:
                        ray.get(handles[rank], timeout=max(0, deadline - time.monotonic()))
                except Exception as error:
                    self._cleanup_errors.append(error)
                finally:
                    try:
                        ray.kill(engine)
                    except Exception as error:
                        self._cleanup_errors.append(error)
                    self.all_engines[rank] = None
            self._engine_placements.pop(rank, None)
            self._engine_addr_and_ports.pop(rank, None)

    def close(self) -> None:
        try:
            self.shutdown()
        finally:
            pg, self.pg = self.pg, None
            try:
                if pg is not None:
                    release_placement(pg)
            except Exception as error:
                self._cleanup_errors.append(error)
        errors, self._cleanup_errors = self._cleanup_errors, []
        if errors:
            raise GenerationServerError(f"Target pool cleanup failed: {errors}") from errors[0]
