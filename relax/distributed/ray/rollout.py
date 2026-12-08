# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# pyright: reportMissingTypeArgument=false, reportCallIssue=false, reportOptionalMemberAccess=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportUninitializedInstanceVariable=false, reportOptionalIterable=false, reportFunctionMemberAccess=false, reportPossiblyUnboundVariable=false, reportOperatorIssue=false, reportIndexIssue=false, reportReturnType=false

from __future__ import annotations

import asyncio
import copy
import dataclasses
import enum
import inspect
import logging
import multiprocessing
import os
import random
import threading
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Collection, Coroutine
from contextlib import asynccontextmanager
from typing import Any, Optional

import aiohttp
import ray
import requests
import sglang_router
import yaml
from packaging.version import parse
from ray.actor import ActorHandle
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from relax.backends.sglang.sglang_engine import (
    GenRMEngine,
    RouterWorkerCleanup,
    SGLangEngine,
    remove_dead_router_worker,
)
from relax.core.node_group_affinity import (
    elastic_rollout_enabled,
    get_scale_out_node_group,
    with_control_plane_affinity,
)
from relax.distributed.ray.model_router import ModelRouter
from relax.distributed.ray.rollout_scale_types import (
    ScaleInRequest,
    ScaleInStatus,
    ScaleOutMode,  # noqa: F401 - keep the existing import path
    ScaleOutRequest,
    ScaleOutStatus,
)
from relax.distributed.ray.rollout_validation import validate_server_group_gpu_indices
from relax.engine.inference.discovery import new_manager_epoch
from relax.engine.inference.lifecycle import AdmissionLedger
from relax.engine.inference.routing import RoutingError, resolve_model_id
from relax.engine.inference.types import (
    LifecycleState,
    ModelSnapshot,
    ReplicaSnapshot,
    Role,
    RoleSnapshot,
    RoutingSpec,
)
from relax.engine.rewards.async_eval import (
    DeferredReward,
    EvalJudgeError,
    EvalJudgeWorker,
    call_eval_with_deferred_rewards,
    eval_judge_errors,
)
from relax.engine.rollout.base_types import DatasetStateMismatchError, call_rollout_fn
from relax.utils import device as device_utils
from relax.utils import scale_utils, tracking_utils
from relax.utils.env import Envs
from relax.utils.health_monitor import RolloutHealthMonitor
from relax.utils.http_utils import (
    _wrap_ipv6,
    aiohttp_json_post_kwargs,
    find_available_port,
    get_host_info,
    get_router_worker_urls,
    init_http_client,
    post,
)
from relax.utils.logging_utils import get_logger
from relax.utils.metrics.metric_utils import compute_pass_rate, compute_rollout_step, dict_add_prefix
from relax.utils.metrics.rollout_metrics import (
    compute_metrics_from_samples,
    compute_mopd_metrics,  # noqa: F401 - keep the existing import path
    compute_perf_metrics_from_samples,
)
from relax.utils.misc import load_function
from relax.utils.reload_utils import ReloadableMixin
from relax.utils.s3_model_loader import (
    build_runai_streamer_env_for_load,
    prepare_model_maybe_update_args,
)
from relax.utils.scale_utils import PrecheckProbeCategory, ScaleOutFailure, ScaleOutFailureCategory
from relax.utils.tq.lifecycle import attach_tq_client, detach_tq_client
from relax.utils.tracking_utils import init_tracking
from relax.utils.training.train_dump_utils import (
    save_debug_rollout_data,
    save_eval_summary_jsonl,
    save_rollout_result_jsonl,
)
from relax.utils.types import Sample
from relax.utils.utils import get_ray_accelerator_kwargs

from .utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, Lock


logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = get_logger(__name__)


def _resolve_rollout_engine_class(args):
    """Return the rollout engine class for the configured run.

    ``rollout_engine_class_path`` (a dotpath) selects a custom engine such as
    the native-diffusion generation engine; when unset the default text
    ``SGLangEngine`` is returned so existing runs are unaffected (design doc
    8.3).
    """
    class_path = getattr(args, "rollout_engine_class_path", None)
    if class_path:
        return load_function(class_path)
    return SGLangEngine


@dataclasses.dataclass
class EngineGroupConfig:
    """Configuration for a single engine group.

    Attributes:
        worker_type: One of "regular", "prefill", "decode", or "placeholder".
                     "placeholder" reserves GPU slots without creating engines.
        num_gpus: Total number of GPUs for this group.
        num_gpus_per_engine: GPUs per engine for this group.  Overrides the
                             model-level or global ``--rollout-num-gpus-per-engine``.
        overrides: Optional dict of SGLang ``ServerArgs`` field overrides.
                   These are applied on top of the base CLI ``--sglang-*``
                   arguments in ``_compute_server_args``.
    """

    worker_type: str
    num_gpus: int
    num_gpus_per_engine: int | None = None
    overrides: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        valid_types = {"regular", "prefill", "decode", "placeholder"}
        assert self.worker_type in valid_types, (
            f"Invalid worker_type '{self.worker_type}', must be one of {valid_types}"
        )
        assert self.num_gpus > 0, f"num_gpus must be > 0, got {self.num_gpus}"


@dataclasses.dataclass
class ModelConfig:
    """Configuration for a single model deployment.

    Attributes:
        name: Unique name for this model (e.g. "actor", "reward").
        model_path: HF checkpoint path.  Falls back to ``args.hf_checkpoint``.
        num_gpus_per_engine: Default GPUs per engine for all groups in this
                             model.  Individual groups can override.
        engine_groups: Engine group configurations for this model.
    """

    name: str
    model_path: str | None = None
    num_gpus_per_engine: int | None = None
    engine_groups: list[EngineGroupConfig] = dataclasses.field(default_factory=list)

    def resolve(self, args) -> None:
        """Resolve per-group defaults from model-level then args-level
        values."""
        default_gpus_per_engine = self.num_gpus_per_engine or args.rollout_num_gpus_per_engine
        # `args.sglang_hf_checkpoint` lets INT4 QAT runs point SGLang at the
        # source compressed-tensors directory while training-side consumers
        # keep using the auto-cast `args.hf_checkpoint` (BF16 cache).
        default_model_path = self.model_path or args.sglang_hf_checkpoint or args.hf_checkpoint
        for g in self.engine_groups:
            if g.num_gpus_per_engine is None:
                g.num_gpus_per_engine = default_gpus_per_engine
            # Inject model_path into overrides so _compute_server_args picks it up.
            if "model_path" not in g.overrides:
                g.overrides["model_path"] = default_model_path

    @property
    def has_pd_disaggregation(self) -> bool:
        return any(g.worker_type in ("prefill", "decode") for g in self.engine_groups)

    @property
    def total_num_gpus(self) -> int:
        return sum(g.num_gpus for g in self.engine_groups)


@dataclasses.dataclass
class SglangConfig:
    """Configuration for SGLang engine deployment.

    Loaded from ``--sglang-config`` YAML file.

    **Config format**::

        sglang:
          - name: actor
            model_path: /path/to/actor
            num_gpus_per_engine: 2
            engine_groups:
              - worker_type: prefill
                num_gpus: 4
                num_gpus_per_engine: 2
              - worker_type: decode
                num_gpus: 8
                num_gpus_per_engine: 4
          - name: reward
            model_path: /path/to/reward
            engine_groups:
              - worker_type: regular
                num_gpus: 4

    Each model gets its own router.  ``placeholder`` groups reserve GPU
    slots without creating engines.  ``overrides`` are ``ServerArgs``
    field names applied on top of the base ``--sglang-*`` CLI args.
    """

    models: list[ModelConfig]

    @staticmethod
    def from_yaml(path: str) -> "SglangConfig":
        with open(path) as f:
            data = yaml.safe_load(f)

        assert "sglang" in data, (
            f"sglang config must have a 'sglang' key, got {list(data.keys())}. "
            f"Wrap your engine_groups inside a model entry under 'sglang'."
        )
        models = []
        for m in data["sglang"]:
            groups = [EngineGroupConfig(**g) for g in m.get("engine_groups", [])]
            models.append(
                ModelConfig(
                    name=m["name"],
                    model_path=m.get("model_path"),
                    num_gpus_per_engine=m.get("num_gpus_per_engine"),
                    engine_groups=groups,
                )
            )
        return SglangConfig(models=models)

    @staticmethod
    def from_prefill_num_servers(args) -> "SglangConfig":
        """Build a config equivalent to the legacy --prefill-num-servers
        flag."""
        total_gpus = args.rollout_num_gpus
        prefill_gpus = args.prefill_num_servers * args.rollout_num_gpus_per_engine
        decode_gpus = total_gpus - prefill_gpus
        assert decode_gpus > 0, f"No decode GPUs: total {total_gpus}, prefill {prefill_gpus}"
        return SglangConfig(
            models=[
                ModelConfig(
                    name="default",
                    engine_groups=[
                        EngineGroupConfig(worker_type="prefill", num_gpus=prefill_gpus),
                        EngineGroupConfig(worker_type="decode", num_gpus=decode_gpus),
                    ],
                )
            ]
        )

    @property
    def has_pd_disaggregation(self) -> bool:
        return any(m.has_pd_disaggregation for m in self.models)

    @property
    def total_num_gpus(self) -> int:
        return sum(m.total_num_gpus for m in self.models)


class EngineGroupLifecycle(str, enum.Enum):
    ACTIVE = "ACTIVE"
    DRAINING = "DRAINING"
    REMOVING = "REMOVING"
    REMOVED = "REMOVED"


@dataclasses.dataclass
class _EngineInitRecord:
    # Replace only this generation's value, never a shared slot from a GET.
    value: ray.ObjectRef | dict[str, str | int | None]
    pending_router_registration: bool = False
    # Internal cleanup target, not readiness metadata exposed by /engines.
    router_url: str | None = None
    router_cleanup: RouterWorkerCleanup | None = None
    router_removed: bool = False
    dcs_unregistered: bool = False

    @property
    def actor_confirmed_dead(self) -> bool:
        return self.router_cleanup is not None and self.router_cleanup.actor_confirmed_dead

    @property
    def dcs_cleanup_pending(self) -> bool:
        return (self.actor_confirmed_dead or self.router_removed) and not self.dcs_unregistered

    @property
    def cleanup_pending(self) -> bool:
        return self.dcs_cleanup_pending or (self.actor_confirmed_dead and not self.router_removed)


def _get_engine_actor_states() -> Any | None:
    try:
        from ray.actor import ActorHandle
        from ray.core.generated.gcs_pb2 import ActorTableData

        states = ActorTableData.ActorState
        if not callable(getattr(ActorHandle, "_get_local_state", None)) or states.Name(states.ALIVE) != "ALIVE":
            raise RuntimeError("Ray local actor state capability unavailable")
        return states
    except Exception:
        logger.error("Engine observation requires Ray local actor state support", exc_info=True)
        return None


def _read_local_actor_state(engine: Any, actor_states: Any | None) -> tuple[str, str | None]:
    if actor_states is None:
        return "UNKNOWN", "actor_state_unavailable"
    try:
        state = engine._get_local_state()
    except Exception:
        logger.debug("Failed to read local engine actor state", exc_info=True)
        return "UNKNOWN", "actor_state_unavailable"
    try:
        name = actor_states.Name(state) if state is not None else "UNKNOWN"
    except (ValueError, TypeError):
        name = "UNKNOWN"
    except Exception:
        logger.debug("Failed to decode local engine actor state", exc_info=True)
        return "UNKNOWN", "actor_state_unavailable"
    if name == "ALIVE":
        return name, None
    if name == "DEAD":
        return name, "actor_dead_unreconciled"
    return name, "actor_state_unknown" if name == "UNKNOWN" else f"actor_state:{name}"


def _read_engine_metadata(
    group: "EngineGroup", slot: int, engine: Any, record: _EngineInitRecord | None, actor_states: Any | None
) -> tuple[dict[str, str | int | None] | None, str, str | None]:
    metadata, state, issue = None, "ABSENT", None
    if engine is not None:
        state, issue = _read_local_actor_state(engine, actor_states)
        if state == "ALIVE":
            if record is None:
                issue = "missing_record"
            else:
                value = record.value
                if isinstance(value, dict):
                    metadata = value
                else:
                    try:
                        value = ray.get(value, timeout=0)
                    except ray.exceptions.GetTimeoutError:
                        issue = "init_pending"
                    except Exception:
                        logger.debug("Failed to read engine initialization result", exc_info=True)
                        issue = "init_unreadable"
                    else:
                        if (
                            isinstance(value, dict)
                            and {"url", "pid", "node_id"} <= value.keys()
                            and (value["url"] is None or (isinstance(value["url"], str) and bool(value["url"])))
                            and type(value["pid"]) is int
                            and isinstance(value["node_id"], str)
                        ):
                            metadata = {key: value[key] for key in ("url", "pid", "node_id")}
                            record.value = metadata
                        else:
                            issue = "metadata_invalid"
            state, state_issue = _read_local_actor_state(engine, actor_states)
            if state != "ALIVE":
                metadata, issue = None, state_issue
    # Every outcome, including missing records and failed reads, is generation checked.
    if (
        slot >= len(group.all_engines)
        or group.all_engines[slot] is not engine
        or group.engine_init_records.get(slot) is not record
    ):
        metadata, issue = None, "generation_changed"
    elif slot in group.pending_shutdown_indices:
        metadata, issue = None, "shutdown_pending"
    return dict(metadata) if metadata is not None else None, state, issue


@dataclasses.dataclass
class EngineGroup:
    """A group of homogeneous SGLang engines with the same configuration.

    All engines in a group share the same tp_size / nodes_per_engine / pg. A
    RolloutServer may contain multiple EngineGroups (e.g. prefill vs decode in
    PD disaggregation).
    """

    args: Any
    pg: Any  # (placement_group, reordered_bundle_indices, reordered_gpu_ids)
    all_engines: list
    num_gpus_per_engine: int
    num_new_engines: int
    worker_type: str = "regular"  # "regular", "prefill", or "decode"
    rank_offset: int = 0  # cumulative engine count before this group
    gpu_offset: int = 0  # cumulative GPU count before this group
    sglang_overrides: dict = dataclasses.field(default_factory=dict)
    router_ip: str | None = None
    router_port: int | None = None
    is_policy_engine: bool = True
    is_scaled_out: bool = False  # True for groups added via scale-out, False for initial groups
    skip_dcs_registration: bool = False  # Skip DCS registration for scaled-out engines
    skip_router_registration: bool = False  # Skip router registration until weight sync completes
    lifecycle_status: EngineGroupLifecycle = EngineGroupLifecycle.ACTIVE
    eviction_requested: bool = False
    require_router_registration: bool = False  # Verify managed PD registration before publication
    engine_init_records: dict[int, _EngineInitRecord] = dataclasses.field(default_factory=dict)
    pending_shutdown_indices: set[int] = dataclasses.field(default_factory=set)
    role: str = "rollout"
    port_window_index: int = 0

    @property
    def nodes_per_engine(self):
        return max(1, self.num_gpus_per_engine // self.args.num_gpus_per_node)

    @property
    def engines(self):
        """Node-0 engines only (for multi-node serving)."""
        return self.all_engines[:: self.nodes_per_engine]

    def supports_elastic_router_cleanup(self) -> bool:
        return bool(
            self.args.fully_async
            and self.is_scaled_out
            and self.pg is not None
            and self.skip_router_registration
            and self.router_ip
            and self.router_port
            and self.sglang_overrides.get("dp_size", self.args.sglang_dp_size) == 1
            and parse(sglang_router.__version__) >= parse("0.3.0")
        )

    def uses_elastic_registry_cleanup(self) -> bool:
        return self.supports_elastic_router_cleanup() and elastic_rollout_enabled(self.args)

    def cleanup_confirmed_dead_engine(self, engine_index: int, engine: ActorHandle) -> None:
        slot = engine_index * self.nodes_per_engine
        record = self.engine_init_records.get(slot)
        if (
            self.all_engines[slot] is not engine
            or record is None
            or record.router_cleanup is None
            or record.router_cleanup.actor_id != engine._actor_id.hex()
        ):
            return
        record.router_cleanup.actor_confirmed_dead = True
        # A draining group is owned by scale-in. It consumes the same record.
        if self.lifecycle_status is EngineGroupLifecycle.ACTIVE:
            self.cleanup_dead_elastic_registrations(slot)

    def unregister_elastic_dcs(self, slot: int, record: _EngineInitRecord) -> bool:
        cleanup = record.router_cleanup
        if cleanup is None:
            return False
        rank = self.rank_offset + slot
        try:
            response = requests.delete(
                f"{self.args.coordinator_url.rstrip('/')}/unregister",
                params={"role": "rollout", "rank": rank, "actor_id": cleanup.actor_id},
                timeout=3.0,
            )
            if response.status_code != 404 or response.json() != {"detail": "Node not found"}:
                response.raise_for_status()
        except requests.RequestException as error:
            logger.warning("Failed to unregister rollout rank %s from DCS (%s)", rank, type(error).__name__)
            return False
        record.dcs_unregistered = True
        return True

    def cleanup_dead_elastic_registrations(self, slot: int) -> tuple[bool, bool]:
        """Return (router_removed, cleanup_complete) for the current engine."""
        record = self.engine_init_records.get(slot)
        if record is None or record.router_cleanup is None:
            return False, False

        cleanup = record.router_cleanup
        rank = self.rank_offset + slot
        if record.dcs_cleanup_pending:
            self.unregister_elastic_dcs(slot, record)

        try:
            worker_url = record.value["url"] if isinstance(record.value, dict) else record.router_url
            if worker_url is None:
                worker_url = ray.get(record.value, timeout=0)["url"]
            removed = (
                isinstance(worker_url, str)
                and bool(worker_url)
                and remove_dead_router_worker(f"http://{self.router_ip}:{self.router_port}", worker_url, cleanup)
            )
        except Exception as error:
            logger.warning("Cannot read dead engine init metadata for cleanup (%s)", type(error).__name__)
            return False, False
        if removed:
            if record.actor_confirmed_dead:
                record.router_removed = True
            logger.info(
                "Removed dead rollout rank %s from Router: url=%s actor=%s worker_id=%s",
                rank,
                worker_url,
                cleanup.actor_id,
                cleanup.worker_id,
            )
        return removed, removed and not record.dcs_cleanup_pending

    def start_engines(
        self, port_cursors: dict[str, int] | None = None, *, slots: list[int] | None = None
    ) -> tuple[list, dict[str, int]]:
        """Create Ray actors, allocate ports, and fire ``engine.init()``
        without waiting.

        Returns ``(init_handles, port_cursors)`` where *init_handles* is a list
        of Ray ObjectRefs and *port_cursors* maps node IP → next free port.
        The caller should ``ray.get()`` on the handles to block until the
        engines are healthy, and pass *port_cursors* to the next engine group
        so that different groups on the same node don't race for ports.

        Placeholder groups (worker_type="placeholder") skip engine creation entirely.
        """
        if port_cursors is None:
            port_cursors = {}
        if self.args.debug_train_only or self.worker_type == "placeholder":
            self.num_new_engines = 0
            return [], port_cursors

        num_gpu_per_engine = min(self.num_gpus_per_engine, self.args.num_gpus_per_node)

        pg, reordered_bundle_indices, reordered_gpu_ids = self.pg

        validate_server_group_gpu_indices(
            worker_type=self.worker_type,
            gpu_offset=self.gpu_offset,
            num_gpus_per_engine=self.num_gpus_per_engine,
            num_gpu_per_engine=num_gpu_per_engine,
            num_engines=len(self.all_engines),
            num_available_gpus=len(reordered_gpu_ids),
            rollout_num_gpus=self.args.rollout_num_gpus,
            rollout_num_gpus_per_engine=self.args.rollout_num_gpus_per_engine,
        )

        engine_args = copy.copy(self.args)
        engine_args._fsdp_turbo_policy_engine = self.is_policy_engine
        engine_class = SGLangEngine
        if self.role == "genrm":
            engine_class = GenRMEngine
        elif self.role == "rollout":
            engine_class = _resolve_rollout_engine_class(self.args)
        RolloutRayActor = ray.remote(engine_class)

        rollout_engines = []
        for i in slots if slots is not None else range(len(self.all_engines)):
            if self.all_engines[i] is not None:
                continue

            self.engine_init_records.pop(i, None)

            global_rank = self.rank_offset + i
            num_gpus = 0.2
            if self.role == "genrm":
                shared = getattr(self.args, "_genrm_colocate_with_rollout", False)
                num_gpus = getattr(self.args, "genrm_ray_num_gpus", 0.1 if shared else 0.2)
            num_cpus = num_gpus

            # Get the base GPU ID from placement group using gpu_offset.
            gpu_index = self.gpu_offset + i * num_gpu_per_engine
            base_gpu_id = int(reordered_gpu_ids[gpu_index])

            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=reordered_bundle_indices[gpu_index],
            )

            env_vars = dict.fromkeys(NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, "1") | {
                key: os.environ.get(key, default_val)
                for key, default_val in {
                    "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
                    "SGLANG_QSA_DETERMINISTIC_TOPK": "0",
                    "SGLANG_QWEN_SHARED_EXPERT_REDUCE_BEFORE_GATE": "0",
                    "RELAX_QWEN38_FP32_ROUTER": "0",
                    "RELAX_QWEN_ROUTED_FP32_REDUCE": "0",
                    "RELAX_SG_ATTN_TP_FP32_REDUCE": "0",
                    "RELAX_GDN_PREFILL_FP32_PRODUCT": "0",
                    "RELAX_GDN_DECODE_FP32_PRODUCT": "0",
                    "RELAX_GDN_NORM_BF16_ROUND": "0",
                    "RELAX_HC_MCORE_PRECISION": "0",
                    "RELAX_HC_MCORE_PRECISION_SCOPE": "both",
                    "RELAX_GDN_MATCH_TRAINING_CONV": "0",
                    "RELAX_HC_MATCH_TRAINING": "0",
                    "RELAX_MOE_MCORE_WEIGHTED_ACTIVATION": "0",
                    "RELAX_QWEN38_PLE_MCORE_GATE": "0",
                    "RELAX_QWEN38_HC_FIXED_DOWN": "0",
                    "RELAX_GDN_STABLE_SOFTPLUS": "0",
                    "RELAX_GDN_PREFILL_BETA_BF16": "0",
                    "RELAX_GDN_PREFILL_FULLCORE": "0",
                    "RELAX_MOE_MATCH_TRAINING_ROUTED_EXPERT": "0",
                    "RELAX_MOE_MATCH_TRAINING_SHARED_EXPERT": "0",
                    # Mooncake's default 15000-17000 overlaps allocated HTTP ports
                    # before they bind. Use the upper range reserved by ray-job.sh.
                    "MC_MIN_RPC_PORT": "65001",
                    "MC_MAX_RPC_PORT": "65500",
                    # OPD per-position token_ids logprob patch: default off, enabled
                    # via env (affects the student engine too, like the teacher).
                    "RELAX_OPD_PER_POS_TOKEN_IDS": "0",
                    # Native image OPD preserves sampled response IDs through
                    # SGLang's processor; returned IDs are checked per request.
                    "SGLANG_MM_AVOID_RETOKENIZE": "true",
                    # The TP memory-imbalance check is overly conservative under
                    # colocate (the actor occupies GPUs at engine init and is
                    # offloaded before rollout), so disable it. Recent SGLang reads
                    # SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK (default True); the old
                    # SGL(ANG)_DISABLE_* vars are no longer honored — worse, the
                    # deprecation shim value-copies SGL_DISABLE_* into the ENABLE var,
                    # so setting them re-enables the check. Set ENABLE=false directly.
                    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
                    "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
                    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
                    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
                    "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
                    "SLIME_ENABLE_PROFILING": "true",
                    # NOTE(sunhuo): disable custom all-reduce-v2 temporarily, as it may cause custom_all_reduce.cuh:37: CUDA error: invalid argument.
                    "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2": "0",
                }.items()
            }
            # Rollout-only CANN/HCCL performance knobs can hang FSDP backward if training actors inherit them.
            for spec in Envs.RELAX_ROLLOUT_EXTRA_ENV_VARS.split(","):
                name, sep, value = spec.strip().partition("=")
                if name:
                    env_vars[name] = value
            from relax.distributed.replay_manager import reference_environment

            env_vars.update(reference_environment())

            effective_model_path = self.sglang_overrides.get("model_path", self.args.hf_checkpoint)
            effective_load_format = self.sglang_overrides.get(
                "load_format", getattr(self.args, "sglang_load_format", "auto")
            )
            env_vars.update(
                build_runai_streamer_env_for_load(
                    getattr(self.args, "model_source", None),
                    effective_model_path,
                    effective_load_format,
                )
            )
            if getattr(self.args, "fp16", False):
                env_vars["SGLANG_MAMBA_CONV_DTYPE"] = "float16"

            accelerator_kwargs = get_ray_accelerator_kwargs(num_gpus)
            rollout_engine = RolloutRayActor.options(
                num_cpus=num_cpus,
                scheduling_strategy=scheduling_strategy,
                runtime_env={
                    "env_vars": env_vars,
                },
                **accelerator_kwargs,
            ).remote(
                engine_args,
                rank=global_rank,
                worker_type=self.worker_type,
                base_gpu_id=base_gpu_id,
                sglang_overrides=self.sglang_overrides,
                num_gpus_per_engine=self.num_gpus_per_engine,
                register_sigterm_handler=self.is_scaled_out,
            )

            rollout_engines.append((global_rank, rollout_engine))
            self.all_engines[i] = rollout_engine

        self.num_new_engines = len(rollout_engines)

        if self.num_new_engines == 0:
            return [], port_cursors

        if self.role == "genrm":
            from relax.distributed.ray.genrm import _allocate_genrm_engine_addr_and_ports

            addr_and_ports = _allocate_genrm_engine_addr_and_ports(
                args=self.args, new_engines=rollout_engines, port_window_index=self.port_window_index
            )
        elif self.args.rollout_external:
            addr_and_ports = _allocate_rollout_engine_addr_and_ports_external(
                args=self.args, rollout_engines=rollout_engines
            )
        else:
            # Compute base_port from the maximum cursor across all nodes that
            # this group's engines may land on (conservative: just use global max).
            base_port = max(port_cursors.values()) if port_cursors else find_available_port(15000)
            addr_and_ports, port_cursors = _allocate_rollout_engine_addr_and_ports_normal(
                args=self.args,
                rollout_engines=rollout_engines,
                worker_type=self.worker_type,
                num_gpus_per_engine=self.num_gpus_per_engine,
                rank_offset=self.rank_offset,
                base_port=base_port,
            )

        init_handles = []
        for rank, engine in rollout_engines:
            # Match _compute_server_args: group overrides win over allocation.
            engine_addr = addr_and_ports[rank] | self.sglang_overrides
            init_args = addr_and_ports[rank].copy()
            if self.role != "genrm":
                init_args.update(
                    router_ip=self.router_ip,
                    router_port=self.router_port,
                    skip_dcs_registration=self.skip_dcs_registration,
                    skip_router_registration=self.skip_router_registration,
                )
                if self.require_router_registration:
                    init_args["require_router_registration"] = True
            if self.role == "teacher":
                init_args["apply_policy_load_plan"] = False
            init_ref = engine.init.remote(**init_args)
            self.engine_init_records[rank - self.rank_offset] = _EngineInitRecord(
                init_ref,
                pending_router_registration=self.is_scaled_out and self.skip_router_registration,
                router_url=(
                    f"http://{_wrap_ipv6(engine_addr['host'])}:{engine_addr['port']}"
                    if "host" in engine_addr and "port" in engine_addr
                    else None
                ),
                router_cleanup=RouterWorkerCleanup(
                    engine._actor_id.hex(),
                    pd_worker_type=self.worker_type if self.require_router_registration else None,
                    bootstrap_port=engine_addr.get("disaggregation_bootstrap_port"),
                ),
            )
            init_handles.append(init_ref)
        return init_handles, port_cursors

    def offload(self):
        """Fire release_memory_occupation on all engines (non-blocking).

        Returns a list of Ray ObjectRefs.
        """
        return [engine.release_memory_occupation.remote() for engine in self.engines if engine is not None]

    def onload(self, tags: list[str] | None = None):
        """Fire resume_memory_occupation on all engines (non-blocking).

        Returns a list of Ray ObjectRefs.
        """
        return [engine.resume_memory_occupation.remote(tags=tags) for engine in self.engines if engine is not None]

    def healthcheck_engines(self, timeout: float = 5.0) -> set[int]:
        """Check health of engines in this group.

        Returns:
            Set of indices of failed engines.
        """
        failed_indices = set()
        for i, engine in enumerate(self.all_engines):
            if engine is None:
                continue
            try:
                if ray.get(engine.health_generate.remote(timeout=timeout)) is False:
                    failed_indices.add(i)
            except Exception as e:
                logger.warning(f"Engine {i} healthcheck failed: {e}")
                failed_indices.add(i)
        return failed_indices

    def shutdown_engines(self, indices: set[int]) -> None:
        """Shutdown engines at the given indices.

        This removes the engines from the group and unregisters them from
        router and DCS.
        """
        self.pending_shutdown_indices.update(indices)
        failures = []
        for i in indices:
            engine = self.all_engines[i]
            if engine is not None:
                try:
                    ray.get(engine.shutdown.remote(), timeout=10)
                except Exception as e:
                    failures.append((i, e))
                    continue
                try:
                    ray.get(engine.unregister_dcs.remote(), timeout=10)
                except Exception as e:
                    logger.warning(f"Failed to unregister engine {i} from DCS: {e}")
                try:
                    ray.get(engine.unregister_from_router.remote(), timeout=10)
                except Exception as e:
                    logger.warning(f"Failed to unregister engine {i} from router: {e}")
                try:
                    ray.kill(engine)
                except Exception as e:
                    logger.warning(f"Failed to kill engine {i}: {e}")
            self.all_engines[i] = None
            self.pending_shutdown_indices.discard(i)
            logger.info(f"Shutdown engine at index {i}")

        if failures:
            raise RuntimeError(f"Engine resource release is unconfirmed: {failures}") from failures[0][1]


@dataclasses.dataclass
class EngineFinalizeResult:
    """Outcome of finalizing a new engine group's registration."""

    success: bool
    group: "EngineGroup | None" = None
    reason: "ScaleOutFailure | None" = None


@dataclasses.dataclass
class ScaleResult:
    """Outcome of a scale-out sub-step: success flag + optional classified
    failure."""

    success: bool
    reason: "ScaleOutFailure | None" = None


class _WeightSyncTimeoutError(TimeoutError):
    """A remote weight-sync operation timed out and must not be retried."""


@dataclasses.dataclass
class RolloutServer:
    """A model served behind a shared router, with one or more engine groups.

    Each RolloutServer represents one model deployed behind a single router. A
    server may contain multiple EngineGroups with different
    ``num_gpus_per_engine`` (e.g. prefill TP=2, decode TP=4).
    """

    engine_groups: list[EngineGroup]
    router_ip: str | None = None
    router_port: int | None = None
    model_name: str = "default"

    model_router: ModelRouter | None = None
    owned_binding: Any = None
    genrm_engine_lock: Any = None

    def replica_endpoints(self):
        (group,) = self.engine_groups
        width = group.nodes_per_engine
        for head in range(0, len(group.all_engines), width):
            slots = group.all_engines[head : head + width]
            ready = len(slots) == width and all(engine is not None for engine in slots)
            record = group.engine_init_records.get(head)
            yield (
                head,
                record.router_url if record else None,
                ready and group.pending_shutdown_indices.isdisjoint(range(head, head + width)),
            )

    def get_genrm_engines_and_lock(self):
        return self.engines, self.genrm_engine_lock, self.num_new_engines

    def get_engine_hosts_ports(self):
        from urllib.parse import urlsplit

        endpoints = [urlsplit(url) for _, url, ready in self.replica_endpoints() if ready and url]
        return [(endpoint.hostname, endpoint.port) for endpoint in endpoints]

    def unhealthy_ranks(self):
        (group,) = self.engine_groups
        failed = group.healthcheck_engines()
        failed.update(head for head, _, ready in self.replica_endpoints() if not ready)
        return sorted(failed)

    def close_model_router(self):
        endpoint = self.model_router.endpoint
        self.model_router.close()
        if endpoint:
            for engine in self.engines:
                if engine is not None:
                    try:
                        ray.get(engine.detach_model_router.remote(*endpoint), timeout=10)
                    except ray.exceptions.ActorDiedError:
                        pass
            self.model_router.endpoint = None

    def replace_unhealthy_replicas(self, ranks: list[int]) -> None:
        (group,) = self.engine_groups
        self.close_model_router()
        width = group.nodes_per_engine
        heads = {rank // width * width for rank in ranks}
        group.shutdown_engines({slot for head in heads for slot in range(head, head + width)})
        try:
            handles, _ = group.start_engines()
            ray.get(handles)
        except BaseException:
            group.pending_shutdown_indices.update(slot for head in heads for slot in range(head, head + width))
            raise
        self.model_router.start(group.args)
        self.model_router.activate(self.engines)

    def shutdown(self):
        self.close_model_router()
        for group in self.engine_groups:
            group.shutdown_engines(set(range(len(group.all_engines))))
        if self.owned_binding is not None:
            ray.util.remove_placement_group(self.owned_binding[0])
            self.owned_binding = None

    @property
    def engines(self):
        """All node-0 engines across all groups (placeholder groups contribute
        nothing)."""
        return [e for g in self.engine_groups for e in g.engines]

    @property
    def all_engines(self):
        """All engines (including non-node-0) across all groups."""
        return [e for g in self.engine_groups for e in g.all_engines]

    @property
    def num_new_engines(self):
        return sum(g.num_new_engines for g in self.engine_groups)

    @num_new_engines.setter
    def num_new_engines(self, value):
        for g in self.engine_groups:
            g.num_new_engines = value

    @property
    def engine_gpu_counts(self) -> list[int]:
        """Per-engine GPU count for all node-0 engines, parallel to
        ``engines``."""
        return [g.num_gpus_per_engine for g in self.engine_groups for _ in g.engines]

    @property
    def engine_gpu_offsets(self) -> list[int]:
        """Per-engine GPU offset for all node-0 engines, parallel to
        ``engines``.

        Accounts for placeholder groups that occupy GPU slots without creating
        engines.
        """
        offsets = []
        for g in self.engine_groups:
            for j in range(len(g.engines)):
                offsets.append(g.gpu_offset + j * g.num_gpus_per_engine)
        return offsets

    @property
    def nodes_per_engine(self):
        """Nodes per engine.

        Only valid when all active groups share the same value.
        """
        values = {g.nodes_per_engine for g in self.engine_groups}
        if len(values) != 1:
            raise ValueError(f"Heterogeneous nodes_per_engine across groups: {values}")
        return values.pop()

    def recover(self):
        """Recover dead engines across all active groups, overlapping init."""
        groups = list(self.engine_groups)
        for group in groups:
            if group.pending_shutdown_indices:
                self.num_new_engines = 0
                group.shutdown_engines(set(group.pending_shutdown_indices))
        dead_per_group = [[i for i, engine in enumerate(g.all_engines) if engine is None] for g in groups]

        # Managed PD retains static IDs outside the engine actor. Confirm old
        # registrations are gone before replacements can reuse their endpoints.
        for group, dead_indices in zip(groups, dead_per_group, strict=True):
            if not group.require_router_registration:
                continue
            for slot in dead_indices:
                if slot % group.nodes_per_engine:
                    continue
                record = group.engine_init_records.get(slot)
                if (
                    record is None
                    or not record.router_url
                    or record.router_cleanup is None
                    or not remove_dead_router_worker(
                        f"http://{group.router_ip}:{group.router_port}",
                        record.router_url,
                        record.router_cleanup,
                    )
                ):
                    self.num_new_engines = 0
                    raise RuntimeError("Cannot recreate PD engine before its old router registration is removed")

        # FullyAsync can keep updating surviving DCS recipients while cleanup
        # is retried. Do not return None slots to the synchronous weight updater.
        for group, dead_indices in zip(groups, dead_per_group, strict=True):
            if (
                not group.supports_elastic_router_cleanup()
                or group.lifecycle_status is not EngineGroupLifecycle.ACTIVE
            ):
                continue
            for slot in dead_indices:
                if slot % group.nodes_per_engine:
                    continue
                _, cleanup_complete = group.cleanup_dead_elastic_registrations(slot)
                if not cleanup_complete:
                    self.num_new_engines = 0
                    logger.warning(
                        "[Recovery] Deferred recreation until dead engine cleanup: rank=%s", group.rank_offset + slot
                    )
                    return

        all_handles = []
        port_cursors: dict[str, int] = {}
        groups_to_remove = []

        for g_idx, g in enumerate(groups):
            if g.is_scaled_out and g.pg is not None and g.lifecycle_status is not EngineGroupLifecycle.ACTIVE:
                if any(engine is None for engine in g.all_engines):
                    logger.warning(
                        "Skipping recovery for non-active scaled engine group at rank offset %s",
                        g.rank_offset,
                    )
                continue
            if g.pg is None:
                failed_indices = g.healthcheck_engines()
                if failed_indices:
                    logger.warning(
                        f"External engine group {g_idx} has {len(failed_indices)} unhealthy engines, shutting down..."
                    )
                    g.shutdown_engines(failed_indices)

                if all(engine is None for engine in g.all_engines):
                    logger.warning(f"External engine group {g_idx} is completely dead, marking for removal")
                    groups_to_remove.append(g_idx)
                continue
            if g.uses_elastic_registry_cleanup():
                dead_indices = dead_per_group[g_idx]
                nodes_per_engine = g.nodes_per_engine
                if nodes_per_engine > 1:
                    # Rebuild each TP engine together using the snapshot checked above.
                    dead_slots = set(dead_indices)
                    dead_indices = []
                    for head_slot in range(0, len(g.all_engines), nodes_per_engine):
                        engine_slots = range(head_slot, head_slot + nodes_per_engine)
                        if dead_slots.issuperset(engine_slots):
                            dead_indices.extend(engine_slots)
                    dead_per_group[g_idx] = dead_indices
                handles, port_cursors = g.start_engines(port_cursors, slots=dead_indices)
            else:
                handles, port_cursors = g.start_engines(port_cursors)
            all_handles.extend(handles)

        for g_idx in reversed(groups_to_remove):
            group = groups.pop(g_idx)
            if group in self.engine_groups:
                self.engine_groups.remove(group)
            dead_per_group.pop(g_idx)
            logger.info(f"Removed dead external engine group {g_idx}")

        if all_handles:
            try:
                ray.get(all_handles)
            except Exception:
                # init() may fail after the server is healthy but before its
                # required router registration is ready. Retire the entire
                # replacement batch, including pending multi-node peers, so
                # the next recovery cannot mistake those handles for ready
                # engines. Keep the new generation's records for route cleanup.
                self.num_new_engines = 0
                pending_cleanup = [
                    (group, set(indices))
                    for group, indices in zip(groups, dead_per_group, strict=True)
                    if group.pg is not None and indices
                ]
                for group, indices in pending_cleanup:
                    group.pending_shutdown_indices.update(indices)
                failures = []
                for group, indices in pending_cleanup:
                    try:
                        group.shutdown_engines(indices)
                    except Exception as exc:
                        failures.append(exc)
                if failures:
                    raise RuntimeError(f"Recovery resource release is unconfirmed: {failures}") from failures[0]
                raise

        release_handles = []
        new_engines_all = []
        for g, dead_indices in zip(groups, dead_per_group, strict=True):
            if g.pg is None or (g.is_scaled_out and g.lifecycle_status is not EngineGroupLifecycle.ACTIVE):
                continue
            logger.info(f"Recovered {g.num_new_engines} dead rollout engines (worker_type={g.worker_type})")
            assert g.num_new_engines == len(dead_indices), "num_new_engines does not match dead_indices length"
            if g.args.offload_rollout and dead_indices:
                new_engines = [g.all_engines[i] for i in dead_indices]
                release_handles.extend(engine.release_memory_occupation.remote() for engine in new_engines)
                new_engines_all.extend(new_engines)

        if release_handles:
            ray.get(release_handles)
            ray.get(
                [engine.resume_memory_occupation.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS]) for engine in new_engines_all]
            )

    def offload(self):
        """Release memory occupation across all groups (concurrent)."""
        if self.model_router is not None:
            self.close_model_router()
        handles = []
        for g in self.engine_groups:
            handles.extend(g.offload())
        return ray.get(handles) if handles else []

    def onload(self, tags: list[str] | None = None):
        """Resume memory occupation across all groups (concurrent)."""
        handles = []
        for g in self.engine_groups:
            handles.extend(g.onload(tags))
        results = ray.get(handles) if handles else []
        if self.model_router is not None and (tags is None or "kv_cache" in tags):
            self.close_model_router()
            self.model_router.start(self.engine_groups[0].args)
            self.model_router.activate(self.engines)
        return results


# In-process singleton set inside RolloutManager.__init__. Only meaningful
# from code running inside the RolloutManager actor's own process (e.g., a
# custom_reward_post_process function loaded there). Cross-process access
# must go through the Ray handle.
_LOCAL_ROLLOUT_MANAGER: "RolloutManager | None" = None


def get_local_rollout_manager() -> "RolloutManager":
    # Read via sys.modules to defend against the case where an importer of
    # this module gets a different module-object namespace than the one
    # RolloutManager.__init__ wrote into (cloudpickle can create parallel
    # namespaces when materializing @ray.remote classes in workers).
    import sys as _sys

    mgr = getattr(_sys.modules[__name__], "_LOCAL_ROLLOUT_MANAGER", None)
    if mgr is None:
        raise RuntimeError(
            "get_local_rollout_manager() called outside the RolloutManager "
            "actor process, or before it finished __init__. "
            f"module_id={id(_sys.modules[__name__])}, pid={os.getpid()}"
        )
    return mgr


async def _blocking(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Cancellation must not release ownership while a thread still mutates
    engines."""

    def run() -> Any:
        result = fn(*args, **kwargs)
        return asyncio.run(result) if inspect.isawaitable(result) else result

    work = asyncio.create_task(asyncio.to_thread(run))
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(work)
            break
        except asyncio.CancelledError:
            if work.cancelled():
                # The operation itself was cancelled, rather than its caller.
                raise
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return result


class EnginePool:
    role: Role

    def __init__(self) -> None:
        self.static_server: RolloutServer | None = None
        self.servers: dict[str, RolloutServer] | None = None
        self._last_health = 0.0
        self._unconfirmed_posters: dict[str, Any] = {}
        self.ledger = AdmissionLedger(self._confirm_idle)
        self.epoch = new_manager_epoch()
        self.revision = 0
        self._topology: Any = None
        self.state = LifecycleState.STARTING
        self.memory_ready = False
        self._weights_resident = False
        self._transition = asyncio.Lock()
        self._readiness_changed = asyncio.Event()
        self._disposed = False
        self._closing = False
        self._cleanup_task: asyncio.Task | None = None
        self._active_calls: set[asyncio.Future] = set()

    @property
    def static_weights(self) -> bool:
        return self.role is not Role.ROLLOUT

    @property
    def model_names(self) -> Collection[str]:
        return (self.model_id,) if self.static_weights else self.servers

    def _start_server(
        self, args: Any, binding: Any, options: dict[str, Any], total: int, tp: int, overrides: dict
    ) -> None:
        self.model_id = options.get("model_id", "default")
        self.start_sleeping = options.get("start_sleeping", False)
        backend = self.static_server
        offset = options.get("bundle_offset", 0)
        group = EngineGroup(
            args,
            binding,
            [None] * (total // min(tp, args.num_gpus_per_node)),
            tp,
            0,
            gpu_offset=offset,
            role=self.role.value,
            port_window_index=options.get("port_window_index", 0),
            sglang_overrides=overrides,
            skip_dcs_registration=True,
            skip_router_registration=True,
        )
        backend.engine_groups.append(group)
        try:
            handles, _ = group.start_engines()
            ray.get(handles)
            if self.start_sleeping:
                backend.offload()
            else:
                backend.model_router.start(args)
                backend.model_router.activate(backend.engines)
        except BaseException:
            self.dispose_engines()
            raise

    def route_target(self, name: str, cursor: int | None = None) -> str | None:
        router = self.static_server.model_router
        if not router.ready:
            return None
        urls = [url for _, url, complete in self.static_server.replica_endpoints() if complete and url]
        if cursor is None:
            return router.url if urls else None
        return urls[cursor % len(urls)] if urls else None

    def wait_for_topology(self) -> None:
        with self._engine_lifecycle_lock:
            pass

    def observe(self, *, ready: bool, state: LifecycleState) -> tuple[ModelSnapshot, ...]:
        replicas = []
        for rank, url, complete in self.static_server.replica_endpoints():
            available = ready and complete and url is not None
            replicas.append(
                ReplicaSnapshot(
                    f"{self.model_id}/replica-{rank}",
                    LifecycleState.READY if available else state,
                    url,
                    direct_eligible=available,
                )
            )
        return (
            ModelSnapshot(
                self.model_id,
                tuple(replicas),
                state=state,
                router_url=self.static_server.model_router.url,
                admission=self.static_server.model_router.ready
                and any(replica.direct_eligible for replica in replicas),
            ),
        )

    def dispose_engines(self) -> None:
        self.static_server.shutdown()

    async def _initialize_auxiliary(self, args: Any, binding: Any, options: dict[str, Any]) -> None:
        async with self._transition:
            if self._closing:
                raise RuntimeError("Inference manager is closed")

            await _blocking(self.start, args, binding, options)
            self.memory_ready = not self.start_sleeping
            self.state = LifecycleState.READY if self.memory_ready else LifecycleState.SLEEPING
            if not self.memory_ready:
                self.ledger.fences.add("memory")
            self._last_health = asyncio.get_running_loop().time()
            self._readiness_changed.set()

    async def recover_static(self) -> None:
        async with self._transition:
            if self._closing:
                raise RuntimeError("Inference manager is closed")
            if not self.memory_ready or "memory" in self.ledger.fences:
                return
            dead = await _blocking(self.static_server.unhealthy_ranks)
            self._last_health = asyncio.get_running_loop().time()
            if (
                not dead
                and await _blocking(self.static_server.model_router.is_healthy)
                and self.static_server.model_router.ready
            ):
                return
            await self.ledger.drain("health", timeout=120)
            self.state = LifecycleState.DRAINING
            try:
                await _blocking(self.static_server.replace_unhealthy_replicas, dead)
            except BaseException:
                self.state = LifecycleState.DEAD
                self._readiness_changed.set()
                raise
            self.state = LifecycleState.READY
            self._last_health = asyncio.get_running_loop().time()
            self.ledger.fences.discard("health")
            self._readiness_changed.set()

    async def _refresh_static_health(self) -> None:
        if (
            not self._closing
            and not self.ledger.fences
            and not self._transition.locked()
            and not self.ledger.permits
            and asyncio.get_running_loop().time() - self._last_health >= 5
        ):
            await self.recover_static()

    async def snapshot(self) -> RoleSnapshot:
        if self._closing:
            raise RuntimeError("Inference manager is closing")
        ready = self.memory_ready and not self.ledger.fences
        models = self.observe(ready=ready, state=self.state)
        topology = tuple(
            (
                model.model_id,
                model.router_url,
                tuple((item.engine_id, item.base_url, item.state) for item in model.replicas),
                tuple((kind, item.engine_id, item.base_url, item.state) for kind, item in model.pd_workers),
                model.issues,
                model.admission,
            )
            for model in models
        )
        if topology != self._topology:
            self.revision += 1
            self._topology = topology
        names = tuple(model.model_id for model in models)
        return RoleSnapshot(
            self.role,
            self.epoch,
            self.revision,
            "inference",
            models,
            RoutingSpec(default_model=names[0] if names else None, route_key_to_model=tuple((n, n) for n in names)),
        )

    async def admit_request(
        self,
        model: str | None = None,
        route_key: str | None = None,
        replica_cursor: int | None = None,
        target: str | None = None,
    ) -> tuple[str, str, bool, str]:
        if self._closing:
            raise RuntimeError("Inference manager is closing")
        via_router = self.role is Role.ROLLOUT or replica_cursor is None
        if self.role is not Role.ROLLOUT:
            await self._refresh_static_health()
        model_id = resolve_model_id(self.model_names, model, route_key)
        selected = None
        if self.memory_ready and not self.ledger.fences:
            try:
                selected = self.route_target(model_id, replica_cursor)
                if target is not None and selected is not None:
                    if self.static_weights:
                        via_router = target == self.static_server.model_router.url
                        if via_router or any(
                            url == target and ready for _, url, ready in self.static_server.replica_endpoints()
                        ):
                            selected = target
                        else:
                            selected = None
                    elif selected != target:
                        selected = None
            except BlockingIOError:
                pass
        if selected is None:
            raise RoutingError("unavailable", "Model is not accepting requests", status_code=503, model_id=model_id)
        # Target selection and permit registration share one actor-loop turn.
        return selected, model_id, via_router, self.ledger.admit()

    async def wait_ready(self, model_id: str | None = None) -> None:
        """Internal generation pauses across weight, memory and topology
        changes."""

        async def wait() -> None:
            while True:
                self._readiness_changed.clear()
                if self._closing:
                    raise RuntimeError("Inference manager is closing")
                if "scale_out_rollback" in self.ledger.fences:
                    raise RuntimeError("Scale-out rollback resource release is unconfirmed")
                if self.state is LifecycleState.DEAD:
                    raise RuntimeError("Inference manager cannot restore engine residency")
                if self.memory_ready and not self.ledger.fences:
                    names = self.model_names
                    try:
                        if any(self.route_target(name) for name in names if model_id is None or name == model_id):
                            return
                    except BlockingIOError:
                        await asyncio.to_thread(self.wait_for_topology)
                        continue
                await self._readiness_changed.wait()

        try:
            await asyncio.wait_for(wait(), timeout=120)
        except TimeoutError as exc:
            raise TimeoutError("Inference model did not become ready within 120 seconds") from exc

    async def complete_request(self, permit: str) -> None:
        await self.ledger.complete(permit)

    async def retain_unfinished_request(self, permit: str, model_id: str, rids: tuple[str, ...]) -> None:
        await self.ledger.retain_unfinished(permit, model_id, rids)

    async def end_error_stream(self, permit: str, model_id: str) -> None:
        await self.ledger.end_error_stream(permit, model_id)

    async def _confirm_idle(self, models: set[str]) -> None:
        engines = []
        for model in models:
            replicas = (self.static_server if self.static_weights else self.servers[model]).engines
            if not replicas or None in replicas:
                raise RuntimeError(f"Cannot confirm idle replicas for {model} during drain")
            engines.extend(replicas)
        await asyncio.gather(*(engine.flush_cache.remote() for engine in engines))

    async def fail_request_transport(self, permit: str, model_id: str, rids: tuple[str, ...], poster: Any) -> None:
        self._unconfirmed_posters[permit] = poster
        self.ledger.fences.add("transport")
        await self.retain_unfinished_request(permit, model_id, rids)

    async def get_engine_hosts_ports(self) -> list[tuple[str, int]]:
        async with self._transition:
            return await _blocking(self.static_server.get_engine_hosts_ports)

    async def shutdown(self) -> None:
        self.close_admission()
        await self.stop_requests()
        await self.dispose()

    async def get_urls(self) -> list[str]:
        return [
            replica.base_url + "/generate"
            for model in (await self.snapshot()).models
            for replica in model.replicas
            if replica.direct_eligible
        ]

    async def health_check(self) -> bool:
        await self.recover_static()
        return any(model.admission for model in (await self.snapshot()).models)

    async def onload(self) -> None:
        await self.pool_call("onload")

    async def offload(self) -> None:
        await self.pool_call("offload")

    async def pool_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        releasing_weights = method == "set_weight_updating" and not (args[0] if args else kwargs["is_updating"])
        if self._closing and not releasing_weights and not method.startswith("cancel_"):
            raise RuntimeError("Inference manager is closing")
        completed = asyncio.get_running_loop().create_future()
        self._active_calls.add(completed)
        try:
            if method == "recover_rollout_engines":
                # Recovery cannot mutate engine residency during memory transitions.
                async with self._transition:
                    return await self._pool_call(method, *args, **kwargs)
            return await self._pool_call(method, *args, **kwargs)
        finally:
            self._active_calls.discard(completed)
            completed.set_result(None)
            self._readiness_changed.set()

    async def _pool_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if self._disposed:
            raise RuntimeError("Inference manager is not running")
        engines = self.static_server if self.static_weights else self
        if method in {"offload", "onload", "onload_weights", "onload_kv"}:
            async with self._transition:
                if method == "offload":
                    if self.role is not Role.ROLLOUT and self.state is LifecycleState.SLEEPING:
                        return None
                    await self.ledger.drain("memory", timeout=120)
                    self.state = LifecycleState.DRAINING
                    try:
                        await _blocking(self.static_server.offload if self.static_weights else self._offload_local)
                    except BaseException:
                        self.state = LifecycleState.DEAD
                        raise
                    self.memory_ready = False
                    self._weights_resident = False
                    self.state = LifecycleState.SLEEPING
                else:
                    if method == "onload" and not args and not kwargs:
                        if self.state is LifecycleState.READY and self.memory_ready:
                            return None
                        if (
                            self.role is Role.ROLLOUT
                            and self.state is LifecycleState.SLEEPING
                            and self._weights_resident
                        ):
                            method = "onload_kv"
                    # Close admission before even a partial memory transition.
                    await self.ledger.drain("memory", timeout=120)
                    self.state = LifecycleState.ONLOADING
                    try:
                        onload = (
                            self._onload_local
                            if method == "onload" and not self.static_weights
                            else getattr(engines, method)
                        )
                        await _blocking(onload, *args, **kwargs)
                    except BaseException:
                        self.state = LifecycleState.DEAD
                        raise
                    tags = kwargs.get("tags", args[0] if args else None)
                    self.memory_ready = method == "onload_kv" or (
                        method == "onload" and (tags is None or "kv_cache" in tags)
                    )
                    self._weights_resident = self._weights_resident or method == "onload_weights"
                    self.state = LifecycleState.READY if self.memory_ready else LifecycleState.SLEEPING
                    if self.memory_ready:
                        self.ledger.fences.discard("memory")
                return None
        return await self._call_engine_method(method, *args, **kwargs)

    async def _call_engine_method(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return await _blocking(getattr(self.static_server, method), *args, **kwargs)

    def close_admission(self) -> None:
        self._closing = True
        self.ledger.fences.add("shutdown")
        self._readiness_changed.set()

    async def dispose(self) -> None:
        self.close_admission()
        if self._cleanup_task is None or (self._cleanup_task.done() and not self._disposed):
            self._cleanup_task = asyncio.create_task(self._dispose())
        # A cancelled caller can leave while the Manager continues cleanup.
        await asyncio.shield(self._cleanup_task)

    async def stop_requests(self) -> None:
        if self.servers is not None:
            try:
                await _blocking(self.cancel_all_scale_out_requests)
            except Exception:
                logger.exception("Could not cancel scale-out requests; waiting for their owners before cleanup")
        # A running thread may still publish newly created engines. Preserve the
        # owner until it finishes; weight-update release and permits stay live.
        while self._active_calls:
            await asyncio.gather(*(asyncio.shield(task) for task in tuple(self._active_calls)), return_exceptions=True)
        async with self._transition:
            try:
                if self.servers is not None or self.static_server is not None:
                    # Dead engines leave empty slots in the backend topology.
                    handles = self.rollout_engines if self.role is Role.ROLLOUT else self.static_server.engines
                    engines = [engine for engine in handles if engine is not None]
                    if engines:
                        await _blocking(ray.get, [engine.abort_requests.remote() for engine in engines], timeout=10)
            except Exception:
                logger.exception("Could not abort residual requests during shutdown")

    async def _dispose(self) -> None:
        async with self._transition:
            from relax.utils.http_utils import stop_distributed_poster

            await self.ledger.wait_for_active_requests(timeout=10)
            for permit, poster in tuple(self._unconfirmed_posters.items()):
                await stop_distributed_poster(poster)
                del self._unconfirmed_posters[permit]
            if self.servers is not None or self.static_server is not None:
                await _blocking(self.dispose_engines)
                self.servers = None
                self.static_server = None
                self.state = LifecycleState.DEAD
                self.memory_ready = False
                # Pool disposal verifies shutdown of the engines and their Router.
                for permit in tuple(self.ledger.unfinished_requests):
                    await self.ledger.complete(permit)
            await self.ledger.drain("shutdown", timeout=10)
            self._disposed = True


class RolloutEnginePool(EnginePool):
    role = Role.ROLLOUT

    def __init__(self) -> None:
        super().__init__()
        self.requires_weight_confirmation = False
        self.required_weight_version: str | None = None
        self.actor_weight_versions: dict[str, str] = {}
        self._updates: dict[str, str] = {}
        self._sync_replicas: dict[str, dict[str, tuple[Any, int, tuple[str, ...]]]] = {}

    def start(self, args: Any, binding: Any) -> None:
        init_tracking(args, primary=False)
        self.initialize_rollout_engines(args, binding, managed=True)
        self.requires_weight_confirmation = not args.debug_rollout_only
        if self.requires_weight_confirmation:
            self._seed_is_current = lambda group, slots, version: (
                self.required_weight_version == version == self._replica_version(group, slots)
            )
        self.synced_actor_ids = {
            engine._actor_id.hex()
            for server in self.servers.values()
            for engine in server.all_engines
            if engine is not None
        }

    def mark_synced(self, actor_ids: set[str], version: str) -> None:
        self.required_weight_version = version
        self.synced_actor_ids.update(actor_ids)
        self.actor_weight_versions.update(dict.fromkeys(actor_ids, version))

    def _replica_version(self, group: Any, slots: list) -> str | None:
        if len(slots) != group.nodes_per_engine or any(engine is None for engine in slots):
            return None
        identities = tuple(engine._actor_id.hex() for engine in slots)
        if group.is_scaled_out:
            receipt = self._seed_sync_receipts.get(identities[0])
            if receipt is not None and receipt[0] == identities and receipt[1] == self.required_weight_version:
                return receipt[1]
        version = self.actor_weight_versions.get(identities[0])
        if all(self.actor_weight_versions.get(identity) == version for identity in identities):
            return version
        return None

    def _version_ready(self, version: str | None) -> bool:
        return not self.requires_weight_confirmation or (
            version is not None and version == self.required_weight_version
        )

    def _confirmed(self, group: Any, engine: Any, record: Any, metadata: Any, issue: str | None) -> bool:
        return bool(
            engine is not None
            and metadata is not None
            and issue is None
            and record is not None
            and not record.pending_router_registration
            and (group.is_scaled_out or engine._actor_id.hex() in self.synced_actor_ids)
        )

    @staticmethod
    def _required_worker_types(server: Any) -> set[str]:
        if any(group.worker_type in ("prefill", "decode") and group.all_engines for group in server.engine_groups):
            return {"prefill", "decode"}
        return {"regular"}

    @staticmethod
    def _replica_ready(head: int, width: int, slot_count: int, confirmed: Callable[[int], bool]) -> bool:
        return head + width <= slot_count and all(confirmed(i) for i in range(head, head + width))

    def route_target(self, name: str, cursor: int | None = None) -> str | None:
        lock = self._engine_lifecycle_lock
        if not lock.acquire(blocking=False):
            raise BlockingIOError("Rollout topology is busy")
        try:
            server = self.servers[name]
            if (
                not server.router_ip
                or not server.router_port
                or self._training_weight_updating
                or self._scale_out_weight_updating
            ):
                return None

            required = self._required_worker_types(server)
            available = set()
            for group in server.engine_groups:
                if group.worker_type not in required or group.lifecycle_status is not EngineGroupLifecycle.ACTIVE:
                    continue
                slots = group.all_engines
                width = group.nodes_per_engine
                for head in range(0, len(slots), width):
                    replica = slots[head : head + width]
                    version_ready = self._version_ready(self._replica_version(group, replica))
                    if not version_ready:
                        # The Router may still dispatch to this registered replica.
                        if any(
                            engine is not None
                            and (record := group.engine_init_records.get(slot)) is not None
                            and not record.pending_router_registration
                            for slot, engine in enumerate(replica, head)
                        ):
                            return None
                        continue
                    if group.worker_type in available:
                        continue
                    for slot, engine in enumerate(replica, head):
                        record = group.engine_init_records.get(slot)
                        metadata, _, issue = _read_engine_metadata(
                            group, slot, engine, record, self._engine_actor_states
                        )
                        if not self._confirmed(group, engine, record, metadata, issue):
                            break
                    else:
                        if len(replica) == width:
                            available.add(group.worker_type)
            if required <= available:
                return f"http://{_wrap_ipv6(server.router_ip)}:{server.router_port}"
            return None
        finally:
            lock.release()

    def observe(self, *, ready: bool, state: LifecycleState) -> tuple[ModelSnapshot, ...]:
        snapshots = []
        # Re-read generation-checked metadata on each snapshot/admission. Health
        # monitors can replace slots independently of explicit Manager calls.
        lock = self._engine_lifecycle_lock
        if not lock.acquire(blocking=False):
            return tuple(
                ModelSnapshot(name, state=LifecycleState.STARTING, issues=((name, "topology_busy"),))
                for name in self.servers
            )
        try:
            ready = ready and not self._training_weight_updating and not self._scale_out_weight_updating
            for name, server in self.servers.items():
                replicas = []
                workers = []
                issues = []
                available_types = set()
                router_version_ready = True
                for group in list(server.engine_groups):
                    if group.worker_type == "placeholder":
                        continue
                    slots = list(group.all_engines)
                    observations = [
                        _read_engine_metadata(
                            group, slot, engine, group.engine_init_records.get(slot), self._engine_actor_states
                        )
                        for slot, engine in enumerate(slots)
                    ]

                    def confirmed(slot: int) -> bool:
                        engine = slots[slot]
                        record = group.engine_init_records.get(slot)
                        metadata, _, issue = observations[slot]
                        return self._confirmed(group, engine, record, metadata, issue) and (
                            group.lifecycle_status is EngineGroupLifecycle.ACTIVE
                        )

                    for slot, engine in enumerate(slots):
                        record = group.engine_init_records.get(slot)
                        metadata, actor_state, issue = observations[slot]
                        identity = f"{name}/engine-{group.rank_offset + slot}"
                        pending = record is not None and record.pending_router_registration
                        unsynced = (
                            engine is not None
                            and not group.is_scaled_out
                            and engine._actor_id.hex() not in self.synced_actor_ids
                        )
                        if slot % group.nodes_per_engine == 0:
                            version = self._replica_version(group, slots[slot : slot + group.nodes_per_engine])
                            version_ready = self._version_ready(version)
                            eligible = version_ready and self._replica_ready(
                                slot, group.nodes_per_engine, len(slots), confirmed
                            )
                        if (
                            engine is not None
                            and not version_ready
                            and group.lifecycle_status is EngineGroupLifecycle.ACTIVE
                        ):
                            unsynced = True
                            if record is not None and not pending:
                                router_version_ready = False
                        if issue or pending or unsynced:
                            issues.append(
                                (identity, issue or ("weights_pending" if unsynced else "router_registration_pending"))
                            )
                        replica_state = state
                        if actor_state in ("DEAD", "ABSENT"):
                            replica_state = LifecycleState.DEAD
                        elif not eligible:
                            replica_state = LifecycleState.STARTING
                        elif ready:
                            replica_state = LifecycleState.READY
                        replica = ReplicaSnapshot(
                            identity,
                            replica_state,
                            metadata.get("url") if metadata else None,
                            weight_version=version,
                        )
                        if slot % group.nodes_per_engine == 0:
                            if group.worker_type in ("prefill", "decode"):
                                workers.append((group.worker_type, replica))
                            else:
                                replicas.append(replica)
                        if slot % group.nodes_per_engine == 0 and eligible and replica_state is LifecycleState.READY:
                            available_types.add(group.worker_type)
                serves = ready and router_version_ready and self._required_worker_types(server) <= available_types
                router = (
                    f"http://{_wrap_ipv6(server.router_ip)}:{server.router_port}"
                    if server.router_ip and server.router_port
                    else None
                )
                snapshots.append(
                    ModelSnapshot(
                        name,
                        tuple(replicas),
                        router,
                        LifecycleState.READY if serves and router else state,
                        admission=bool(serves and router),
                        required_weight_version=self.required_weight_version,
                        pd_workers=tuple(workers),
                        issues=tuple(issues),
                    )
                )
            return tuple(snapshots)
        finally:
            lock.release()

    def dispose_engines(self) -> None:
        self.dispose_rollout_engines()
        self._dispose_locks()

    def _dispose_locks(self) -> None:
        for name in ("rollout_engine_lock", "_weight_sync_lock"):
            actor = getattr(self, name, None)
            if actor is not None:
                ray.kill(actor)

    async def initialize(self, args: Any, binding: Any) -> dict[str, Any]:
        async with self._transition:
            if self._closing:
                raise RuntimeError("Inference manager is closed")
            if self.servers is None:
                self._owner_loop = asyncio.get_running_loop()
                await _blocking(self.start, args, binding)
                self._on_eviction_settled = lambda: self._owner_loop.call_soon_threadsafe(self._readiness_changed.set)
                self.memory_ready = True
                self.state = LifecycleState.READY
                self._readiness_changed.set()
            primary = next(iter(self.servers))
            return self.get_router_address(primary)

    def _capture_sync_replicas(self, token: str, heads: set[str] | None = None) -> None:
        replicas = {}
        with self._engine_lifecycle_lock:
            for server in self.servers.values():
                for group in server.engine_groups:
                    width = group.nodes_per_engine
                    for first in range(0, len(group.all_engines), width):
                        slots = group.all_engines[first : first + width]
                        if len(slots) == width and all(engine is not None for engine in slots):
                            identities = tuple(engine._actor_id.hex() for engine in slots)
                            if heads is None or identities[0] in heads:
                                replicas[identities[0]] = (group, first, identities)
            previous = self._sync_replicas.get(token)
            if previous is not None:
                replicas = {
                    head: replica
                    for head, replica in replicas.items()
                    if head in previous and previous[head][2] == replica[2]
                }
            self._sync_replicas[token] = replicas

    def _confirmed_recipients(self, token: str, heads: set[str]) -> set[str]:
        confirmed = set()
        with self._engine_lifecycle_lock:
            for head in heads & self._sync_replicas[token].keys():
                group, first, identities = self._sync_replicas[token][head]
                current = tuple(
                    engine._actor_id.hex() if engine is not None else None
                    for engine in group.all_engines[first : first + len(identities)]
                )
                if current == identities:
                    confirmed.update(identities)
        return confirmed

    async def begin_weight_update(self, source: str = "backend") -> str:
        if self._closing:
            raise RuntimeError("Inference manager is not running")
        token = uuid.uuid4().hex
        self._updates[token] = source
        await self.ledger.drain(token, timeout=120)
        return token

    async def capture_dcs_recipients(self, token: str) -> None:
        await _blocking(self._capture_sync_replicas, token)

    async def end_weight_update(self, token: str, weight_version: str) -> None:
        if self._updates[token] != "dcs" and not self._closing:
            recipients = await _blocking(self._confirmed_recipients, token, set(self._sync_replicas[token]))
            self.mark_synced(recipients, weight_version)
        del self._sync_replicas[token]
        del self._updates[token]
        self.ledger.fences.discard(token)
        self.ledger.fences.discard("recovery")
        self._readiness_changed.set()

    async def begin_rollout(self, rollout_id: int) -> None:
        if self._closing:
            raise RuntimeError("Inference manager is not running")
        self._begin_generation()
        self.rollout_id = rollout_id
        for monitor in self._health_monitors:
            if not monitor.is_checking_enabled():
                monitor.resume()

    async def _call_engine_method(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if method == "set_weight_updating":
            updating = args[0] if args else kwargs["is_updating"]
            async with self._transition:
                if updating:
                    self.ledger.fences.add("fully_async")
                    accepted = await _blocking(self.set_weight_updating, True)
                    if not accepted:
                        self.ledger.fences.discard("fully_async")
                        return False
                    await self.ledger.drain("fully_async", timeout=120)
                else:
                    await _blocking(self.set_weight_updating, False)
                    self.ledger.fences.discard("fully_async")
                    self.ledger.fences.discard("recovery")
                return True
        if method == "recover_rollout_engines":
            await self.ledger.drain("recovery", timeout=120)
        if method == "register_recovered_engines":
            heads = set(args[0] if args else kwargs.pop("synced_actor_ids"))
            token = kwargs.pop("weight_token")
            recipients = await _blocking(self._confirmed_recipients, token, heads)
            version = kwargs.pop("weight_version")
            if not kwargs.pop("base_weights_confirmed", True):
                # An adapter-only update cannot establish the base weights of a replacement.
                for head in heads & self._sync_replicas[token].keys():
                    identities = self._sync_replicas[token][head][2]
                    if any(identity not in self.actor_weight_versions for identity in identities):
                        recipients.difference_update(identities)
            result = await _blocking(self.register_recovered_engines, sorted(recipients))
            self.mark_synced(recipients, version)
            return result
        if method == "sync_weights_for_scaled_out_engines":
            version = self.required_weight_version
            kwargs.update(
                required_version=version,
                confirmed_actor_ids={
                    identity for identity, synced in self.actor_weight_versions.items() if synced == version
                },
            )
        if method == "get_rollout_engines_and_lock" and "weight_token" in kwargs:
            token = kwargs.pop("weight_token")

            def select_engines():
                with self._engine_lifecycle_lock:
                    result = self.get_rollout_engines_and_lock(*args, **kwargs)
                    self._capture_sync_replicas(
                        token, {engine._actor_id.hex() for engine in result[0] if engine is not None}
                    )
                    return result

            return await _blocking(select_engines)
        result = await _blocking(getattr(self, method), *args, **kwargs)
        if method == "recover_rollout_engines":
            heads = {engine._actor_id.hex() for engine in result[0] if engine is not None}
            if heads <= self.synced_actor_ids:
                self.ledger.fences.discard("recovery")
        return result

    # Scale-out weight-sync tunables; see relax.utils.env.Envs for semantics/defaults.
    _WEIGHT_SYNC_PORT_BASE = Envs.RELAX_WEIGHT_SYNC_PORT_BASE
    _WEIGHT_SYNC_PORT_MAX = Envs.RELAX_WEIGHT_SYNC_PORT_MAX
    _SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE = Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE
    _SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX = Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX
    _SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS = Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS
    _WEIGHT_SYNC_MAX_INIT_ATTEMPTS = Envs.RELAX_WEIGHT_SYNC_MAX_INIT_ATTEMPTS

    def initialize_rollout_engines(self, args: Any, pg: Any, *, managed: bool) -> None:
        self._inference_only = managed
        self.recovering = False
        self._engine_shutdown_confirmed = False
        self._unconfirmed_rollback_placement_groups = []
        self._scale_placement_groups: set[Any] = set()
        self._unconfirmed_rollback_engines = []
        self.servers = {}
        self._health_monitors = []
        self._eviction_monitor_stop = threading.Event()
        self._eviction_monitor_thread = None
        self._recovery_router_processes: list[multiprocessing.Process] = []
        self._lora_runtime = None
        self._lora_configuring = False
        self._lora_training_config = None
        self._generation_started = False

        self.pg = pg
        self.args = args
        self._engine_actor_states = _get_engine_actor_states()
        if not self.args.debug_train_only:
            init_http_client(args)
            previous_routers = len(_get_launched_router_processes())
            if managed:
                start_rollout_servers(args, pg, servers=self.servers)
            else:
                self.servers = start_rollout_servers(args, pg)
            self._recovery_router_processes = _get_launched_router_processes()[previous_routers:]
        self.rollout_engine_lock = Lock.options(
            **with_control_plane_affinity(self.args, {"num_cpus": 1, "num_gpus": 0})
        ).remote()
        self.rollout_id = -1
        self._engine_lifecycle_lock = threading.RLock()
        existing_groups = [group for srv in self.servers.values() for group in srv.engine_groups]
        self._next_engine_rank = max(
            (group.rank_offset + len(group.all_engines) for group in existing_groups),
            default=0,
        )

        if (
            not self.args.debug_train_only
            and self.args.use_fault_tolerance
            and not getattr(self.args, "inference_recovery", False)
        ):
            for srv in self.servers.values():
                for group in srv.engine_groups:
                    monitor = RolloutHealthMonitor(group, args, require_confirmed_shutdown=managed)
                    monitor.start()
                    self._health_monitors.append(monitor)
            self._ci_fault_injection_pending = self.args.ci_test
        self.status = None
        # Elastic scale-out tracking
        self._scale_out_requests: dict[str, ScaleOutRequest] = {}
        self._port_cursors: dict[int, int] = {}

        # Elastic scale-in tracking
        self._scale_in_requests: dict[str, ScaleInRequest] = {}
        self._training_weight_updating: bool = False
        self._seed_is_current: Callable[[EngineGroup, list, str], bool] | None = None
        self._seed_sync_receipts: dict[str, tuple[tuple[str, ...], str]] = {}
        self._scale_out_weight_updating: bool = False
        # Distributed mutex shared with the Actor process to ensure DCS weight
        # sync (update_weights_fully_async) and sglang remote instance weight sync
        # (_sync_weights_from_seed_engine) never run concurrently.
        # Both paths use the seed engine's NCCL stack and cannot overlap.
        self._weight_sync_lock = Lock.options(
            **with_control_plane_affinity(self.args, {"num_cpus": 1, "num_gpus": 0})
        ).remote()

        # GC config: max terminal requests to keep per dict
        self._max_terminal_requests = 100

        # Eviction monitoring: periodically check if any engine received SIGTERM
        self._eviction_check_interval = getattr(args, "eviction_check_interval", 10.0)
        if not self.args.debug_train_only:
            self._start_eviction_monitor()

    def _reserve_engine_ranks(self, count: int, alignment: int = 1) -> int:
        """Allocate ranks monotonically so a removed elastic rank is not
        reused."""
        with self._engine_lifecycle_lock:
            rank_offset = ((self._next_engine_rank + alignment - 1) // alignment) * alignment
            self._next_engine_rank = rank_offset + count
            return rank_offset

    @property
    def training_weight_updating(self) -> bool:
        with self._engine_lifecycle_lock:
            return self._training_weight_updating

    @property
    def _is_weight_updating(self) -> bool:
        with self._engine_lifecycle_lock:
            return self._training_weight_updating or self._scale_out_weight_updating

    @ray.method(concurrency_group="lora_publication")
    def configure_lora_training(
        self,
        artifact_dir: str,
        base_fingerprint: str,
        probe_input_ids: list[int],
        max_versions: int = 2,
        reconcile_interval_s: float = 1.0,
    ) -> Any:
        """Prepare automatic publication before assigning this manager to
        trainers.

        The directory must be shared by the publisher and every engine and
        isolated to this training run. The fingerprint identifies the actual
        frozen base contents. Initial publication follows the first base sync.
        """
        from relax.engine.lora_versions.training import LoRATrainingConfig
        from relax.utils.megatron_peft_utils import is_lora_adapter_mode

        with self._engine_lifecycle_lock:
            engines = [engine for server in self.servers.values() for engine in server.engines]
            if not engines or any(engine is None for engine in engines):
                raise ValueError("training publication requires a complete engine pool")
            config = LoRATrainingConfig(
                artifact_dir,
                base_fingerprint,
                tuple(probe_input_ids),
                max_versions,
                reconcile_interval_s,
                tuple(engine._actor_id.hex() for engine in engines),
            )
            previous = getattr(self, "_lora_training_config", None)
            if previous is not None:
                if previous == config:
                    return previous
                raise RuntimeError("Cannot replace a training publication configuration")
            if (
                not self.args.fully_async
                or self.args.train_backend != "megatron"
                or self.args.hybrid
                or self.args.colocate
                or self.args.offload_rollout
                or not self.args.use_agentic_rollout
                or not is_lora_adapter_mode(self.args)
                or self.args.use_fault_tolerance
                or self.args.use_health_check
                or len(self.servers) != 1
            ):
                raise ValueError(
                    "automatic LoRA publication requires fully-async Megatron Agentic adapter mode, "
                    "a fixed single-model pool, and no rollout offload or automatic recovery"
                )
            if (
                self._lora_runtime is not None
                or self._lora_configuring
                or getattr(self, "_lora_configuration_failed", False)
                or self._generation_started
                or self._find_active_scale_request() is not None
            ):
                raise RuntimeError("training publication must be configured on a fresh, idle rollout pool")
            self._lora_training_config = config
        self._stop_eviction_monitor()
        return config

    def get_lora_training_config(self) -> Any:
        return self._lora_training_config

    @ray.method(concurrency_group="lora_publication")
    def publish_training_lora(self, artifact_path: str) -> dict[str, Any]:
        """Bootstrap after base sync, then publish without pausing Sessions."""
        # Blocking control-plane RPCs must not occupy generate's event loop.
        config = self._lora_training_config
        if config is None:
            return {"status": "failed", "error": "training publication is not configured"}
        if getattr(self, "_lora_configuration_failed", False):
            return {"status": "failed", "error": "initial LoRA configuration failed"}
        if self._lora_configuring:
            return {"status": "unconfirmed", "error": "initial LoRA configuration is still running"}
        if self._lora_runtime is None:
            try:
                self._configure_lora_version_runtime(
                    artifact_path, list(config.probe_input_ids), config.max_versions, config.reconcile_interval_s
                )
            except Exception as error:
                return {"status": "failed", "error": f"{type(error).__name__}: {error}"}
            return {"status": "published", "version_id": self._lora_initial_publication.identity.version_id}
        return ray.get(self._lora_runtime.publish_for_training.remote(artifact_path))

    @ray.method(concurrency_group="lora_publication")
    def configure_lora_versions(
        self,
        initial_artifact_path: str,
        probe_input_ids: list[int],
        max_versions: int = 2,
        reconcile_interval_s: float = 1.0,
    ) -> Any:
        """Opt into immutable versions before starting any resident groups.

        Requires a fixed single-model engine pool configured with managed LoRA
        capacity. The initial artifact is published before Session injection;
        subsequent artifacts can be published through the returned actor.
        """
        if getattr(self, "_lora_training_config", None) is not None:
            raise RuntimeError("automatic training publication owns the initial LoRA bootstrap")
        return self._configure_lora_version_runtime(
            initial_artifact_path, probe_input_ids, max_versions, reconcile_interval_s
        )

    def _configure_lora_version_runtime(
        self,
        initial_artifact_path: str,
        probe_input_ids: list[int],
        max_versions: int,
        reconcile_interval_s: float,
    ) -> Any:
        from relax.agentic.rollout import bind_agentic_lora_runtime
        from relax.engine.lora_versions.runtime import LoRAVersionRuntime

        with self._engine_lifecycle_lock:
            if (
                self._lora_runtime is not None
                or self._lora_configuring
                or getattr(self, "_lora_configuration_failed", False)
            ):
                raise RuntimeError("LoRA versions are already configured or being configured")
            if (
                not self.args.use_agentic_rollout
                or self.args.use_fault_tolerance
                or self.args.use_health_check
                or len(self.servers) != 1
            ):
                raise ValueError("managed LoRA requires Agentic rollout, one model, and disabled automatic recovery")
            if getattr(self, "_generation_started", False):
                raise RuntimeError("LoRA versions must be configured before generation starts")
            if self._find_active_scale_request() is not None:
                raise RuntimeError("cannot configure LoRA during an engine pool transition")
            self._lora_configuring = True
        try:
            # Stop automatic eviction before capturing the fixed engine pool.
            self._stop_eviction_monitor()
            host = LoRAVersionRuntime.options(
                **with_control_plane_affinity(self.args, {"num_cpus": 0, "num_gpus": 0})
            ).remote()
            self._lora_runtime = host
            engines = next(iter(self.servers.values())).engines
            if not engines or any(engine is None for engine in engines):
                raise ValueError("managed LoRA requires a complete ready engine pool")
            urls = ray.get([engine.get_url.remote() for engine in engines])
            if any(not url for url in urls) or len(set(urls)) != len(urls):
                raise ValueError("managed LoRA requires unique engine endpoints")
            ray.get(
                host.start.remote(
                    dict(zip(map(str, range(len(urls))), urls)), probe_input_ids, max_versions, reconcile_interval_s
                )
            )
            self._lora_initial_publication = ray.get(host.publish.remote(initial_artifact_path))
            bind_agentic_lora_runtime(host)
            return host
        except BaseException:
            # A partially published/configured pool must not resume unmanaged
            # operation. Retain its owner for reconciliation and disposal.
            self._lora_configuration_failed = True
            raise
        finally:
            self._lora_configuring = False

    def get_lora_version_runtime(self) -> Any:
        return self._lora_runtime

    def _require_unmanaged_engine_pool(self) -> None:
        if (
            getattr(self, "_lora_runtime", None) is not None
            or getattr(self, "_lora_configuring", False)
            or getattr(self, "_lora_configuration_failed", False)
            or getattr(self, "_lora_training_config", None) is not None
        ):
            raise RuntimeError("managed LoRA currently requires a fixed engine pool")

    def _begin_generation(self) -> None:
        with self._engine_lifecycle_lock:
            if getattr(self, "_lora_configuring", False) or getattr(self, "_lora_configuration_failed", False):
                raise RuntimeError("LoRA configuration is incomplete")
            if getattr(self, "_lora_training_config", None) is not None and self._lora_runtime is None:
                raise RuntimeError("initial training LoRA publication has not completed")
            self._generation_started = True

    def dispose_rollout_engines(self) -> None:
        try:
            # Signal every monitor before bounded joins so a stalled health
            # RPC cannot consume the driver's entire shutdown budget.
            self._stop_eviction_monitor(timeout=0.0)
            for monitor in self._health_monitors:
                monitor.stop(timeout=0.0)
            deadline = time.monotonic() + 5.0
            self._stop_eviction_monitor(timeout=max(0.0, deadline - time.monotonic()))
            for monitor in self._health_monitors:
                monitor.stop(timeout=max(0.0, deadline - time.monotonic()))
            host = getattr(self, "_lora_runtime", None)
            if host is not None:
                ray.get(host.close.remote())
                ray.kill(host)
                self._lora_runtime = None
            if self._inference_only and (
                self._eviction_monitor_thread is not None
                or any(monitor._thread is not None for monitor in self._health_monitors)
            ):
                raise RuntimeError("Engine topology monitors are still stopping")
            if not self._engine_shutdown_confirmed:
                self._shutdown_all_engines()
                self._engine_shutdown_confirmed = True
        finally:
            if self._inference_only and self._engine_shutdown_confirmed:
                stop_launched_routers()
        if self._inference_only and _LAUNCHED_ROUTER_PROCESSES:
            raise RuntimeError("Router process exit is unconfirmed")

    def get_recovery_children(self) -> list[Any]:
        """Return owned Ray children; Router subprocesses stay in this
        Manager."""
        engines = [
            engine
            for server in self.servers.values()
            for group in server.engine_groups
            for engine in group.all_engines
            if engine is not None
        ]
        return [*engines, self.rollout_engine_lock, self._weight_sync_lock]

    def _shutdown_all_engines(self, timeout: float = 15.0):
        """Shut down all SGLang engine actors and their child processes.

        This method is called during dispose() to ensure SGLang subprocesses
        (scheduler, detokenizer, etc.) are properly terminated when training
        completes, instead of being orphaned.
        """
        all_engines = []
        for srv in self.servers.values():
            for group in srv.engine_groups:
                for engine in group.all_engines:
                    if engine is not None:
                        all_engines.append(engine)

        all_engines.extend(self._unconfirmed_rollback_engines)

        logger.info(f"[Shutdown] Shutting down {len(all_engines)} SGLang engine(s)...")

        # Step 1: Call shutdown() on each engine to kill child processes
        # (sglang::scheduler, sglang::detokenizer, etc.)
        shutdown_refs = []
        failures = []
        for engine in all_engines:
            try:
                shutdown = engine.shutdown_for_recovery if self.recovering else engine.shutdown
                ref = shutdown.remote()
                shutdown_refs.append((engine, ref))
            except Exception as e:
                failures.append(e)

        # Bound the whole batch so router cleanup can finish before the driver's
        # signal-exit watchdog, even when every engine is unresponsive.
        deadline = time.monotonic() + timeout
        for engine, ref in shutdown_refs:
            try:
                ray.get(ref, timeout=max(0.0, deadline - time.monotonic()))
            except Exception as e:
                failures.append(e)
        if failures:
            raise RuntimeError(f"Engine resource release is unconfirmed: {failures}")

        self._unconfirmed_rollback_engines.clear()
        groups = self._unconfirmed_rollback_placement_groups
        while groups:
            self._remove_rollout_pg(groups[-1])
            groups.pop()
        for pg in list(self._scale_placement_groups):
            self._remove_rollout_pg(pg)
        logger.info(f"[Shutdown] All {len(all_engines)} SGLang engine(s) shut down.")

    @property
    def server(self) -> RolloutServer | None:
        """Default server (first model).

        For backward compatibility.
        """
        if not self.servers:
            return None
        return next(iter(self.servers.values()))

    def _get_server(self, model_name: str | None = None) -> RolloutServer | None:
        if model_name is None:
            return self.server
        return self.servers.get(model_name)

    @property
    def rollout_engines(self):
        """All node-0 engines across all servers / models."""
        return [e for srv in self.servers.values() for e in srv.engines]

    def get_rollout_engines_and_lock(self, model_name: str | None = None):
        srv = self._get_server(model_name)
        engines = srv.engines if srv else []
        gpu_counts = srv.engine_gpu_counts if srv else []
        gpu_offsets = srv.engine_gpu_offsets if srv else []
        num_new = srv.num_new_engines if srv else 0
        return engines, self.rollout_engine_lock, num_new, gpu_counts, gpu_offsets

    def get_weight_sync_lock(self):
        """Return the distributed Lock actor used to serialise DCS weight sync
        and remote instance weight sync.

        Called once by the Actor during initialisation so it can hold the same
        lock around update_weights_fully_async.
        """
        return self._weight_sync_lock

    def _offload_local(self):
        """Sync body of offload(); safe to call directly from code running
        inside this actor's process (e.g. custom_reward_post_process)."""
        if self.status == "offload":
            logger.info("Rollout already offloaded; skipping")
            return
        self.health_monitoring_pause()
        for srv in self.servers.values():
            srv.offload()
        self.status = "offload"

    def _onload_local(self, tags: list[str] | None = None):
        """Sync body of onload(); safe to call directly from code running
        inside this actor's process (e.g. custom_reward_post_process)."""
        for srv in self.servers.values():
            srv.onload(tags)
        # Full onload transitions status; per-tag calls leave status for the
        # dedicated wrappers below (onload_weights / onload_kv).
        if tags is None:
            self.status = "onload"

    async def onload_weights(self):
        self._onload_local(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    async def onload_kv(self):
        if getattr(self.args, "inference_recovery", False):
            from relax.distributed.settlement import wait_all

            handles = [
                handle
                for server in self.servers.values()
                for group in server.engine_groups
                for handle in group.onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])
            ]
            wait_all(handles, timeout=self.args.rollout_http_timeout)
            wait_all(
                [engine.continue_generation.remote() for engine in self.rollout_engines if engine is not None],
                timeout=self.args.rollout_http_timeout,
            )
        else:
            self._onload_local(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])
        self.status = "onload"

    def get_status(self):
        return self.status

    @ray.method(concurrency_group="recover_rollout_engines")
    def recover_rollout_engines(self, model_name: str | None = None):
        """Restart any dead rollout engines and update num_new_engines for
        update_weights detection."""
        self._require_unmanaged_engine_pool()
        if getattr(self.args, "inference_recovery", False):
            # The Controller owns whole-service rebuilding in this mode.
            return self.get_rollout_engines_and_lock(model_name)
        self.health_monitoring_pause()
        srv = self._get_server(model_name)
        if self.rollout_id == -1 or srv is None:
            engines = srv.engines if srv else []
            gpu_counts = srv.engine_gpu_counts if srv else []
            gpu_offsets = srv.engine_gpu_offsets if srv else []
            return engines, self.rollout_engine_lock, (srv.num_new_engines if srv else 0), gpu_counts, gpu_offsets

        srv.recover()
        return (
            srv.engines,
            self.rollout_engine_lock,
            srv.num_new_engines,
            srv.engine_gpu_counts,
            srv.engine_gpu_offsets,
        )

    @ray.method(concurrency_group="recover_rollout_engines")
    def register_recovered_engines(self, synced_actor_ids: list[str]) -> None:
        """Publish only current recovered generations that completed weight
        sync."""
        synced = set(synced_actor_ids)
        with self._engine_lifecycle_lock:
            if not self._training_weight_updating:
                return
            for srv in self.servers.values():
                for group in srv.engine_groups:
                    if (
                        not group.is_scaled_out
                        or group.pg is None
                        or group.lifecycle_status is not EngineGroupLifecycle.ACTIVE
                    ):
                        continue
                    for slot, engine in enumerate(group.all_engines):
                        record = group.engine_init_records.get(slot)
                        if (
                            engine is None
                            or engine._actor_id.hex() not in synced
                            or record is None
                            or not record.pending_router_registration
                        ):
                            continue
                        metadata, _, issue = _read_engine_metadata(
                            group, slot, engine, record, self._engine_actor_states
                        )
                        if issue is not None or metadata is None or metadata["url"] is None:
                            continue
                        try:
                            if ray.get(engine.is_evicted.remote(), timeout=5):
                                continue
                            if ray.get(engine.register_to_router.remote(), timeout=35) is not True:
                                raise RuntimeError("Router rejected recovered engine")
                        except Exception:
                            logger.warning(
                                "[Recovery] Router publication failed for actor=%s; retry after next weight sync",
                                engine._actor_id.hex(),
                                exc_info=True,
                            )
                            continue
                        record.pending_router_registration = False
                        logger.info(
                            "[Recovery] Registered weight-synced engine rank=%s actor=%s url=%s to Router",
                            group.rank_offset + slot,
                            engine._actor_id.hex(),
                            metadata["url"],
                        )

    def clear_num_new_engines(self, model_name: str | None = None):
        # when fault tolerance is not enabled, we need to manually clear num_new_engines after update_weights
        srv = self._get_server(model_name)
        if srv:
            srv.num_new_engines = 0

    @ray.method(concurrency_group="health_monitoring")
    def health_monitoring_pause(self) -> None:
        for monitor in self._health_monitors:
            monitor.pause()

    @ray.method(concurrency_group="health_monitoring")
    def health_monitoring_resume(self) -> None:
        for monitor in self._health_monitors:
            monitor.resume()

    async def check_weights(self, action: str):
        refs = [engine.check_weights.remote(action=action) for engine in self.rollout_engines]
        return await asyncio.gather(*refs)

    @ray.method(concurrency_group="health_monitoring")
    def set_force_unhealthy(self, engine_id: int) -> None:
        """Set ``_force_unhealthy`` on a specific rollout engine for debug.

        Args:
            engine_id: Index into ``self.rollout_engines`` (node-0 engines).
        """
        engines = self.rollout_engines
        if engine_id < 0 or engine_id >= len(engines):
            raise IndexError(f"engine_id {engine_id} out of range [0, {len(engines)})")
        engine = engines[engine_id]
        if engine is None:
            raise ValueError(f"Engine {engine_id} is already None (dead)")
        ray.get(engine.set_force_unhealthy.remote(True))
        logger.info(f"set_force_unhealthy: engine {engine_id} marked as unhealthy")

    def set_train_parallel_config(self, config: dict):
        self.train_parallel_config = config

    def _gc_terminal_requests(self) -> None:
        """Garbage-collect terminal scale-out/in requests to prevent unbounded
        memory growth.

        Keeps at most ``self._max_terminal_requests`` terminal entries in each
        dict, evicting the oldest (by ``updated_at``) first.
        """
        for store in (self._scale_out_requests, self._scale_in_requests):
            terminal = [r for r in store.values() if r.is_terminal()]
            if len(terminal) > self._max_terminal_requests:
                # Sort by updated_at ascending (oldest first) and remove excess
                terminal.sort(key=lambda r: r.updated_at)
                to_remove = terminal[: len(terminal) - self._max_terminal_requests]
                for r in to_remove:
                    del store[r.request_id]
                logger.debug(f"[GC] Evicted {len(to_remove)} terminal requests")

    @staticmethod
    def _normalize_engine_addr(addr: str) -> str:
        """Strip ``http://`` or ``https://`` scheme prefix from an engine
        address.

        Engine URLs stored internally are bare ``host:port`` strings (e.g.
        ``10.0.0.1:30000``), but callers of the scale-out / scale-in APIs may
        pass fully-qualified URLs like ``http://10.0.0.1:30000``.  This helper
        ensures consistent comparison by removing the scheme if present.

        Note: ``get_url()`` on ``SGLangEngine`` returns ``http://host:port``,
        so we also strip that when collecting existing engine addresses.
        """
        for prefix in ("http://", "https://"):
            if addr.startswith(prefix):
                return addr[len(prefix) :]
        return addr

    @staticmethod
    def _parse_host_port(addr: str) -> tuple[str, int]:
        """Parse a host:port string, supporting IPv6 bracket notation.

        Automatically strips ``http://`` / ``https://`` scheme prefixes
        before parsing.

        Args:
            addr: Address string like "host:port", "[::1]:port",
                  or "http://host:port"

        Returns:
            Tuple of (host, port)

        Raises:
            ValueError: If the address format is invalid
        """
        # Strip scheme prefix so callers can pass full URLs
        addr = RolloutEnginePool._normalize_engine_addr(addr)
        if addr.startswith("["):
            # IPv6 bracket notation: [::1]:8000
            bracket_end = addr.find("]")
            if bracket_end == -1 or bracket_end + 1 >= len(addr) or addr[bracket_end + 1] != ":":
                raise ValueError(f"Invalid IPv6 address format: '{addr}', expected '[host]:port'")
            host = addr[1:bracket_end]
            port_str = addr[bracket_end + 2 :]
        elif addr.count(":") == 1:
            host, port_str = addr.split(":")
        else:
            raise ValueError(f"Invalid address format: '{addr}', expected 'host:port' or '[ipv6]:port'")
        try:
            port = int(port_str)
        except ValueError:
            raise ValueError(f"Invalid port in address '{addr}': '{port_str}' is not a valid integer")
        return host, port

    def _collect_existing_engine_addrs(self, srv: "RolloutServer") -> set[str]:
        """Collect normalized addresses of all live engines in the given
        server.

        Iterates over every ``EngineGroup`` and calls ``engine.get_url.remote()``
        on each non-None engine reference.  Returns the set of *normalized*
        address strings (scheme stripped) so that the caller can check whether
        a candidate external address is already active in the system.

        Only physically live engines (non-None entries in ``EngineGroup.all_engines``)
        are considered.  URLs from ACTIVE ``ScaleOutRequest`` records are intentionally
        **not** included because those records are never updated when engines are
        evicted or removed.  Including them would prevent re-adding an engine URL
        after eviction (the request stays ACTIVE but the engine is gone).

        This is a *synchronous* helper (uses ``ray.get`` with a short timeout)
        and is expected to be called from the ``scale_out`` concurrency group
        where blocking is acceptable.
        """
        addrs: set[str] = set()
        for group in srv.engine_groups:
            for engine in group.all_engines:
                if engine is not None:
                    try:
                        url = ray.get(engine.get_url.remote(), timeout=5)
                        if url:
                            addrs.add(self._normalize_engine_addr(url))
                    except Exception:
                        pass

        return addrs

    def _collect_in_flight_engine_addrs(self, model_name: str) -> set[str]:
        """Collect normalized engine addresses from non-terminal in-flight
        scale-out requests.

        Scans ``self._scale_out_requests`` for external-mode requests
        (engine_urls provided) targeting *model_name* that have not yet reached
        a terminal state (FAILED, ACTIVE, CANCELLED).  Returns the union of
        their normalized ``engine_urls`` so that the caller can avoid issuing
        duplicate scale-out work.
        """
        addrs: set[str] = set()
        for r in self._scale_out_requests.values():
            if r.model_name == model_name and r.engine_urls and not r.is_terminal():
                addrs.update(self._normalize_engine_addr(u) for u in r.engine_urls)
        return addrs

    def _find_active_scale_request(self) -> Optional[dict]:
        """Return info about any active (non-terminal) scale-out or scale-in
        request or claimed graceful eviction.

        Returns None if no active request exists, otherwise a dict with
        ``type``, ``request_id``, and ``status`` of the blocking request.
        """
        with self._engine_lifecycle_lock:
            # Explicit requests take precedence because an active scale-in may
            # itself have already moved a group into DRAINING.
            for r in self._scale_out_requests.values():
                if not r.is_terminal():
                    return {"type": "scale_out", "request_id": r.request_id, "status": r.status.value}
            for r in self._scale_in_requests.values():
                if not r.is_terminal():
                    return {"type": "scale_in", "request_id": r.request_id, "status": r.status.value}
            for model_name, srv in self.servers.items():
                for group in srv.engine_groups:
                    if (
                        group.is_scaled_out
                        and group.eviction_requested
                        and group.lifecycle_status is EngineGroupLifecycle.DRAINING
                    ):
                        return {
                            "type": "graceful_eviction",
                            "request_id": f"{model_name}:{group.rank_offset}",
                            "status": group.lifecycle_status.value,
                        }
        return None

    @ray.method(concurrency_group="scale_coordination")
    def create_scale_out_request(
        self,
        model_name: str = "default",
        num_replicas: int = 0,
        engine_urls: Optional[list[str]] = None,
        timeout_secs: Optional[float] = None,
    ) -> dict:
        """Create and validate a scale-out request with idempotency guarantees.

        Idempotency semantics:
        - **ray_native** (num_replicas > 0): ``num_replicas`` is the target *absolute* total engine count.
          If the current engine count (including in-flight requests) already meets or
          exceeds the target, a NOOP response is returned immediately (no request is
          created).  Otherwise, only the *delta* engines are requested.
        - **external** (engine_urls provided): ``engine_urls`` are filtered against engines already
          active in the system (by URL) and URLs present in non-terminal in-flight
          scale-out requests.  Only genuinely new URLs proceed.  If all URLs
          are already covered, a NOOP response is returned.
        - ``num_gpus_per_engine`` is always taken from ``self.args.rollout_num_gpus_per_engine``.

        Args:
            model_name: Target model name (default: "default")
            num_replicas: Target absolute total engine count (ray_native mode, num_replicas > 0)
            engine_urls: External engine URLs to add (external mode, when num_replicas == 0)
            timeout_secs: Total timeout for the operation

        Returns:
            Dict with request_id and initial status (or NOOP if idempotent no-op)
        """
        self._require_unmanaged_engine_pool()
        # Auto-detect mode: if num_replicas > 0, use ray_native; otherwise use external
        if num_replicas > 0:
            scale_mode = ScaleOutMode.RAY_NATIVE
        elif engine_urls:
            scale_mode = ScaleOutMode.EXTERNAL
        else:
            raise ValueError("Either num_replicas > 0 or engine_urls must be provided")

        if getattr(self.args, "inference_recovery", False):
            return {
                "request_id": str(uuid.uuid4()),
                "status": "CONFLICT",
                "message": "Component recovery uses the engine pool allocated at startup; scale-out is unavailable.",
            }

        # Mutual exclusion: reject if any scale operation is in progress
        active = self._find_active_scale_request()
        if active is not None:
            return {
                "request_id": str(uuid.uuid4()),
                "status": "CONFLICT",
                "message": (
                    f"Another {active['type']} request is in progress: "
                    f"request_id={active['request_id']}, status={active['status']}"
                ),
            }

        srv = self._get_server(model_name)
        if srv is None:
            raise ValueError(f"Model '{model_name}' not found")

        if scale_mode == ScaleOutMode.RAY_NATIVE:
            if num_replicas <= 0:
                raise ValueError("num_replicas must be > 0 for ray_native mode")

            # Idempotency: num_replicas is the absolute target total engine count.
            # Count logical engines the same way _fetch_engines and scale-in do
            # (node-0 engines, excluding dead ``None`` slots) so multi-node groups
            # and post-scale-in empty slots don't over-count into a false NOOP.
            target_total = num_replicas
            current_total = sum(1 for g in srv.engine_groups for e in g.engines if e is not None)

            # Also count engines in non-terminal in-flight requests for this model
            in_flight_engines = sum(
                r.num_replicas
                for r in self._scale_out_requests.values()
                if r.model_name == model_name and r.num_replicas > 0 and not r.is_terminal()
            )
            effective_current = current_total + in_flight_engines

            if effective_current >= target_total:
                logger.info(
                    f"[ScaleOut] Idempotent no-op for ray_native: target_total={target_total}, "
                    f"effective_current={effective_current} (active={current_total} + in_flight={in_flight_engines})"
                )
                return {
                    "request_id": str(uuid.uuid4()),
                    "status": "NOOP",
                    "message": (
                        f"Already at or above target: effective_current={effective_current} >= "
                        f"target_total={target_total}"
                    ),
                }

            effective_delta = target_total - effective_current
            logger.info(
                f"[ScaleOut] ray_native idempotency: target_total={target_total}, "
                f"effective_current={effective_current}, effective_delta={effective_delta}"
            )

            request = ScaleOutRequest(
                request_id=str(uuid.uuid4()),
                status=ScaleOutStatus.PENDING,
                model_name=model_name,
                num_replicas=effective_delta,
                timeout_secs=timeout_secs or self.args.scale_out_timeout,
            )

        else:  # external mode
            if not engine_urls:
                raise ValueError("engine_urls is required for external mode")

            # Normalize input URLs once so that "http://host:port" and "host:port"
            # are treated identically when compared against existing/in-flight addrs.
            normalized_input = [self._normalize_engine_addr(u) for u in engine_urls]

            # Idempotency: filter out URLs already in the system or in-flight
            # (_collect_existing/in_flight already return normalized addrs)
            existing_urls = self._collect_existing_engine_addrs(srv)
            in_flight_urls = self._collect_in_flight_engine_addrs(model_name)
            already_known = existing_urls | in_flight_urls

            new_urls = [url for url in normalized_input if url not in already_known]
            if not new_urls:
                logger.info(
                    f"[ScaleOut] Idempotent no-op for external: all {len(engine_urls)} URLs "
                    f"are already active or in-flight (existing={len(existing_urls)}, "
                    f"in_flight={len(in_flight_urls)})"
                )
                return {
                    "request_id": str(uuid.uuid4()),
                    "status": "NOOP",
                    "message": (f"All {len(engine_urls)} URLs are already active or in-flight; no new engines to add"),
                }

            if len(new_urls) < len(normalized_input):
                filtered = set(normalized_input) - set(new_urls)
                logger.info(f"[ScaleOut] Idempotency filtered {len(filtered)} URLs already known: {filtered}")

            request = ScaleOutRequest(
                request_id=str(uuid.uuid4()),
                status=ScaleOutStatus.PENDING,
                model_name=model_name,
                engine_urls=new_urls,
                timeout_secs=timeout_secs or self.args.scale_out_timeout,
            )

        # Recheck and insert under the same lifecycle lock used by graceful
        # eviction claims.  Validation above may be slow enough for eviction
        # to win after the initial fast-path check.
        with self._engine_lifecycle_lock:
            self._require_unmanaged_engine_pool()
            active = self._find_active_scale_request()
            if active is not None:
                return {
                    "request_id": str(uuid.uuid4()),
                    "status": "CONFLICT",
                    "message": (
                        f"Another {active['type']} request is in progress: "
                        f"request_id={active['request_id']}, status={active['status']}"
                    ),
                }
            self._scale_out_requests[request.request_id] = request
            self._gc_terminal_requests()
        return request.to_dict()

    @ray.method(concurrency_group="scale_out")
    async def execute_scale_out(self, request_id: str) -> None:
        """Execute a previously created scale-out request. Meant to be called
        via .remote() (fire-and-forget).

        Runs in the ``scale_out`` concurrency group so that long-running
        scale-out operations (which involve waiting for Ray placement groups,
        engine init, health checks, and weight sync) do not block the default
        concurrency group where ``generate``, ``eval``, and status-query
        methods run.

        Args:
            request_id: The request ID returned by create_scale_out_request
        """
        request = self._scale_out_requests.get(request_id)
        if request is None:
            logger.error(f"Scale-out request {request_id} not found")
            return
        if request.status != ScaleOutStatus.PENDING:
            logger.warning(f"Scale-out request {request_id} is not in PENDING state: {request.status}")
            return

        # Auto-detect mode: if num_replicas > 0, it's ray_native; if engine_urls is provided, it's external
        if request.num_replicas > 0:
            await self._scale_out_ray_native(request)
        elif request.engine_urls:
            await self._scale_out_external(request)
        else:
            request.update_status(
                ScaleOutStatus.FAILED, "Invalid request: neither num_replicas nor engine_urls provided"
            )
            logger.error(
                f"[ScaleOut] Invalid request {request.request_id}: neither num_replicas nor engine_urls provided"
            )

    async def _scale_out_ray_native(self, request: ScaleOutRequest) -> None:
        """Execute scale-out in ray_native mode with incremental resource
        acquisition.

        Creates **one independent Placement Group per replica** and processes
        them incrementally.  Replicas whose PG becomes ready within the timeout
        are fully brought up (engine start → health check → weight sync →
        register).  If the timeout expires before all PGs are ready, the
        already-successful replicas are kept (not rolled back) and the request
        finishes with PARTIAL status.

        This design ensures that:
        - Available resources are consumed immediately instead of blocking on
          the slowest replica.
        - Partial success is preserved: if the user requests 3 replicas but
          only 1 can be scheduled, that 1 replica becomes active while the
          remaining 2 are reported as failed.
        - Ray's auto-scaler still gets the PG requests and can provision new
          nodes for the remaining replicas.

        Flow (per replica):
        1. Create a per-replica Placement Group
        2. Wait for PG to be ready (incremental, with global timeout)
        3. Probe GPU topology inside the PG
        4. Create EngineGroup
        5. Start engines (skip router registration during init)
        6. Health check
        7. Weight sync
        8. Register to router (AFTER weight sync to ensure correct weights from first request)
        9. Register to server and health monitor
        """
        logger.info(
            f"[ScaleOut] Starting ray_native scale-out: request_id={request.request_id}, "
            f"model_name={request.model_name}, num_replicas={request.num_replicas}, "
            f"num_gpus_per_engine={self.args.rollout_num_gpus_per_engine}, timeout={request.timeout_secs}s"
        )

        srv = self._get_server(request.model_name)
        if srv is None:
            request.update_status(ScaleOutStatus.FAILED, f"Model '{request.model_name}' not found")
            logger.error(f"[ScaleOut] Model '{request.model_name}' not found")
            return

        try:
            # Step 1: Update status
            request.update_status(ScaleOutStatus.CREATING)
            logger.info(
                f"[ScaleOut] Status: PENDING → CREATING for request {request.request_id}, "
                f"target: {request.num_replicas} replicas ({self.args.rollout_num_gpus_per_engine} GPUs each)"
            )

            if not srv.engine_groups:
                request.update_status(ScaleOutStatus.FAILED, "No existing engine groups to use as template")
                logger.error(f"[ScaleOut] No existing engine groups for model '{request.model_name}'")
                return

            gpus_per_engine = self.args.rollout_num_gpus_per_engine
            actors_per_replica = max(1, gpus_per_engine // self.args.num_gpus_per_node)

            # Step 2: Create one PG per replica so that replicas with available
            # resources can proceed immediately without waiting for the others.
            bundle = {device_utils.get_ray_accelerator_name(): 1, "CPU": 1}
            if node_group := get_scale_out_node_group(self.args):
                # The group can scale from zero, so keep the marker in the pending demand.
                bundle[f"{node_group}_gpu"] = 1
            per_replica_pgs = []
            for _ in range(request.num_replicas):
                bundles = [dict(bundle) for _ in range(gpus_per_engine)]
                pg = ray.util.placement_group(bundles, strategy="PACK")
                per_replica_pgs.append(pg)

            logger.info(
                f"[ScaleOut] Created {len(per_replica_pgs)} per-replica placement groups "
                f"({gpus_per_engine} GPUs each, bundle={bundle}). "
                f"Waiting for resources (timeout={request.timeout_secs}s)..."
            )

            # Step 3: Incrementally wait for PGs to become ready.
            # We poll all pending PGs and process each one as soon as it is ready.
            # This ensures that if only some resources are available, we scale
            # those replicas without blocking on the rest.
            from relax.distributed.ray.placement_group import InfoActor, sort_key

            start_time = time.time()
            poll_interval = 5.0
            # Track which replicas are still pending PG readiness
            pending_indices = set(range(request.num_replicas))
            succeeded_engine_ids: list[str] = []
            failed_replica_ids: list[str] = []
            # Aggregated per-replica root-cause reasons for failed replicas so the
            # final error_message can surface the real cause (provision timeout /
            # NCCL transport mismatch / weight sync / health) instead of a
            # generic "All N replicas failed".
            failure_reasons: list[ScaleOutFailure] = []

            logger.info(f"[ScaleOut] Next monotonic engine rank: {self._next_engine_rank}")

            # Phase A: Wait for PGs to become ready, with incremental processing
            while pending_indices:
                elapsed = time.time() - start_time
                remaining = request.timeout_secs - elapsed

                if remaining <= 0:
                    break

                # Check for cancellation
                if request.status == ScaleOutStatus.CANCELLED:
                    logger.info(f"[ScaleOut] Request {request.request_id} cancelled during PG wait")
                    for idx in pending_indices:
                        try:
                            self._remove_rollout_pg(per_replica_pgs[idx])
                        except Exception:
                            pass
                    # Keep already-succeeded replicas (don't roll back)
                    break

                # Check readiness of all pending PGs concurrently
                newly_ready = []
                check_futures = {}
                for idx in list(pending_indices):
                    fut = asyncio.ensure_future(per_replica_pgs[idx].ready())
                    check_futures[idx] = fut

                done_set, _ = await asyncio.wait(
                    check_futures.values(),
                    timeout=min(poll_interval, remaining),
                )

                for idx, fut in check_futures.items():
                    if fut in done_set and not fut.cancelled():
                        try:
                            fut.result()  # Raise if PG creation itself failed
                            newly_ready.append(idx)
                        except Exception as e:
                            logger.warning(f"[ScaleOut] PG for replica {idx} failed: {e}")
                            pending_indices.discard(idx)
                            failed_replica_ids.append(f"replica_{idx}")
                            failure_reasons.append(ScaleOutFailure(ScaleOutFailureCategory.PROVISION_FAILED))
                            try:
                                self._remove_rollout_pg(per_replica_pgs[idx])
                            except Exception:
                                pass

                if newly_ready:
                    logger.info(f"[ScaleOut] {len(newly_ready)} PGs became ready: indices={newly_ready}")

                # Process all newly-ready replicas concurrently through the full pipeline.
                # Pre-allocate engine offsets so each coroutine gets a unique rank_offset
                # without racing on srv.engine_groups mutations.
                if newly_ready:
                    replica_offsets = {
                        idx: self._reserve_engine_ranks(
                            actors_per_replica,
                            alignment=actors_per_replica,
                        )
                        for idx in newly_ready
                    }

                    async def _bring_up_one(idx: int) -> tuple[int, bool, "ScaleOutFailure | None", int]:
                        r = await self._bring_up_single_replica(
                            request=request,
                            srv=srv,
                            pg=per_replica_pgs[idx],
                            replica_idx=idx,
                            num_gpus=gpus_per_engine,
                            gpus_per_engine=gpus_per_engine,
                            engine_offset=replica_offsets[idx],
                            sort_key=sort_key,
                            InfoActor=InfoActor,
                        )
                        return (idx, r.success, r.reason, replica_offsets[idx])

                    results = await asyncio.gather(
                        *[_bring_up_one(idx) for idx in newly_ready],
                        return_exceptions=True,
                    )

                    for i, result in enumerate(results):
                        replica_idx_for_result = newly_ready[i]
                        pending_indices.discard(replica_idx_for_result)
                        if isinstance(result, BaseException):
                            # Should not normally happen since _bring_up_single_replica
                            # catches exceptions internally, but handle defensively.
                            logger.exception(f"[ScaleOut] Unexpected exception during parallel bring-up: {result}")
                            failed_replica_ids.append(f"replica_{replica_idx_for_result}")
                            failure_reasons.append(ScaleOutFailure(ScaleOutFailureCategory.ENGINE_INIT_FAILED))
                            # Cleanup may itself have failed. Keep the PG reserved
                            # until the retained actors confirm process exit.
                            self._unconfirmed_rollback_placement_groups.append(per_replica_pgs[replica_idx_for_result])
                            continue
                        idx, success, reason, engine_offset = result
                        if success:
                            engine_id = f"engine_{engine_offset}"
                            succeeded_engine_ids.append(engine_id)
                            logger.info(f"[ScaleOut] ✅ Replica {idx} successfully brought up as {engine_id}")
                        else:
                            failed_replica_ids.append(f"replica_{idx}")
                            if reason:
                                failure_reasons.append(reason)
                            logger.warning(f"[ScaleOut] ❌ Replica {idx} failed during bring-up: {reason}")
                            try:
                                self._remove_rollout_pg(per_replica_pgs[idx])
                            except Exception:
                                pass

                if not newly_ready and pending_indices:
                    elapsed_now = time.time() - start_time
                    remaining_now = request.timeout_secs - elapsed_now
                    if remaining_now > 0:
                        logger.info(
                            f"[ScaleOut] Waiting for {len(pending_indices)} PGs "
                            f"(elapsed={elapsed_now:.0f}s, remaining={remaining_now:.0f}s)"
                        )

            # Phase B: Handle remaining pending PGs (timed out)
            for idx in list(pending_indices):
                logger.warning(f"[ScaleOut] Replica {idx} timed out waiting for resources")
                failed_replica_ids.append(f"replica_{idx}")
                failure_reasons.append(ScaleOutFailure(ScaleOutFailureCategory.PROVISION_TIMEOUT))
                try:
                    self._remove_rollout_pg(per_replica_pgs[idx])
                except Exception:
                    pass

            # Phase C: Determine final status
            self._update_scale_out_final_status(
                request, srv, succeeded_engine_ids, failed_replica_ids, failure_reasons
            )

        except Exception as e:
            # Surface only the exception type, never its args (may leak); full exc logged below.
            failure = ScaleOutFailure(ScaleOutFailureCategory.UNKNOWN, type(e).__name__)
            request.failure_categories = scale_utils._scale_out_failure_categories([failure])
            request.update_status(ScaleOutStatus.FAILED, f"Scale-out failed: {failure.message()}")
            logger.exception(f"Scale-out failed for request {request.request_id}")

    def _remove_rollout_pg(self, pg: Any) -> None:
        ray.util.remove_placement_group(pg)
        if pg in self._scale_placement_groups:
            self.release_scale_placement(pg)
            self._scale_placement_groups.remove(pg)

    async def _bring_up_single_replica(
        self,
        request: ScaleOutRequest,
        srv: RolloutServer,
        pg: Any,
        replica_idx: int,
        num_gpus: int,
        gpus_per_engine: int,
        engine_offset: int,
        sort_key: Any,
        InfoActor: Any,
    ) -> ScaleResult:
        """Bring up a single replica: probe topology, create engine, then
        finalize registration.

        Returns ``ScaleResult(True)`` on success, or ``ScaleResult(False, reason)``
        on failure where ``reason`` describes the specific failure (engine init /
        provision timeout / finalize root cause). On failure, engines are rolled back
        but the placement group is NOT removed (caller is responsible for PG cleanup).

        Args:
            request: The parent scale-out request.
            srv: The target RolloutServer.
            pg: The Ray placement group for this replica.
            replica_idx: Index of this replica within the scale-out request (for logging).
            num_gpus: Total GPUs in the PG.
            gpus_per_engine: GPUs per engine.
            engine_offset: Rank offset for the new engine.
            sort_key: Sort key function for GPU topology reordering.
            InfoActor: Ray actor class for GPU topology probing.

        Returns:
            ``ScaleResult(True)`` if the replica was successfully brought up and
            registered, otherwise ``ScaleResult(False, reason)``.
        """
        info_actors = []
        new_group = None
        try:
            # Step 1: Probe GPU topology
            logger.info(f"[ScaleOut] Replica {replica_idx}: probing GPU topology for {num_gpus} GPUs...")
            accelerator_kwargs = get_ray_accelerator_kwargs(1)
            for i in range(num_gpus):
                info_actors.append(
                    InfoActor.options(
                        scheduling_strategy=PlacementGroupSchedulingStrategy(
                            placement_group=pg,
                            placement_group_bundle_index=i,
                        ),
                        **accelerator_kwargs,
                    ).remote()
                )
            bindings = await asyncio.gather(*[actor.get_binding.remote() for actor in info_actors])
            for actor in info_actors:
                ray.kill(actor)
            info_actors = []

            bundle_infos = [(i, ip, gpu_id) for i, (ip, gpu_id, _, _) in enumerate(bindings)]
            sorted_bundle_infos = sorted(bundle_infos, key=sort_key)
            pg_reordered_bundle_indices = [info[0] for info in sorted_bundle_infos]
            pg_reordered_gpu_ids = [info[2] for info in sorted_bundle_infos]
            from relax.engine.inference.placement import ProbedPlacementGroup

            pg_tuple = ProbedPlacementGroup(
                pg,
                pg_reordered_bundle_indices,
                pg_reordered_gpu_ids,
                tuple(bindings[i][2] for i in pg_reordered_bundle_indices),
                tuple(bindings[i][3] for i in pg_reordered_bundle_indices),
            )
            if self._inference_only:
                self.reserve_scale_placement(srv.model_name, pg_tuple, num_gpus, gpus_per_engine)
                self._scale_placement_groups.add(pg)

            logger.info(
                f"[ScaleOut] Replica {replica_idx}: GPU topology probed, "
                f"bundle_indices={pg_reordered_bundle_indices}, gpu_ids={pg_reordered_gpu_ids}"
            )

            # Step 2: Create EngineGroup (skip router registration during init).
            # Inherit model/config overrides from the original regular group. Runtime may have
            # remapped ``args.hf_checkpoint`` to a node-local SHM path; reusing it on a fresh elastic
            # node makes SGLang treat the missing dir as a HF repo ID. Prefer a non-scaled baseline
            # group so retries don't copy state from a partially initialized dynamic group.
            template_group = next(
                (
                    group
                    for group in srv.engine_groups
                    if group.worker_type == "regular"
                    and not group.is_scaled_out
                    and group.lifecycle_status is EngineGroupLifecycle.ACTIVE
                ),
                next(
                    (
                        group
                        for group in srv.engine_groups
                        if group.worker_type == "regular" and group.lifecycle_status is EngineGroupLifecycle.ACTIVE
                    ),
                    srv.engine_groups[0],
                ),
            )
            actors_per_replica = max(1, gpus_per_engine // self.args.num_gpus_per_node)
            new_group = EngineGroup(
                args=self.args,
                pg=pg_tuple,
                all_engines=[None] * actors_per_replica,
                num_gpus_per_engine=gpus_per_engine,
                num_new_engines=0,
                worker_type="regular",
                rank_offset=engine_offset,
                gpu_offset=0,
                sglang_overrides=dict(template_group.sglang_overrides),
                is_policy_engine=template_group.is_policy_engine,
                router_ip=srv.router_ip,
                router_port=srv.router_port,
                is_scaled_out=True,
                skip_dcs_registration=True,  # Will be done in _finalize_engine_group_registration
                skip_router_registration=True,  # Will be done in _finalize_engine_group_registration
            )

            # Step 3: Start engines
            init_handles, self._port_cursors = new_group.start_engines(self._port_cursors)
            if not init_handles:
                logger.error(f"[ScaleOut] Replica {replica_idx}: no init handles returned")
                return ScaleResult(False, ScaleOutFailure(ScaleOutFailureCategory.ENGINE_INIT_NO_HANDLES))

            # Step 4: Wait for engine init
            remaining_timeout = max(10.0, request.timeout_secs - (time.time() - request.created_at))
            try:
                await asyncio.wait_for(asyncio.gather(*init_handles), timeout=remaining_timeout)
            except asyncio.TimeoutError:
                # Elastic node couldn't bring the engine up in time → provision timeout.
                logger.error(f"[ScaleOut] Replica {replica_idx}: engine init timed out after {remaining_timeout:.0f}s")
                await self._rollback_engines(new_group)
                return ScaleResult(False, ScaleOutFailure(ScaleOutFailureCategory.PROVISION_TIMEOUT))
            except Exception as e:
                logger.error(f"[ScaleOut] Replica {replica_idx}: engine init failed: {e}")
                await self._rollback_engines(new_group)
                return ScaleResult(False, ScaleOutFailure(ScaleOutFailureCategory.ENGINE_INIT_FAILED, str(e)))

            # Step 5: Finalize registration (health check → weight sync → DCS → router → server)
            result = await self._finalize_engine_group_registration(
                request=request,
                srv=srv,
                engines=new_group.engines,
                engine_group=new_group,
                replica_idx=replica_idx,
                log_prefix="[ScaleOut]",
            )
            if not result.success:
                # Keep the pre-created group: the finalizer returns None on
                # failure, but these engine actors still require rollback.
                await self._rollback_engines(new_group)
                return ScaleResult(
                    False, result.reason or ScaleOutFailure(ScaleOutFailureCategory.UNKNOWN, "finalize failed")
                )
            new_group = result.group

            return ScaleResult(True)

        except Exception as e:
            logger.exception(f"[ScaleOut] Replica {replica_idx}: unexpected error: {e}")
            if new_group is not None:
                if new_group in srv.engine_groups:
                    srv.engine_groups.remove(new_group)
                await self._rollback_engines(new_group)
            for actor in info_actors:
                try:
                    ray.kill(actor)
                except Exception:
                    pass
            return ScaleResult(
                False, ScaleOutFailure(ScaleOutFailureCategory.ENGINE_INIT_FAILED, f"{type(e).__name__}: {e}")
            )

    async def _scale_out_external(self, request: ScaleOutRequest) -> None:
        """Execute scale-out in external mode.

        Flow:
        1. Parse and validate engine URLs
        2. Connect to external engines (skip router registration)
        3. Apply partial success policy
        4. Finalize registration: health check → DCS → weight sync → router → server
        """
        srv = self._get_server(request.model_name)
        if srv is None:
            request.update_status(ScaleOutStatus.FAILED, f"Model '{request.model_name}' not found")
            return

        new_pairs: list[tuple[Any, ray.ObjectRef]] = []
        failed_engine_actors = []
        failure_reasons: list[ScaleOutFailure] = []
        try:
            request.update_status(ScaleOutStatus.CONNECTING)

            router_ip = srv.router_ip
            router_port = srv.router_port
            total_engines = sum(len(g.all_engines) for g in srv.engine_groups)

            # Step 1: Connect to external engines
            for i, addr in enumerate(request.engine_urls):
                try:
                    host, port = self._parse_host_port(addr)
                except ValueError as e:
                    request.failed_engines.append(f"engine_{i}")
                    failure_reasons.append(ScaleOutFailure(ScaleOutFailureCategory.INVALID_ENGINE_ADDRESS, str(e)))
                    logger.warning(f"Invalid address for external engine {addr}: {e}")
                    continue

                # Create SGLangEngine actor (connecting mode).
                # No GPU needed: this actor is an RPC proxy to the external engine;
                # NCCL weight sync is orchestrated via HTTP to the remote SGLang process.
                RolloutRayActor = ray.remote(_resolve_rollout_engine_class(self.args))
                accelerator_kwargs = get_ray_accelerator_kwargs(0.2)
                engine_args = copy.copy(self.args)
                engine_args._fsdp_turbo_policy_engine = srv is self.server
                engine = RolloutRayActor.options(num_cpus=0.2, **accelerator_kwargs).remote(
                    engine_args,
                    rank=total_engines + i,
                    worker_type="regular",
                    base_gpu_id=0,
                    num_gpus_per_engine=self.args.rollout_num_gpus_per_engine,
                )

                # Initialize connection (skip router registration until weight sync)
                per_engine_timeout = min(request.timeout_secs, 300)
                try:
                    init_handle = engine.init.remote(
                        dist_init_addr=addr,
                        port=port,
                        nccl_port=None,
                        host=host,
                        router_ip=router_ip,
                        router_port=router_port,
                        init_external_kwargs={
                            "external_engine_need_check_fields": ["tp_size", "dp_size", "pp_size", "ep_size", "dtype"],
                            "timeout": 10,
                        },
                        skip_dcs_registration=True,
                        skip_router_registration=True,
                    )
                    await asyncio.wait_for(init_handle, timeout=per_engine_timeout)
                    new_pairs.append((engine, init_handle))
                except Exception as e:
                    request.failed_engines.append(f"engine_{i}")
                    failed_engine_actors.append(engine)
                    failure_reasons.append(
                        ScaleOutFailure(ScaleOutFailureCategory.EXTERNAL_ENGINE_CONNECT_FAILED, str(e))
                    )
                    logger.warning(f"Failed to connect to external engine {addr}: {e}")

            # Step 2: Apply partial success policy
            if request.failed_engines and new_pairs:
                policy = self.args.scale_out_partial_success_policy
                if policy == "rollback_all":
                    logger.warning(
                        f"Partial failure ({len(request.failed_engines)} failed), "
                        f"rolling back all per policy '{policy}'"
                    )
                    await self._rollback_engines([engine for engine, _ in new_pairs] + failed_engine_actors)
                    # rollback_all commits 0 engines, so treat it like a full
                    # failure: surface the aggregated root cause, not just the policy.
                    reason_str = scale_utils._aggregate_scale_out_reasons(failure_reasons)
                    request.failure_categories = scale_utils._scale_out_failure_categories(failure_reasons)
                    message = (
                        f"Partial failure rolled back: {len(request.failed_engines)}/{len(request.engine_urls)} "
                        f"engines failed (policy: {policy})"
                    )
                    if reason_str:
                        message += f". Reasons: {reason_str}"
                    request.update_status(ScaleOutStatus.FAILED, message)
                    return
                else:
                    logger.warning(
                        f"Partial failure ({len(request.failed_engines)} failed), "
                        f"keeping {len(new_pairs)} successful engines per policy '{policy}'"
                    )
                    await self._rollback_engines(failed_engine_actors)

            if not new_pairs:
                await self._rollback_engines(failed_engine_actors)
                connect_reason = scale_utils._aggregate_scale_out_reasons(failure_reasons)
                request.failure_categories = scale_utils._scale_out_failure_categories(failure_reasons)
                request.update_status(
                    ScaleOutStatus.FAILED,
                    f"Failed to connect to any external engines: {connect_reason}"
                    if connect_reason
                    else "Failed to connect to any external engines",
                )
                return

            # Step 3: Finalize registration (health check → DCS → weight sync → router → server)
            result = await self._finalize_engine_group_registration(
                request=request,
                srv=srv,
                engine_init_pairs=new_pairs,
                rank_offset=total_engines,
                router_ip=router_ip,
                router_port=router_port,
                log_prefix="[ScaleOut] External:",
            )

            if result.success:
                request.engine_ids = [f"engine_{total_engines + i}" for i in range(len(new_pairs))]
                self._update_scale_out_final_status(
                    request, srv, request.engine_ids, request.failed_engines, failure_reasons
                )
                # Override to ACTIVE since external mode handles partial success differently
                if request.engine_ids:
                    request.update_status(ScaleOutStatus.ACTIVE)
                    logger.info(
                        f"External scale-out completed: {len(new_pairs)} engines connected to model '{request.model_name}'"
                    )
            else:
                await self._rollback_engines([engine for engine, _ in new_pairs])
                if result.reason is not None:
                    request.failure_categories = scale_utils._scale_out_failure_categories([result.reason])
                request.update_status(
                    ScaleOutStatus.FAILED,
                    f"Engine registration failed: {result.reason}" if result.reason else "Engine registration failed",
                )

        except Exception as e:
            # Surface only the exception type, never its args (may leak); full exc logged below.
            failure = ScaleOutFailure(ScaleOutFailureCategory.UNKNOWN, type(e).__name__)
            request.failure_categories = scale_utils._scale_out_failure_categories([failure])
            request.update_status(ScaleOutStatus.FAILED, f"External scale-out failed: {failure.message()}")
            logger.exception(f"External scale-out failed for request {request.request_id}")
            # Clean up all engines
            all_actors = [engine for engine, _ in new_pairs] + failed_engine_actors
            if all_actors:
                await self._rollback_engines(all_actors)

    async def _finalize_engine_group_registration(
        self,
        request: ScaleOutRequest,
        srv: RolloutServer,
        engines: list | None = None,
        *,
        engine_init_pairs: list[tuple[Any, ray.ObjectRef]] | None = None,
        engine_group: EngineGroup | None = None,
        rank_offset: int = 0,
        router_ip: str | None = None,
        router_port: int | None = None,
        replica_idx: int | None = None,
        log_prefix: str = "[ScaleOut]",
    ) -> EngineFinalizeResult:
        """Finalize engine group registration: health check → weight sync →
        DCS.

        → router → server → health monitor.

        This is a shared helper for both ray_native and external scale-out modes.

        Args:
            request: The scale-out request.
            srv: The target RolloutServer.
            engines: List of engine actors (already started/connected).
            engine_init_pairs: Successful actor/init-ref pairs (for external mode).
            engine_group: Pre-created EngineGroup (for ray_native mode). If None, creates one.
            rank_offset: Rank offset for new engines (used when creating EngineGroup).
            router_ip: Router IP address.
            router_port: Router port.
            replica_idx: Replica index for logging (optional).
            log_prefix: Prefix for log messages.

        Returns:
            An ``EngineFinalizeResult``. On failure ``group`` is None and
            ``reason`` describes the specific failure (health / weight sync /
            precheck transport / DCS / router) so the caller can surface the
            real root cause instead of a generic message.
        """
        if engine_init_pairs is not None:
            engines = [engine for engine, _ in engine_init_pairs]
        replica_str = f"Replica {replica_idx}" if replica_idx is not None else "Engines"
        remaining_timeout = max(10.0, request.timeout_secs - (time.time() - request.created_at))

        # Step 1: Health check
        healthy = await self._health_check_engines(engines, timeout=remaining_timeout)
        if not healthy:
            logger.error(f"{log_prefix} {replica_str}: health check failed")
            return EngineFinalizeResult(False, reason=ScaleOutFailure(ScaleOutFailureCategory.HEALTH_CHECK_FAILED))

        # Step 2: Sync weights from seed engine before publishing the engines
        # to DCS. A failed scale-out engine must never enter the actor's normal
        # DCS topology, otherwise the next full weight update can fail and
        # escalate an isolated scale-out failure into a global restart.
        with self._engine_lifecycle_lock:
            if request.status == ScaleOutStatus.CANCELLED:
                return EngineFinalizeResult(False)
            request.update_status(ScaleOutStatus.WEIGHT_SYNCING)
        logger.info(f"{log_prefix} {replica_str}: starting weight sync from seed engine...")
        sync_timeout = max(30.0, request.timeout_secs - (time.time() - request.created_at))
        sync_reasons: list[ScaleOutFailure] = []
        initial_generations = {}
        if engine_group is not None:
            for first in range(0, len(engine_group.all_engines), engine_group.nodes_per_engine):
                slots = tuple(engine_group.all_engines[first : first + engine_group.nodes_per_engine])
                if len(slots) == engine_group.nodes_per_engine and all(engine is not None for engine in slots):
                    initial_generations[slots[0]._actor_id.hex()] = tuple(engine._actor_id.hex() for engine in slots)
        else:
            initial_generations = {
                engine._actor_id.hex(): (engine._actor_id.hex(),) for engine in engines if engine is not None
            }
        async with self._scale_out_weight_sync_lock(sync_timeout) as failure:
            if failure is not None:
                return EngineFinalizeResult(False, reason=failure)
            sync_ok = await self._sync_weights_from_seed_engine(
                engines,
                replica_generations=initial_generations,
                timeout=sync_timeout,
                model_name=request.model_name,
                run_precheck=(engine_group is not None and getattr(self.args, "scale_weight_sync_precheck", True)),
                reason_sink=sync_reasons,
            )
            if not sync_ok:
                logger.error(f"{log_prefix} {replica_str}: weight sync failed")
                return EngineFinalizeResult(
                    False,
                    reason=(
                        sync_reasons[-1]
                        if sync_reasons
                        else ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED)
                    ),
                )

            # Step 3: Register to DCS coordinator only after weight sync succeeds.
            logger.info(f"{log_prefix} {replica_str}: registering {len(engines)} engines to DCS...")
            try:
                register_handles = [engine.register_dcs.remote() for engine in engines if engine is not None]
                if register_handles:
                    remaining_dcs = max(10.0, request.timeout_secs - (time.time() - request.created_at))
                    await asyncio.wait_for(asyncio.gather(*register_handles), timeout=remaining_dcs)
                logger.info(f"{log_prefix} {replica_str}: DCS registration completed")
            except Exception as e:
                logger.error(f"{log_prefix} {replica_str}: DCS registration failed: {e}")
                return EngineFinalizeResult(
                    False, reason=ScaleOutFailure(ScaleOutFailureCategory.DCS_REGISTRATION_FAILED, str(e))
                )

            # Step 4: Register to router (AFTER weight sync and DCS registration)
            logger.info(f"{log_prefix} {replica_str}: registering to router...")
            try:
                register_router_handles = [
                    engine.register_to_router.remote() for engine in engines if engine is not None
                ]
                if register_router_handles:
                    register_results = await asyncio.wait_for(asyncio.gather(*register_router_handles), timeout=30)
                    if not all(result is True for result in register_results):
                        rejected_count = sum(result is not True for result in register_results)
                        raise RuntimeError(f"Router rejected {rejected_count} engine(s)")
                logger.info(f"{log_prefix} {replica_str}: router registration completed")
            except Exception as e:
                logger.error(f"{log_prefix} {replica_str}: router registration failed: {e}")
                return EngineFinalizeResult(
                    False, reason=ScaleOutFailure(ScaleOutFailureCategory.ROUTER_REGISTRATION_FAILED, str(e))
                )

            # Step 5: Create or use existing EngineGroup
            if engine_group is None:
                engine_group = EngineGroup(
                    args=self.args,
                    pg=None,  # External mode doesn't need placement group
                    all_engines=engines,
                    engine_init_records={
                        i: _EngineInitRecord(ref) for i, (_, ref) in enumerate(engine_init_pairs or [])
                    },
                    num_gpus_per_engine=self.args.rollout_num_gpus_per_engine,
                    num_new_engines=len(engines),
                    worker_type="regular",
                    rank_offset=rank_offset,
                    gpu_offset=0,
                    router_ip=router_ip,
                    router_port=router_port,
                    is_scaled_out=True,
                    skip_dcs_registration=False,  # Already registered above
                )
            else:
                # Mark DCS registration as done (for ray_native mode)
                engine_group.skip_dcs_registration = False
            for record in engine_group.engine_init_records.values():
                record.pending_router_registration = False

            # Step 6: Add to server
            with self._engine_lifecycle_lock:
                if request.status == ScaleOutStatus.CANCELLED:
                    return EngineFinalizeResult(False)
                srv.engine_groups.append(engine_group)
            engine_group.num_new_engines = 0

            # Step 7: Register health monitor
            if self.args.use_fault_tolerance and not getattr(self.args, "inference_recovery", False):
                on_actor_dead = (
                    engine_group.cleanup_confirmed_dead_engine
                    if engine_group.uses_elastic_registry_cleanup()
                    else None
                )
                monitor = RolloutHealthMonitor(
                    engine_group,
                    self.args,
                    on_actor_dead=on_actor_dead,
                    require_confirmed_shutdown=self._inference_only,
                )
                monitor.start()
                self._health_monitors.append(monitor)

            logger.info(
                f"{log_prefix} {replica_str}: fully registered. "
                f"Total engine_groups: {len(srv.engine_groups)}, "
                f"total engines: {sum(len(g.all_engines) for g in srv.engine_groups)}"
            )
            return EngineFinalizeResult(True, group=engine_group)

    def _update_scale_out_final_status(
        self,
        request: ScaleOutRequest,
        srv: RolloutServer,
        succeeded_engine_ids: list[str],
        failed_engine_ids: list[str],
        failure_reasons: list[ScaleOutFailure] | None = None,
    ) -> None:
        """Update the final status of a scale-out request.

        Args:
            request: The scale-out request.
            srv: The target RolloutServer.
            succeeded_engine_ids: List of successfully added engine IDs.
            failed_engine_ids: List of failed engine/replica IDs.
            failure_reasons: Per-replica root-cause reasons (deduped for the
                error_message). Lets the TUI categorize the real cause
                (provision timeout / NCCL transport mismatch / weight sync /
                health) instead of a generic "All N replicas failed".
        """
        request.engine_ids = succeeded_engine_ids
        request.failed_engines = failed_engine_ids

        total_requested = request.num_replicas or len(request.engine_urls)

        # Canonicalize, dedupe (by category), and bound reasons so the
        # error_message never leaks raw exception text / addresses / tracebacks
        # and stays length-bounded.
        reason_str = scale_utils._aggregate_scale_out_reasons(failure_reasons)
        request.failure_categories = scale_utils._scale_out_failure_categories(failure_reasons)

        if not succeeded_engine_ids:
            if reason_str:
                message = f"scale-out failed: {reason_str}. Failed engines: {failed_engine_ids}"
            else:
                message = f"All {total_requested} replicas failed to scale out. Failed: {failed_engine_ids}"
            request.update_status(ScaleOutStatus.FAILED, message)
            logger.error(f"[ScaleOut] ❌ Scale-out completely failed: 0/{total_requested} replicas succeeded")
        elif len(succeeded_engine_ids) == total_requested:
            request.update_status(ScaleOutStatus.ACTIVE)
            logger.info(
                f"[ScaleOut] ✅ Scale-out completed successfully: {total_requested}/{total_requested} "
                f"engines (IDs: {succeeded_engine_ids}) added to model '{request.model_name}'. "
                f"Total engines now: {sum(len(g.all_engines) for g in srv.engine_groups)}"
            )
        else:
            partial_message = (
                f"Partial scale-out: {len(succeeded_engine_ids)}/{total_requested} replicas succeeded. "
                f"Succeeded: {succeeded_engine_ids}. Failed: {failed_engine_ids}."
            )
            if reason_str:
                partial_message += f" Reasons: {reason_str}."
            request.update_status(ScaleOutStatus.PARTIAL, partial_message)
            logger.warning(
                f"[ScaleOut] ⚠️ Partial scale-out: {len(succeeded_engine_ids)}/{total_requested} "
                f"replicas succeeded (IDs: {succeeded_engine_ids}). "
                f"Failed replicas: {failed_engine_ids}. Keeping successful replicas active. "
                f"Total engines now: {sum(len(g.all_engines) for g in srv.engine_groups)}"
            )

    async def _get_current_weight_version(self) -> str | None:
        """Get the current weight version from an existing healthy engine.

        Returns:
            Current weight version string, or None if not available
        """
        for srv in self.servers.values():
            for group in srv.engine_groups:
                for engine in group.engines:
                    if engine is not None:
                        try:
                            version = await asyncio.wait_for(engine.get_weight_version.remote(), timeout=5)
                            if version is not None:
                                return version
                        except Exception:
                            continue
        return None

    def _get_healthy_seed_engines(self, model_name: str = "default") -> list:
        """Return a list of healthy seed engines, preferring initial (non-
        scaled-out) engines."""
        srv = self._get_server(model_name)
        if srv is None:
            return []
        initial_candidates = []
        scaled_candidates = []
        for group in srv.engine_groups:
            target = initial_candidates if not group.is_scaled_out else scaled_candidates
            for replica, engine in enumerate(group.engines):
                if engine is not None:
                    try:
                        version = ray.get(engine.get_weight_version.remote(), timeout=5)
                        if version is not None and version != "default":
                            first = replica * group.nodes_per_engine
                            slots = group.all_engines[first : first + group.nodes_per_engine]
                            if self._seed_is_current is None or self._seed_is_current(group, slots, str(version)):
                                target.append(engine)
                    except Exception:
                        continue
        return initial_candidates + scaled_candidates

    def _get_healthy_seed_engine(self, model_name: str = "default"):
        candidates = self._get_healthy_seed_engines(model_name)
        return candidates[0] if candidates else None

    async def _sync_single_engine_weights(
        self,
        seed_engine,
        new_engine,
        engine_index: int,
        total_engines: int,
        master_address: str,
        tp_size: int,
        timeout: float,
    ) -> bool:
        """Sync weights from seed engine to a single new engine via NCCL.

        Returns True on success and False on completed failures. Raises
        ``_WeightSyncTimeoutError`` when remote work may still be running.

        Robustness:
        - Ports for the weight-send group's rank-0 bind are allocated on the
          seed node within a bounded window below the OS ephemeral range to
          avoid port collisions. TODO(agent): for "external" engines the actor
          may be a proxy on a different node than the bind target, so the probe
          could run on the wrong node; out of scope here.
        - Completed init/send failures are retried with a fresh, rotated port
          window. Timeouts fail immediately because the underlying remote work
          may still be running and cannot be retried transactionally.
        - Result validation is fail-closed: only ``success is True`` passes.
        """
        next_start_port = None
        for attempt in range(1, self._WEIGHT_SYNC_MAX_INIT_ATTEMPTS + 1):
            try:
                ports = await self._allocate_weight_sync_ports(
                    seed_engine,
                    tp_size,
                    start_port=next_start_port,
                )
                next_start_port = int(ports[-1]) + 1
                if next_start_port + tp_size > self._WEIGHT_SYNC_PORT_MAX:
                    next_start_port = self._WEIGHT_SYNC_PORT_BASE
            except Exception as e:
                logger.warning(
                    f"[ScaleOut][WeightSync] Port allocation failed for engine "
                    f"{engine_index + 1} (attempt {attempt}/{self._WEIGHT_SYNC_MAX_INIT_ATTEMPTS}): {e}"
                )
                continue
            ports_str = ",".join(ports)
            group_name = f"direct_sync_{uuid.uuid4().hex[:8]}"

            logger.info(
                f"[ScaleOut][WeightSync] Syncing engine {engine_index + 1}/{total_engines} "
                f"(attempt {attempt}/{self._WEIGHT_SYNC_MAX_INIT_ATTEMPTS}): "
                f"master={master_address}, ports={ports_str}, group={group_name}"
            )

            try:
                phase = "NCCL group init"
                dist_backend = device_utils.get_dist_backend()
                init_seed_ref = seed_engine.init_weights_send_group_for_remote_instance.remote(
                    master_address=master_address,
                    ports=ports_str,
                    group_rank=0,
                    world_size=2,
                    group_name=group_name,
                    backend=dist_backend,
                )
                init_new_ref = new_engine.init_weights_send_group_for_remote_instance.remote(
                    master_address=master_address,
                    ports=ports_str,
                    group_rank=1,
                    world_size=2,
                    group_name=group_name,
                    backend=dist_backend,
                )
                init_results = await asyncio.wait_for(
                    asyncio.gather(init_seed_ref, init_new_ref, return_exceptions=True),
                    timeout=min(timeout, 120),
                )

                for j, result in enumerate(init_results):
                    side = "seed" if j == 0 else "new"
                    if not (isinstance(result, dict) and result.get("success") is True):
                        msg = result.get("message", "unknown") if isinstance(result, dict) else repr(result)
                        raise RuntimeError(f"Failed to init NCCL group on {side}: {msg}")

                logger.info(f"[ScaleOut][WeightSync] NCCL group initialized for engine {engine_index + 1}")

                phase = "weight send"
                send_seed_ref = seed_engine.send_weights_to_remote_instance.remote(
                    master_address=master_address,
                    ports=ports_str,
                    group_name=group_name,
                )
                send_new_ref = new_engine.send_weights_to_remote_instance.remote(
                    master_address=master_address,
                    ports=ports_str,
                    group_name=group_name,
                )
                send_results = await asyncio.wait_for(
                    asyncio.gather(send_seed_ref, send_new_ref, return_exceptions=True),
                    timeout=min(timeout, 300),
                )

                for j, result in enumerate(send_results):
                    side = "seed" if j == 0 else "new"
                    if not (isinstance(result, dict) and result.get("success") is True):
                        msg = result.get("message", "unknown") if isinstance(result, dict) else repr(result)
                        raise RuntimeError(f"Failed to send weights on {side}: {msg}")

                logger.info(
                    f"[ScaleOut][WeightSync] Weight sync completed for engine {engine_index + 1}/{total_engines}"
                )
                return True

            except asyncio.TimeoutError as exc:
                # wait_for cancellation does not guarantee cancellation of the
                # underlying Ray/HTTP work. Retrying could overlap two NCCL
                # operations on the same engines, so fail and let the caller
                # roll back the new engine.
                message = (
                    f"[ScaleOut][WeightSync] {phase} timed out for engine {engine_index + 1}; "
                    "not retrying because the remote operation may still be running"
                )
                logger.error(message)
                raise _WeightSyncTimeoutError(message) from exc
            except Exception as e:
                logger.warning(
                    f"[ScaleOut][WeightSync] Failed to sync engine {engine_index + 1} "
                    f"(attempt {attempt}/{self._WEIGHT_SYNC_MAX_INIT_ATTEMPTS}): {e}"
                )
                # Retry with a fresh, rotated port window on the next attempt.
                continue

        logger.warning(
            f"[ScaleOut][WeightSync] Giving up on engine {engine_index + 1} "
            f"after {self._WEIGHT_SYNC_MAX_INIT_ATTEMPTS} attempt(s)"
        )
        return False

    def _next_weight_sync_start_port(self, tp_size: int) -> int:
        """Return a rotating start port inside the bounded weight-sync window.

        The cursor is advanced by ``tp_size`` on every call so concurrent syncs
        (all driven on the same event loop, hence not truly parallel) and
        successive retries request DISJOINT windows, minimising overlap without
        a stateful cross-process lease. It wraps back to the base when the
        window would be exceeded.
        """
        cursor = getattr(self, "_weight_sync_port_cursor", None)
        if cursor is None or cursor + tp_size > self._WEIGHT_SYNC_PORT_MAX:
            cursor = self._WEIGHT_SYNC_PORT_BASE
        self._weight_sync_port_cursor = cursor + tp_size
        return cursor

    async def _allocate_weight_sync_ports(
        self,
        seed_engine,
        tp_size: int,
        start_port: int | None = None,
    ) -> list[str]:
        """Allocate ``tp_size`` consecutive ports ON THE SEED NODE (NCCL rank-0
        bind node) within the bounded window, returned as strings.

        Raises if the seed node has no free block inside the window (rather
        than scanning into the ephemeral range).
        """
        allocation_lock = getattr(self, "_weight_sync_port_allocation_lock", None)
        if allocation_lock is None:
            allocation_lock = asyncio.Lock()
            self._weight_sync_port_allocation_lock = allocation_lock

        async with allocation_lock:
            cursor = getattr(self, "_weight_sync_port_cursor", None)
            if start_port is None:
                start_port = self._next_weight_sync_start_port(tp_size)
            elif cursor is not None:
                start_port = max(start_port, cursor)

            _, base_port = await asyncio.wait_for(
                seed_engine._get_current_node_ip_and_free_port.remote(
                    start_port=start_port,
                    consecutive=tp_size,
                    max_port=self._WEIGHT_SYNC_PORT_MAX - 1,
                ),
                timeout=30,
            )
            next_port = base_port + tp_size
            if next_port + tp_size > self._WEIGHT_SYNC_PORT_MAX:
                next_port = self._WEIGHT_SYNC_PORT_BASE
            # Advance from the block actually resolved by the remote scan, not
            # merely its requested start. This also keeps concurrent retries
            # from converging on the same first-free block.
            self._weight_sync_port_cursor = next_port
        return [str(base_port + i) for i in range(tp_size)]

    async def _allocate_scale_weight_sync_precheck_ports(self, seed_engine, tp_size: int) -> list[str]:
        """Allocate an independent, bounded port block for NCCL precheck."""
        allocation_lock = getattr(self, "_scale_weight_sync_precheck_port_allocation_lock", None)
        if allocation_lock is None:
            allocation_lock = asyncio.Lock()
            self._scale_weight_sync_precheck_port_allocation_lock = allocation_lock

        async with allocation_lock:
            start_port = getattr(
                self, "_scale_weight_sync_precheck_port_cursor", self._SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE
            )
            if start_port + tp_size > self._SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX:
                start_port = self._SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE
            _, base_port = await asyncio.wait_for(
                seed_engine._get_current_node_ip_and_free_port.remote(
                    start_port=start_port,
                    consecutive=tp_size,
                    max_port=self._SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX - 1,
                ),
                timeout=30,
            )
            next_port = base_port + tp_size
            self._scale_weight_sync_precheck_port_cursor = (
                next_port
                if next_port + tp_size <= self._SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX
                else self._SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE
            )
        return [str(base_port + offset) for offset in range(tp_size)]

    async def _run_scale_weight_sync_precheck(
        self,
        seed_engine,
        new_engines: list,
        master_address: str,
        tp_size: int,
        timeout: float,
    ) -> ScaleResult:
        """Gate scale-out engines before touching the ModelRunner NCCL stack.

        Stage 1 (cheap, no NCCL): reject if the seed/new NCCL transport env
        fingerprints disagree — the common elastic-node misconfiguration. Stage
        2 (NCCL probe): a real 2-rank collective for env-matched engines; only
        launch transients retry, everything else fails closed and propagates
        the raw NCCL error.
        """
        # Stage 1: cheap env-fingerprint gate (no NCCL, no subprocess).
        try:
            seed_fingerprint = await asyncio.wait_for(
                seed_engine.get_scale_weight_sync_transport_fingerprint.remote(), timeout=15
            )
        except Exception as exc:
            logger.error(f"[ScaleOut][Precheck] Seed transport fingerprint unavailable: {exc}")
            return ScaleResult(
                False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "seed fingerprint unavailable")
            )
        for engine_index, new_engine in enumerate(new_engines):
            if new_engine is None:
                continue
            try:
                new_fingerprint = await asyncio.wait_for(
                    new_engine.get_scale_weight_sync_transport_fingerprint.remote(), timeout=15
                )
            except Exception as exc:
                logger.error(
                    f"[ScaleOut][Precheck] New engine {engine_index + 1} transport fingerprint unavailable: {exc}"
                )
                return ScaleResult(
                    False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "new fingerprint unavailable")
                )
            match, mismatch_token = scale_utils._scale_weight_sync_precheck_fingerprints_match(
                {"fingerprint": seed_fingerprint}, {"fingerprint": new_fingerprint}
            )
            if not match:
                logger.error(
                    f"[ScaleOut][Precheck] env fingerprint mismatch ({mismatch_token}): "
                    f"seed={seed_fingerprint}, new={new_fingerprint}"
                )
                return ScaleResult(
                    False,
                    ScaleOutFailure(
                        ScaleOutFailureCategory.NCCL_PRECHECK_TRANSPORT_MISMATCH,
                        mismatch_token or "transport_fingerprint_mismatch",
                    ),
                )

        # Stage 2: NCCL connectivity probe (env already validated above).
        retryable = {PrecheckProbeCategory.LAUNCH_TRANSIENT}
        for engine_index, new_engine in enumerate(new_engines):
            if new_engine is None:
                continue
            for attempt in range(1, self._SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS + 1):
                try:
                    ports = await self._allocate_scale_weight_sync_precheck_ports(seed_engine, tp_size)
                except Exception as exc:
                    logger.error(f"[ScaleOut][Precheck] Port allocation failed for engine {engine_index + 1}: {exc}")
                    return ScaleResult(
                        False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "port allocation error")
                    )
                ports_str = ",".join(ports)
                run_token = f"precheck-{uuid.uuid4().hex}"
                per_actor_timeout = min(max(timeout, 10.0), 120.0)
                logger.info(
                    f"[ScaleOut][Precheck] Probing engine {engine_index + 1}/{len(new_engines)} "
                    f"(attempt {attempt}/{self._SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS}): "
                    f"master={master_address}, ports={ports_str}, token={run_token}"
                )
                seed_ref = seed_engine.run_scale_weight_sync_precheck.remote(
                    master_address=master_address,
                    ports=ports_str,
                    group_rank=0,
                    run_token=run_token,
                    tp_size=tp_size,
                    timeout_secs=per_actor_timeout,
                )
                new_ref = new_engine.run_scale_weight_sync_precheck.remote(
                    master_address=master_address,
                    ports=ports_str,
                    group_rank=1,
                    run_token=run_token,
                    tp_size=tp_size,
                    timeout_secs=per_actor_timeout,
                )
                try:
                    seed_result, new_result = await asyncio.wait_for(
                        asyncio.gather(seed_ref, new_ref, return_exceptions=True),
                        timeout=per_actor_timeout + 15,
                    )
                except asyncio.TimeoutError:
                    logger.error(f"[ScaleOut][Precheck] Manager timeout for token {run_token}")
                    return ScaleResult(
                        False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "manager timeout")
                    )

                if isinstance(seed_result, Exception):
                    logger.error(f"[ScaleOut][Precheck] Seed actor failed for token {run_token}: {seed_result}")
                    return ScaleResult(
                        False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "seed actor error")
                    )
                if isinstance(new_result, Exception):
                    logger.error(f"[ScaleOut][Precheck] New actor failed for token {run_token}: {new_result}")
                    return ScaleResult(
                        False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "new actor error")
                    )

                # A multi-node TP topology (tp_size spans >1 node) cannot be
                # exercised by the single-node probe, but the real direct sync
                # handles it. Skip the precheck instead of fail-closing the whole
                # scale-out.
                seed_probe = PrecheckProbeCategory.from_wire(seed_result.get("category"))
                new_probe = PrecheckProbeCategory.from_wire(new_result.get("category"))
                if seed_probe.is_skip or new_probe.is_skip:
                    logger.info("[ScaleOut][Precheck] Skipped (unsupported topology); proceeding to real weight sync")
                    return ScaleResult(True)

                if seed_result.get("success") and new_result.get("success"):
                    logger.info(f"[ScaleOut][Precheck] PASS engine {engine_index + 1}")
                    break

                probe_categories = {
                    PrecheckProbeCategory.from_wire(result.get("category"))
                    for result in (seed_result, new_result)
                    if not result.get("success")
                }
                # Surface a clear reason from whichever side failed: the probe's
                # raw exception (``error``) or a pre-launch check's ``message``
                # (e.g. gpu-mapping / insufficient memory — also how a non-NCCL
                # accelerator surfaces here: the GPU-memory query fails).
                raw_error = next(
                    (
                        f"{result.get('error_type')}: {result.get('error')}"
                        if result.get("error")
                        else str(result.get("message") or "")
                        for result in (seed_result, new_result)
                        if not result.get("success") and (result.get("error") or result.get("message"))
                    ),
                    "",
                )
                sorted_values = sorted(category.value for category in probe_categories)
                logger.warning(
                    f"[ScaleOut][Precheck] FAIL engine {engine_index + 1}, categories={sorted_values}: {raw_error}"
                )
                if attempt >= self._SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS or not probe_categories.issubset(
                    retryable
                ):
                    detail = raw_error or ",".join(sorted_values)
                    # Full NCCL detail (fingerprints + per-rank log tails) goes to
                    # this stable log, searchable by run_token; only the concise
                    # ``detail`` reaches the TUI/error_message.
                    seed_tails = " | ".join(r.get("log_tail", "") for r in seed_result.get("results", []))
                    new_tails = " | ".join(r.get("log_tail", "") for r in new_result.get("results", []))
                    logger.error(
                        f"[ScaleOut][Precheck] FAILED token={run_token} engine={engine_index + 1} "
                        f"categories={sorted_values} detail={detail!r}\n"
                        f"  seed fingerprint={seed_result.get('fingerprint')} log_tail={seed_tails}\n"
                        f"  new  fingerprint={new_result.get('fingerprint')} log_tail={new_tails}"
                    )
                    return ScaleResult(False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, detail))
            else:
                return ScaleResult(
                    False, ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "exhausted retry attempts")
                )
        return ScaleResult(True)

    async def _validate_seed_engine(self, seed_engine, timeout: float = 10.0):
        """Validate a seed engine and return (weight_version, master_address)
        or None."""
        try:
            seed_weight_version = await asyncio.wait_for(seed_engine.get_weight_version.remote(), timeout=timeout)
            if not seed_weight_version or seed_weight_version == "default":
                return None
            seed_url = await asyncio.wait_for(seed_engine.get_url.remote(), timeout=5)
            if not seed_url:
                return None
            from urllib.parse import urlparse

            parsed = urlparse(seed_url)
            master_address = parsed.hostname
            if not master_address:
                return None
            return seed_weight_version, master_address
        except Exception as e:
            logger.warning(f"[ScaleOut][WeightSync] Seed validation failed: {e}")
            return None

    @asynccontextmanager
    async def _scale_out_weight_sync_lock(self, timeout: float) -> AsyncIterator[ScaleOutFailure | None]:
        scale_out_owner_acquired = False
        weight_sync_lock_acquired = False
        try:
            # Claim the lifecycle owner before taking the distributed lock.
            # Otherwise scale-out can hold that lock while waiting for a
            # DRAINING group whose eviction is waiting for a training update
            # blocked on the same lock.
            owner_deadline = time.monotonic() + timeout
            while True:
                with self._engine_lifecycle_lock:
                    has_draining_elastic_group = any(
                        group.is_scaled_out and group.lifecycle_status is EngineGroupLifecycle.DRAINING
                        for srv in self.servers.values()
                        for group in srv.engine_groups
                    )
                    if not has_draining_elastic_group and not self._scale_out_weight_updating:
                        self._scale_out_weight_updating = True
                        scale_out_owner_acquired = True
                        break
                if time.monotonic() >= owner_deadline:
                    yield ScaleOutFailure(
                        ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                        "timed out waiting for an elastic topology operation",
                    )
                    return
                await asyncio.sleep(0.5)

            # Prevent Actor-side DCS weight sync from overlapping with this
            # remote instance sync. Both use the seed engine's NCCL stack.
            while not weight_sync_lock_acquired:
                attempt = asyncio.ensure_future(self._weight_sync_lock.acquire.remote())
                try:
                    weight_sync_lock_acquired = await asyncio.shield(attempt)
                except asyncio.CancelledError:
                    weight_sync_lock_acquired = await attempt
                    raise
                if not weight_sync_lock_acquired:
                    if time.monotonic() >= owner_deadline:
                        yield ScaleOutFailure(
                            ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "timed out waiting for training weight sync"
                        )
                        return
                    await asyncio.sleep(0.5)

            yield None
        finally:
            try:
                if weight_sync_lock_acquired:
                    await self._weight_sync_lock.release.remote()
            finally:
                if scale_out_owner_acquired:
                    with self._engine_lifecycle_lock:
                        self._scale_out_weight_updating = False

    async def _sync_weights_from_seed_engine(
        self,
        new_engines: list,
        timeout: float = 180.0,
        model_name: str = "default",
        run_precheck: bool = False,
        reason_sink: list[ScaleOutFailure] | None = None,
        replica_generations: dict[str, tuple[str, ...]] | None = None,
        required_version: str | None = None,
    ) -> bool:
        if not new_engines:
            logger.info("[ScaleOut][WeightSync] No new engines to sync")
            return True

        # Receipts describe the exact full replica before transport starts.
        # A healthy, versioned head cannot prove that a replacement follower
        # participated in an earlier successful sync.
        generations = dict(replica_generations or {})
        with self._engine_lifecycle_lock:
            for server in self.servers.values():
                for group in server.engine_groups:
                    for first in range(0, len(group.all_engines), group.nodes_per_engine):
                        slots = tuple(group.all_engines[first : first + group.nodes_per_engine])
                        if len(slots) == group.nodes_per_engine and all(engine is not None for engine in slots):
                            generations[slots[0]._actor_id.hex()] = tuple(engine._actor_id.hex() for engine in slots)
        for engine in new_engines:
            if engine is not None:
                self._seed_sync_receipts.pop(engine._actor_id.hex(), None)

        def _record(failure: ScaleOutFailure) -> None:
            if reason_sink is not None:
                reason_sink.append(failure)

        logger.info(f"[ScaleOut][WeightSync] Starting weight sync for {len(new_engines)} engines")

        seed_candidates = [
            engine for engine in self._get_healthy_seed_engines(model_name) if engine not in new_engines
        ]
        if not seed_candidates:
            logger.warning("[ScaleOut][WeightSync] No healthy seed engines found, weight sync failed")
            _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "no healthy seed engine"))
            return False

        # Pause generation on all new engines before weight sync
        # This ensures no pending requests during flush_cache
        logger.info("[ScaleOut][WeightSync] Pausing generation on new engines...")
        pause_refs = []
        for engine in new_engines:
            if engine is not None:
                pause_refs.append(engine.pause_generation.remote())
        if pause_refs:
            try:
                pause_results = await asyncio.wait_for(
                    asyncio.gather(*pause_refs, return_exceptions=True),
                    timeout=60,
                )
                pause_errors = [result for result in pause_results if isinstance(result, Exception)]
                if pause_errors:
                    logger.warning(f"[ScaleOut][WeightSync] Failed to pause {len(pause_errors)} new engine(s)")
                    _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "could not pause new engines"))
                    return False
            except Exception as e:
                logger.warning(f"[ScaleOut][WeightSync] Failed to pause new engines: {e}")
                _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, f"pause error: {e}"))
                return False

        pp_size = max(getattr(self.args, "sglang_pp_size", 1), 1)
        rollout_gpus_per_engine = max(getattr(self.args, "rollout_num_gpus_per_engine", 1), 1)
        tp_size = max(rollout_gpus_per_engine // pp_size, 1)

        if run_precheck:
            precheck_seed = None
            precheck_address = None
            for candidate in seed_candidates:
                validated = await self._validate_seed_engine(candidate)
                if validated is not None:
                    _, precheck_address = validated
                    precheck_seed = candidate
                    break
            if precheck_seed is None or precheck_address is None:
                logger.error("[ScaleOut][Precheck] No valid seed available")
                _record(ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "no valid seed available"))
                return False
            precheck_result = await self._run_scale_weight_sync_precheck(
                precheck_seed,
                new_engines,
                master_address=precheck_address,
                tp_size=tp_size,
                timeout=timeout,
            )
            if not precheck_result.success:
                logger.error("[ScaleOut][Precheck] Failed; real direct sync will not run")
                _record(precheck_result.reason or ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL))
                return False
            # The real sync must use the exact seed whose node and runtime
            # were admitted by precheck.
            seed_candidates = [precheck_seed]

        start_time = time.time()
        pending_engines = [(i, e) for i, e in enumerate(new_engines) if e is not None]
        synced_indices: set[int] = set()
        total_live = len(pending_engines)

        # Iterate over seed candidates with fallback: if the current seed
        # fails (crash, network issue), retry remaining engines with the
        # next candidate.
        for seed_idx, seed_engine in enumerate(seed_candidates):
            if not pending_engines:
                break
            if time.time() - start_time > timeout:
                logger.warning("[ScaleOut][WeightSync] Overall timeout reached")
                break

            validated = await self._validate_seed_engine(seed_engine)
            if validated is None:
                logger.warning(f"[ScaleOut][WeightSync] Seed candidate {seed_idx} invalid, trying next")
                continue
            seed_weight_version, master_address = validated
            if required_version is not None and str(seed_weight_version) != required_version:
                continue
            required_version = str(seed_weight_version)

            logger.info(
                f"[ScaleOut][WeightSync] Using seed candidate {seed_idx} "
                f"(version={seed_weight_version}) for {len(pending_engines)} engine(s)"
            )

            # Parallel sync with concurrency limit
            max_concurrent = getattr(self.args, "scale_out_max_concurrent_weight_syncs", 4)
            semaphore = asyncio.Semaphore(max_concurrent)
            remaining = max(30.0, timeout - (time.time() - start_time))

            async def _sync_one(idx, engine, _seed=seed_engine, _addr=master_address, _rem=remaining):
                async with semaphore:
                    return await self._sync_single_engine_weights(
                        seed_engine=_seed,
                        new_engine=engine,
                        engine_index=idx,
                        total_engines=len(new_engines),
                        master_address=_addr,
                        tp_size=tp_size,
                        timeout=_rem,
                    )

            try:
                results = await asyncio.wait_for(
                    asyncio.gather(
                        *[_sync_one(i, e) for i, e in pending_engines],
                        return_exceptions=True,
                    ),
                    timeout=remaining + 30,
                )
            except asyncio.TimeoutError:
                logger.warning("[ScaleOut][WeightSync] Batch sync timed out")
                _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "batch sync timed out"))
                return False

            timeout_error = next(
                (result for result in results if isinstance(result, _WeightSyncTimeoutError)),
                None,
            )
            if timeout_error is not None:
                logger.error(f"[ScaleOut][WeightSync] Aborting seed fallback after timeout: {timeout_error}")
                _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "remote operation timed out"))
                return False

            next_pending = []
            for (i, e), result in zip(pending_engines, results):
                if isinstance(result, Exception) or not result:
                    next_pending.append((i, e))
                else:
                    synced_indices.add(i)
                    identity = e._actor_id.hex()
                    if identity in generations:
                        self._seed_sync_receipts[identity] = (generations[identity], str(seed_weight_version))
            pending_engines = next_pending

            if pending_engines:
                logger.info(
                    f"[ScaleOut][WeightSync] {len(pending_engines)} engine(s) failed "
                    f"with seed {seed_idx}, trying next candidate"
                )

        success_count = len(synced_indices)

        if success_count == 0 and total_live > 0:
            logger.warning("[ScaleOut][WeightSync] Failed to sync any engines")
            _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "NCCL sync failed for all engines"))
            return False

        logger.info("[ScaleOut][WeightSync] Flushing cache on new engines")
        flush_refs = []
        for engine in new_engines:
            if engine is not None:
                flush_refs.append(engine.flush_cache.remote())
        if flush_refs:
            try:
                await asyncio.wait_for(asyncio.gather(*flush_refs, return_exceptions=True), timeout=30)
            except Exception:
                logger.warning("[ScaleOut][WeightSync] Some flush_cache calls timed out")

        logger.info(f"[ScaleOut][WeightSync] Weight sync completed: {success_count}/{total_live} engines synced")
        if success_count != total_live:
            _record(
                ScaleOutFailure(
                    ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, f"only {success_count}/{total_live} engines synced"
                )
            )
            return False

        resume_refs = [engine.continue_generation.remote() for engine in new_engines if engine is not None]
        if resume_refs:
            try:
                await asyncio.wait_for(asyncio.gather(*resume_refs), timeout=30)
            except Exception as exc:
                _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, f"resume error: {exc}"))
                return False
        return True

    async def _health_check_engines(self, engines: list, timeout: float = 60.0) -> bool:
        """Check health of engines.

        Args:
            engines: List of engine Ray actors
            timeout: Timeout in seconds

        Returns:
            True if all engines are healthy
        """
        logger.info(f"[HealthCheck] Starting health check for {len(engines)} engines (timeout={timeout}s)")
        try:
            health_refs = [engine.health_generate.remote(timeout=timeout) for engine in engines]
            results = await asyncio.wait_for(asyncio.gather(*health_refs), timeout=timeout + 10)
            logger.info(f"[HealthCheck] Results: {results}")
            all_healthy = all(results)
            if all_healthy:
                logger.info(f"[HealthCheck] All {len(engines)} engines are healthy")
            else:
                failed_indices = [i for i, r in enumerate(results) if not r]
                logger.warning(f"[HealthCheck] Some engines unhealthy: failed indices={failed_indices}")
            return all_healthy
        except Exception as e:
            logger.warning(f"[HealthCheck] Health check failed with exception: {e}")
            return False

    async def _rollback_engines(self, engines_or_group) -> None:
        """Rollback failed engines.

        Steps:
        1. Unregister from DCS coordinator
        2. Graceful shutdown (unregisters from router + kills sglang process)
        3. Retain actors and propagate failure if process exit is unconfirmed

        Args:
            engines_or_group: List of engines or EngineGroup
        """
        if isinstance(engines_or_group, EngineGroup):
            engines = engines_or_group.all_engines
        else:
            engines = engines_or_group

        retained = self._unconfirmed_rollback_engines
        # Register the entire batch before any await, including cancellation.
        engines = [engine for engine in engines if engine is not None]
        for engine in engines:
            if engine not in retained:
                retained.append(engine)
        failures = []
        for engine in engines:
            try:
                await asyncio.wait_for(engine.unregister_dcs.remote(), timeout=10)
            except Exception as e:
                logger.warning(f"Failed to unregister DCS for engine during rollback: {e}")
            try:
                await asyncio.wait_for(engine.shutdown.remote(), timeout=30)
            except Exception as e:
                failures.append(e)
            else:
                retained.remove(engine)
        if failures:
            self._owner_loop.call_soon_threadsafe(self._fail_scale_out_rollback)
            raise RuntimeError(f"Rollback resource release is unconfirmed: {failures}") from failures[0]

    def _fail_scale_out_rollback(self) -> None:
        self.ledger.fences.add("scale_out_rollback")
        self.state = LifecycleState.DEAD
        self._readiness_changed.set()

    @ray.method(concurrency_group="scale_out")
    def get_scale_out_status(self, request_id: str) -> Optional[dict]:
        """Get the status of a scale-out request.

        Args:
            request_id: The request ID to query

        Returns:
            Request status dict or None if not found
        """
        request = self._scale_out_requests.get(request_id)
        return request.to_dict() if request else None

    @ray.method(concurrency_group="scale_out")
    def cancel_scale_out(self, request_id: str) -> Optional[dict]:
        """Cancel a scale-out request.

        Supports cancellation in both PENDING and CREATING states.
        When cancelled during CREATING, the polling loop inside
        ``_scale_out_ray_native`` will detect the status change and
        abort the placement group wait, cleaning up resources.

        Args:
            request_id: The request ID to cancel

        Returns:
            Updated request status or None if not found/cancellable
        """
        request = self._scale_out_requests.get(request_id)
        if request is None:
            return None
        if not request.can_cancel():
            return {"error": "Request cannot be cancelled in current state", "status": request.status.value}
        previous_status = request.status.value
        request.update_status(ScaleOutStatus.CANCELLED)
        logger.info(f"Scale-out request {request_id} cancelled (was in {previous_status} state)")
        return request.to_dict()

    def get_router_address(self, model_name: str = "default") -> dict:
        srv = self.servers.get(model_name)
        if srv is None:
            return {"router_ip": None, "router_port": None}
        return {"router_ip": srv.router_ip, "router_port": srv.router_port}

    @ray.method(concurrency_group="scale_out")
    def get_engines_info(self, model_name: Optional[str] = None) -> dict:
        """Get information about all engines.

        Args:
            model_name: Model name to query (optional, default: all models)

        Returns:
            Dict with engine information
        """
        issues: list[dict[str, str]] = []
        result = {"models": {}, "total_engines": 0, "observation": {"complete": True, "issues": issues}}

        models_to_query = {model_name: self._get_server(model_name)} if model_name else self.servers

        for name, srv in models_to_query.items():
            if srv is None:
                continue

            model_info = {
                "router_ip": srv.router_ip,
                "router_port": srv.router_port,
                "engine_groups": [],
                "total_engines": 0,
            }

            for i, group in enumerate(list(srv.engine_groups)):
                group_info = {
                    "group_index": i,
                    "worker_type": group.worker_type,
                    "num_gpus_per_engine": group.num_gpus_per_engine,
                    "num_new_engines": group.num_new_engines,
                    "engines": [],
                }

                for j, engine in enumerate(list(group.all_engines)):
                    record = group.engine_init_records.get(j)
                    engine_info = {
                        "rank": group.rank_offset + j,
                        "status": "active" if engine is not None else "dead",
                    }
                    metadata, state, issue = _read_engine_metadata(group, j, engine, record, self._engine_actor_states)
                    engine_info["actor_state"] = state
                    if metadata is not None:
                        engine_info["pid"] = metadata["pid"]
                        engine_info["node_id"] = metadata["node_id"]
                        if metadata["url"] is not None:
                            engine_info["url"] = metadata["url"]
                    if issue is not None:
                        issues.append({"scope": f"{name}/{i}/{group.rank_offset + j}", "reason": issue})
                    group_info["engines"].append(engine_info)

                model_info["engine_groups"].append(group_info)
                model_info["total_engines"] += len(group.all_engines)

            result["models"][name] = model_info
            result["total_engines"] += model_info["total_engines"]

        result["observation"]["complete"] = not issues
        return result

    @ray.method(concurrency_group="scale_out")
    def list_all_scale_out_requests(
        self, model_name: Optional[str] = None, status_filter: Optional[str] = None
    ) -> list[dict]:
        """List all scale-out requests with optional filtering.

        Args:
            model_name: Filter by target model name (e.g., "actor", "reward").
                       None returns requests for all models.
            status_filter: Filter by status (e.g., "PENDING", "ACTIVE", "FAILED").
                          None returns requests in all states.
                          Must be a valid ScaleOutStatus value.

        Returns:
            list[dict]: Requests (sorted by created_at descending), each is a
                       ScaleOutRequest.to_dict(). Empty list [] if none match.

        Raises:
            ValueError: If status_filter is not a valid ScaleOutStatus value.

        Examples:
            # All requests
            requests = ray.get(
                rollout_manager.list_all_scale_out_requests.remote()
            )

            # All PENDING requests
            pending = ray.get(
                rollout_manager.list_all_scale_out_requests.remote(
                    status_filter="PENDING"
                )
            )

            # All ACTIVE requests for the 'actor' model
            actor_active = ray.get(
                rollout_manager.list_all_scale_out_requests.remote(
                    model_name="actor",
                    status_filter="ACTIVE"
                )
            )
        """
        requests = list(self._scale_out_requests.values())

        # Filter by model_name
        if model_name is not None:
            requests = [r for r in requests if r.model_name == model_name]

        # Filter by status
        if status_filter is not None:
            try:
                status = ScaleOutStatus(status_filter)
                requests = [r for r in requests if r.status == status]
            except ValueError:
                raise ValueError(
                    f"Invalid status: '{status_filter}'. "
                    f"Must be one of: {', '.join([s.value for s in ScaleOutStatus])}"
                )

        # Sort by created_at descending (newest first)
        requests.sort(key=lambda r: r.created_at, reverse=True)

        logger.info(
            f"[ListRequests] model_name={model_name}, status_filter={status_filter}, found={len(requests)} requests"
        )

        return [r.to_dict() for r in requests]

    @ray.method(concurrency_group="scale_out")
    async def cancel_all_scale_out_requests(
        self, model_name: Optional[str] = None, status_filter: Optional[str] = None, dry_run: bool = False
    ) -> dict:
        """Cancel all scale-out requests matching criteria.

        Only requests in PENDING or CREATING state can be cancelled.
        Requests in other states are skipped and recorded in the result.

        Args:
            model_name: Only cancel requests for this model (optional).
            status_filter: Only cancel requests in this status (optional).
            dry_run: If True, only preview which requests would be cancelled.

        Returns:
            dict: With the following fields:
                - succeeded (List[str]): IDs of successfully cancelled requests
                - skipped (List[dict]): Requests that could not be cancelled and why
                  Format: [{"request_id": "...", "reason": "..."}, ...]
                - total_count (int): Total requests matching the filters
                - dry_run (bool): Whether this was a dry run
                - filters (dict): The filters that were applied

        Examples:
            # Preview which PENDING requests would be cancelled (no changes)
            result = ray.get(
                rollout_manager.cancel_all_scale_out_requests.remote(
                    status_filter="PENDING",
                    dry_run=True
                )
            )
            print(f"Would cancel: {result['succeeded']}")
            print(f"Would skip: {result['skipped']}")

            # Actually cancel all PENDING requests
            result = ray.get(
                rollout_manager.cancel_all_scale_out_requests.remote(
                    status_filter="PENDING",
                    dry_run=False
                )
            )
        """
        requests = list(self._scale_out_requests.values())

        # Apply model_name filter
        if model_name is not None:
            requests = [r for r in requests if r.model_name == model_name]

        # Apply status filter
        if status_filter is not None:
            try:
                status = ScaleOutStatus(status_filter)
                requests = [r for r in requests if r.status == status]
            except ValueError:
                raise ValueError(
                    f"Invalid status: '{status_filter}'. "
                    f"Must be one of: {', '.join([s.value for s in ScaleOutStatus])}"
                )

        succeeded = []
        skipped = []

        for request in requests:
            if dry_run:
                # Dry-run mode: preview only, no changes
                if request.can_cancel():
                    succeeded.append(request.request_id)
                    logger.info(f"[DryRun] Would cancel request {request.request_id}")
                else:
                    reason = (
                        f"Cannot cancel in {request.status.value} state. "
                        f"Only PENDING and CREATING states are cancellable."
                    )
                    skipped.append(
                        {"request_id": request.request_id, "reason": reason, "current_status": request.status.value}
                    )
                    logger.debug(f"[DryRun] Would skip request {request.request_id}: {reason}")
            else:
                # Live mode: actually cancel the request
                if request.can_cancel():
                    request.update_status(ScaleOutStatus.CANCELLED)
                    succeeded.append(request.request_id)
                    logger.info(f"[CancelAll] Cancelled scale-out request {request.request_id}")
                else:
                    reason = (
                        f"Cannot cancel in {request.status.value} state. "
                        f"Only PENDING and CREATING states are cancellable."
                    )
                    skipped.append(
                        {"request_id": request.request_id, "reason": reason, "current_status": request.status.value}
                    )
                    logger.warning(f"[CancelAll] Skipped request {request.request_id}: {reason}")

        result = {
            "succeeded": succeeded,
            "skipped": skipped,
            "total_count": len(requests),
            "dry_run": dry_run,
            "filters": {"model_name": model_name, "status_filter": status_filter},
        }

        logger.info(
            f"[CancelAll] Processed {len(requests)} requests: "
            f"cancelled={len(succeeded)}, skipped={len(skipped)}, dry_run={dry_run}"
        )

        return result

    @ray.method(concurrency_group="scale_in")
    def set_weight_updating(self, is_updating: bool) -> bool:
        """Acquire or release the fully-async topology lease.

        A DRAINING group owns the scale-in fence, so a new update must retry.
        An update admitted first may finish; scale-in waits for this owner to
        release instead of mutating the live NCCL topology underneath it.
        """
        with self._engine_lifecycle_lock:
            if is_updating and any(
                group.is_scaled_out and group.lifecycle_status is EngineGroupLifecycle.DRAINING
                for srv in self.servers.values()
                for group in srv.engine_groups
            ):
                return False
            self._training_weight_updating = is_updating
            return True

    @ray.method(concurrency_group="scale_in")
    async def sync_weights_for_scaled_out_engines(
        self,
        model_name: str | None = None,
        timeout: float = 180.0,
        *,
        required_version: str | None = None,
        confirmed_actor_ids: set[str] | None = None,
    ) -> dict:
        """Refresh elastic replicas from a seed after the DCS update."""
        if model_name is None:
            total = 0
            for name in tuple(self.servers):
                result = await self.sync_weights_for_scaled_out_engines(
                    name, timeout, required_version=required_version, confirmed_actor_ids=confirmed_actor_ids
                )
                if not result["success"]:
                    return result
                total += result["synced_count"]
            return {"success": True, "synced_count": total, "failed_engines": [], "error_message": None}

        srv = self._get_server(model_name)
        if srv is None:
            return {
                "success": False,
                "synced_count": 0,
                "failed_engines": [],
                "error_message": f"Model '{model_name}' not found",
            }

        # Collect scaled-out engines that are not in DCS topology
        scaled_out_engines = []
        for group in srv.engine_groups:
            if not group.is_scaled_out or group.lifecycle_status is not EngineGroupLifecycle.ACTIVE:
                continue
            for replica, engine in enumerate(group.engines):
                first = replica * group.nodes_per_engine
                slots = group.all_engines[first : first + group.nodes_per_engine]
                if engine is not None and not (
                    confirmed_actor_ids is not None
                    and len(slots) == group.nodes_per_engine
                    and all(node is not None and node._actor_id.hex() in confirmed_actor_ids for node in slots)
                ):
                    scaled_out_engines.append(engine)

        if not scaled_out_engines:
            logger.info("[ScaleOut][WeightSync] No scaled-out engines to sync")
            return {
                "success": True,
                "synced_count": 0,
                "failed_engines": [],
                "error_message": None,
            }

        logger.info(f"[ScaleOut][WeightSync] Starting weight sync for {len(scaled_out_engines)} scaled-out engines")

        # Sync from seed engine
        try:
            sync_reasons: list[ScaleOutFailure] = []
            async with self._scale_out_weight_sync_lock(timeout) as failure:
                if failure is not None:
                    sync_reasons.append(failure)
                    success = False
                else:
                    success = await self._sync_weights_from_seed_engine(
                        scaled_out_engines,
                        timeout=timeout,
                        model_name=model_name,
                        reason_sink=sync_reasons,
                        required_version=required_version,
                    )

            if success:
                logger.info(f"[ScaleOut][WeightSync] Successfully synced {len(scaled_out_engines)} scaled-out engines")
                return {
                    "success": True,
                    "synced_count": len(scaled_out_engines),
                    "failed_engines": [],
                    "error_message": None,
                }
            else:
                logger.warning("[ScaleOut][WeightSync] Failed to sync some scaled-out engines")
                return {
                    "success": False,
                    "synced_count": 0,
                    "failed_engines": [f"engine_{i}" for i in range(len(scaled_out_engines))],
                    "error_message": (
                        sync_reasons[-1].message() if sync_reasons else "Weight sync failed for some engines"
                    ),
                }

        except Exception as e:
            logger.exception(f"[ScaleOut][WeightSync] Exception during weight sync: {e}")
            return {
                "success": False,
                "synced_count": 0,
                "failed_engines": [f"engine_{i}" for i in range(len(scaled_out_engines))],
                "error_message": str(e),
            }

    @ray.method(concurrency_group="scale_coordination")
    def create_scale_in_request(
        self,
        model_name: str = "default",
        num_replicas: int = 0,
        engine_urls: Optional[list] = None,
        timeout_secs: Optional[float] = None,
        force: bool = False,
        dry_run: bool = False,
    ) -> dict:
        self._require_unmanaged_engine_pool()
        # Mutual exclusion: reject if any scale operation is in progress
        active = self._find_active_scale_request()
        if active is not None:
            return {
                "request_id": str(uuid.uuid4()),
                "status": "CONFLICT",
                "message": (
                    f"Another {active['type']} request is in progress: "
                    f"request_id={active['request_id']}, status={active['status']}"
                ),
            }

        srv = self._get_server(model_name)
        if srv is None:
            raise ValueError(f"Model '{model_name}' not found")

        # Count initial (non-scaled-out) engines to enforce the lower bound.
        initial_count = sum(1 for g in srv.engine_groups if not g.is_scaled_out for e in g.engines if e is not None)

        if num_replicas > 0:
            if num_replicas < initial_count:
                return {
                    "request_id": str(uuid.uuid4()),
                    "status": "REJECTED",
                    "message": (
                        f"Cannot scale below initial engine count: "
                        f"num_replicas={num_replicas} < initial_engines={initial_count}"
                    ),
                }
            current_total = sum(1 for g in srv.engine_groups for e in g.engines if e is not None)
            if current_total <= num_replicas:
                return {
                    "request_id": str(uuid.uuid4()),
                    "status": "NOOP",
                    "message": f"Already at or below target replicas: current_total={current_total}, target={num_replicas}",
                }
        elif engine_urls:
            pass
        else:
            # num_replicas <= 0 and no engine_urls: semantically equals "target 0 < initial
            # engine count". Return a clean REJECTED instead of raising ValueError (which the
            # HTTP handler would surface as a 500 Internal Server Error).
            return {
                "request_id": str(uuid.uuid4()),
                "status": "REJECTED",
                "message": (
                    f"Cannot scale below initial engine count: "
                    f"num_replicas={num_replicas} < initial_engines={initial_count}"
                ),
            }

        request = ScaleInRequest(
            request_id=str(uuid.uuid4()),
            status=ScaleInStatus.PENDING,
            model_name=model_name,
            num_replicas=num_replicas,
            engine_urls=engine_urls or [],
            timeout_secs=timeout_secs or self.args.scale_in_drain_timeout + 60.0,
            force=force,
            dry_run=dry_run,
        )
        # Recheck and insert atomically against graceful eviction claims.
        with self._engine_lifecycle_lock:
            self._require_unmanaged_engine_pool()
            active = self._find_active_scale_request()
            if active is not None:
                return {
                    "request_id": str(uuid.uuid4()),
                    "status": "CONFLICT",
                    "message": (
                        f"Another {active['type']} request is in progress: "
                        f"request_id={active['request_id']}, status={active['status']}"
                    ),
                }
            self._scale_in_requests[request.request_id] = request
            self._gc_terminal_requests()
        return request.to_dict()

    @ray.method(concurrency_group="scale_in")
    async def execute_scale_in(self, request_id: str) -> None:
        request = self._scale_in_requests.get(request_id)
        if request is None:
            logger.error(f"Scale-in request {request_id} not found")
            return
        if request.status != ScaleInStatus.PENDING:
            logger.warning(f"Scale-in request {request_id} is not in PENDING state: {request.status}")
            return

        await self._scale_in(request)

    async def _scale_in(self, request: ScaleInRequest) -> None:
        logger.info(
            f"[ScaleIn] Starting scale-in: request_id={request.request_id}, "
            f"model_name={request.model_name}, num_replicas={request.num_replicas}, "
            f"dry_run={request.dry_run}, force={request.force}"
        )
        srv = self._get_server(request.model_name)
        if srv is None:
            request.update_status(ScaleInStatus.FAILED, f"Model '{request.model_name}' not found (no rollout server)")
            return

        selected_groups: dict[int, EngineGroup] = {}
        completed_eviction_groups: set[int] = set()
        try:
            url_candidates = None
            if request.engine_urls:
                url_candidates = await self._resolve_scale_in_url_candidates(request, srv)

            with self._engine_lifecycle_lock:
                # Selection and lifecycle claim are one transaction with the
                # SIGTERM handler. Whichever enters first determines whether
                # a pending eviction is adopted into this target scale-in.
                if request.selected_engines:
                    logger.warning("[ScaleIn] Request %s already has claimed targets", request.request_id)
                    return
                engine_infos = self._select_engines_for_removal(request, srv, url_candidates=url_candidates)
                if not engine_infos:
                    if request.num_replicas > 0:
                        request.update_status(ScaleInStatus.COMPLETED)
                        logger.info(
                            f"[ScaleIn] No-op: already at or below target replicas (target={request.num_replicas})"
                        )
                        return
                    request.update_status(ScaleInStatus.FAILED, "No engines selected for removal")
                    return

                request.selected_engines = [
                    f"group_{group.rank_offset}_engine_{node0_idx}" for group, node0_idx in engine_infos
                ]
                logger.info(f"[ScaleIn] Selected {len(engine_infos)} engines for removal: {request.selected_engines}")

                if request.dry_run:
                    request.update_status(ScaleInStatus.COMPLETED)
                    logger.info("[ScaleIn] Dry-run complete, no engines removed")
                    return

                selected_groups = {id(group): group for group, _ in engine_infos}
                if any(
                    group.lifecycle_status not in (EngineGroupLifecycle.ACTIVE, EngineGroupLifecycle.DRAINING)
                    for group in selected_groups.values()
                ):
                    request.update_status(ScaleInStatus.FAILED, "Selected engine group is already being removed")
                    return
                for group in selected_groups.values():
                    group.lifecycle_status = EngineGroupLifecycle.DRAINING

            # Publish DRAINING before waiting. Existing transfers may finish,
            # but a new fully-async lease cannot enter while removal is pending.
            wait_start = time.monotonic()
            while self._is_weight_updating:
                elapsed = time.monotonic() - wait_start
                if elapsed >= request.timeout_secs:
                    request.update_status(
                        ScaleInStatus.FAILED,
                        f"Timed out waiting {request.timeout_secs}s for the weight-update fence",
                    )
                    logger.warning("[ScaleIn] Timed out waiting for weight update; aborting scale-in")
                    return
                await asyncio.sleep(min(1.0, request.timeout_secs - elapsed))

            drain_timeout = self.args.scale_in_drain_timeout
            shutdown_timeout = self.args.scale_in_shutdown_timeout

            request.update_status(ScaleInStatus.DRAINING)
            removed, failed = await self._remove_live_engines(
                srv,
                engine_infos,
                drain_timeout=drain_timeout,
                shutdown_timeout=shutdown_timeout,
                force=request.force,
            )

            request.update_status(ScaleInStatus.REMOVING)
            request.removed_engines = removed
            request.failed_engines = failed
            completed_eviction_groups = {
                id(group)
                for group, node0_idx in engine_infos
                if group.eviction_requested and f"group_{group.rank_offset}_engine_{node0_idx}" in removed
            }

            if failed:
                failure_prefix = "Scale-in partially failed" if removed else "Scale-in failed"
                request.update_status(
                    ScaleInStatus.FAILED,
                    f"{failure_prefix}: {len(failed)} engines could not be removed",
                )
            else:
                request.update_status(ScaleInStatus.COMPLETED)
                logger.info(
                    f"[ScaleIn] ✅ Scale-in completed: removed {len(removed)} engines, "
                    f"remaining groups: {len(srv.engine_groups)}"
                )

        except Exception as e:
            request.update_status(ScaleInStatus.FAILED, f"Scale-in failed: {e}")
            logger.exception(f"[ScaleIn] Unhandled error in scale-in for request {request.request_id}")
        finally:
            with self._engine_lifecycle_lock:
                for group in selected_groups.values():
                    if id(group) in completed_eviction_groups:
                        group.eviction_requested = False
                    if not group.eviction_requested and group.lifecycle_status is EngineGroupLifecycle.DRAINING:
                        group.lifecycle_status = EngineGroupLifecycle.ACTIVE

    async def _resolve_scale_in_url_candidates(self, request: ScaleInRequest, srv) -> list:
        """Resolve URL targets without holding the lifecycle lock."""
        target_urls = {self._normalize_engine_addr(url) for url in request.engine_urls}
        with self._engine_lifecycle_lock:
            snapshots = [
                (group, node0_idx, engine)
                for group in srv.engine_groups
                if group.is_scaled_out
                and group.lifecycle_status in (EngineGroupLifecycle.ACTIVE, EngineGroupLifecycle.DRAINING)
                for node0_idx, engine in enumerate(group.engines)
                if engine is not None
            ]

        async def _resolve(group, node0_idx, engine):
            try:
                url = await asyncio.wait_for(engine.get_url.remote(), timeout=5)
                if url and self._normalize_engine_addr(url) in target_urls:
                    return group, node0_idx, engine
            except Exception as e:
                logger.warning(f"Failed to get URL for engine group_{group.rank_offset}_engine_{node0_idx}: {e}")
            return None

        results = await asyncio.gather(*[_resolve(*snapshot) for snapshot in snapshots])
        return [result for result in results if result is not None]

    def _select_engines_for_removal(self, request: ScaleInRequest, srv, *, url_candidates: list | None = None) -> list:
        """Select engines eligible for removal during scale-in.

        Only engines belonging to groups that were added via scale-out
        (``is_scaled_out=True``) are candidates.  Initial groups are never
        touched, regardless of how ``num_replicas`` / ``engine_urls`` are
        specified.
        """
        # Collect one coherent snapshot.  A DRAINING group can be a SIGTERM
        # intent claimed after this request was inserted; prefer it so a
        # target-based scale-in does not remove a second elastic engine.
        with self._engine_lifecycle_lock:
            engine_snapshots = []
            for group in srv.engine_groups:
                if not group.is_scaled_out or group.lifecycle_status not in (
                    EngineGroupLifecycle.ACTIVE,
                    EngineGroupLifecycle.DRAINING,
                ):
                    continue
                for node0_idx, engine in enumerate(group.engines):
                    if engine is not None:
                        engine_snapshots.append((group, node0_idx, engine))
            current_total = sum(1 for group in srv.engine_groups for engine in group.engines if engine is not None)

        if request.num_replicas > 0:
            # Count ALL live engines (initial + scaled-out) to decide how many
            # to remove so the cluster reaches the target size.
            num_to_remove = current_total - request.num_replicas
            if num_to_remove <= 0:
                return []
            draining = [item for item in engine_snapshots if item[0].lifecycle_status is EngineGroupLifecycle.DRAINING]
            active = [item for item in engine_snapshots if item[0].lifecycle_status is EngineGroupLifecycle.ACTIVE]
            # Adopt SIGTERM intents first, then remove the most recently added
            # ACTIVE engines only for the remaining target delta.
            engine_snapshots = draining[:num_to_remove]
            remaining = num_to_remove - len(engine_snapshots)
            if remaining > 0:
                engine_snapshots.extend(active[-remaining:])
        elif request.engine_urls:
            # URL probes happen outside the lifecycle lock. Revalidate actor
            # identity against the current topology before claiming removal.
            resolved_by_slot = {(id(group), node0_idx): engine for group, node0_idx, engine in (url_candidates or [])}
            engine_snapshots = [
                (group, node0_idx, engine)
                for group, node0_idx, engine in engine_snapshots
                if resolved_by_slot.get((id(group), node0_idx)) is engine
            ]

        return [(group, node0_idx) for group, node0_idx, _ in engine_snapshots]

    async def _remove_live_engines(
        self,
        srv,
        engine_infos: list,
        *,
        drain_timeout: float,
        shutdown_timeout: float,
        force: bool,
    ) -> tuple[list[str], list[str]]:
        """Remove live actors in Router -> drain -> DCS -> shutdown -> PG
        order."""
        unregistered_engine_infos, router_failed = await self._drain_engines(
            engine_infos,
            timeout=drain_timeout,
            force=force,
        )

        removal_targets = [
            (
                group,
                node0_idx,
                f"group_{group.rank_offset}_engine_{node0_idx}",
                self._get_live_engine_actors(group, node0_idx),
            )
            for group, node0_idx in unregistered_engine_infos
        ]

        async def _unregister_dcs(group, node0_idx, engine_id, live_actors):
            if not group.uses_elastic_registry_cleanup():
                await self._unregister_engine_dcs(engine_id, live_actors)
                return
            slot = node0_idx * group.nodes_per_engine
            record = group.engine_init_records.get(slot)
            if record is None or not record.router_removed:
                raise RuntimeError(f"Missing Router removal confirmation for {engine_id}")
            if record.dcs_cleanup_pending and not await asyncio.to_thread(group.unregister_elastic_dcs, slot, record):
                raise RuntimeError(f"DCS did not confirm removal of {engine_id}")

        dcs_results = await asyncio.gather(
            *[_unregister_dcs(*target) for target in removal_targets],
            return_exceptions=True,
        )
        removed = []
        failed = list(router_failed)
        shutdown_targets = []
        for target, result in zip(removal_targets, dcs_results):
            group, _, engine_id, _ = target
            if isinstance(result, BaseException):
                logger.warning(f"[ScaleIn] Failed to unregister DCS for engine {engine_id}: {result}")
                if group.uses_elastic_registry_cleanup():
                    # Retain the fence and let the existing eviction loop retry the drain.
                    with self._engine_lifecycle_lock:
                        group.eviction_requested = True
                    failed.append(engine_id)
                    continue
            shutdown_targets.append(target)

        await asyncio.gather(
            *[
                self._shutdown_engine_actors(group, engine_id, live_actors, shutdown_timeout)
                for group, _, engine_id, live_actors in shutdown_targets
            ]
        )
        for _, _, engine_id, _ in shutdown_targets:
            removed.append(engine_id)
            logger.info(f"[ScaleIn] Removed engine {engine_id}")

        self._cleanup_engine_groups(srv)
        return removed, failed

    async def _drain_engines(self, engine_infos: list, timeout: float, force: bool) -> tuple[list, list[str]]:
        """Remove all engines from the router, then wait once for the drain
        period.

        Previous implementation waited ``timeout`` seconds per engine (serial),
        causing total drain time of ``N * timeout``. Now we remove all engines
        from routing concurrently and then do a single ``asyncio.sleep(timeout)``
        so total drain time is always just ``timeout`` regardless of engine count.

        Returns the engine infos confirmed absent from the router and the IDs
        of engines that must remain alive.
        """

        # Step 1: Stop routing new requests to all target engines.
        async def _mark_one_engine(group, node0_idx):
            engine = group.engines[node0_idx]
            engine_id = f"group_{group.rank_offset}_engine_{node0_idx}"
            slot = node0_idx * group.nodes_per_engine
            record = group.engine_init_records.get(slot)
            tracked = group.uses_elastic_registry_cleanup()
            if engine is None:
                if tracked and (record is None or record.router_cleanup is None):
                    raise RuntimeError(f"Missing registration for {engine_id}")
                if record is not None and (tracked or record.cleanup_pending) and not record.router_removed:
                    router_removed, _ = await asyncio.to_thread(group.cleanup_dead_elastic_registrations, slot)
                    if not router_removed:
                        raise RuntimeError(f"Dead engine Router cleanup is incomplete for {engine_id}")
                    record.router_removed = True
                return

            if tracked:
                if (
                    record is None
                    or record.router_cleanup is None
                    or record.router_cleanup.actor_id != engine._actor_id.hex()
                ):
                    raise RuntimeError(f"Missing registration for {engine_id}")
                if record.router_removed:
                    return

            router_removal_timeout = max(5.0, min(timeout, 30.0))
            removed = await asyncio.wait_for(
                engine.unregister_from_router.remote(
                    wait_for_removal=True,
                    timeout=router_removal_timeout,
                ),
                timeout=router_removal_timeout + 5.0,
            )
            if not removed:
                raise RuntimeError(f"Router did not remove engine {engine_id}")
            if tracked:
                record.router_removed = True
            logger.info(f"[ScaleIn] Removed engine {engine_id} from router")

            for monitor in self._health_monitors:
                if monitor._engine_group is group:
                    monitor.mark_intentionally_removed(node0_idx)

        # Stop routing to all engines concurrently. Only engines with confirmed
        # removal are safe to drain and shut down.
        removal_results = await asyncio.gather(
            *[_mark_one_engine(g, idx) for g, idx in engine_infos],
            return_exceptions=True,
        )
        unregistered_engine_infos = []
        failed_engine_ids = []
        for (group, node0_idx), result in zip(engine_infos, removal_results):
            if isinstance(result, BaseException):
                engine_id = f"group_{group.rank_offset}_engine_{node0_idx}"
                failure_detail = str(result) or type(result).__name__
                logger.warning(
                    f"[ScaleIn] Keeping engine {engine_id} alive because router removal failed: {failure_detail}"
                )
                failed_engine_ids.append(engine_id)
            else:
                unregistered_engine_infos.append((group, node0_idx))

        # Step 2: Single drain wait for engines that are safe to remove.
        drain_time = timeout if not force else 0
        if drain_time > 0 and unregistered_engine_infos:
            engine_ids = [f"group_{g.rank_offset}_engine_{idx}" for g, idx in unregistered_engine_infos]
            logger.info(
                f"[ScaleIn] Draining {len(unregistered_engine_infos)} engines "
                f"for {drain_time}s (force={force}): {engine_ids}"
            )
            await asyncio.sleep(drain_time)

        return unregistered_engine_infos, failed_engine_ids

    @staticmethod
    def _get_live_engine_actors(group, node0_idx: int) -> list[tuple[int, object]]:
        nodes_per_engine = group.nodes_per_engine
        indices = range(node0_idx * nodes_per_engine, (node0_idx + 1) * nodes_per_engine)
        return [
            (i, group.all_engines[i])
            for i in indices
            if i < len(group.all_engines) and group.all_engines[i] is not None
        ]

    @staticmethod
    async def _unregister_engine_dcs(engine_id: str, live_actors: list[tuple[int, object]]) -> None:
        async def _unregister_dcs(engine):
            return await asyncio.wait_for(engine.unregister_dcs.remote(), timeout=10)

        dcs_results = await asyncio.gather(
            *[_unregister_dcs(engine) for _, engine in live_actors],
            return_exceptions=True,
        )
        dcs_failures = [
            (i, result) for (i, _), result in zip(live_actors, dcs_results) if isinstance(result, BaseException)
        ]
        if dcs_failures:
            failed_indices = ", ".join(str(i) for i, _ in dcs_failures)
            raise RuntimeError(f"Failed to unregister DCS for engine {engine_id}[{failed_indices}]")

    async def _shutdown_engine_actors(
        self,
        group,
        engine_id: str,
        live_actors: list[tuple[int, object]],
        shutdown_timeout: float,
    ) -> None:
        async def _shutdown(engine):
            return await asyncio.wait_for(engine.shutdown.remote(), timeout=shutdown_timeout)

        shutdown_results = await asyncio.gather(
            *[_shutdown(engine) for _, engine in live_actors],
            return_exceptions=True,
        )
        failures = [
            (i, result) for (i, _), result in zip(live_actors, shutdown_results) if isinstance(result, BaseException)
        ]
        if failures:
            raise RuntimeError(f"Engine {engine_id} resource release is unconfirmed: {failures}")

        with self._engine_lifecycle_lock:
            for i, _ in live_actors:
                group.all_engines[i] = None

    async def _remove_engine(self, group, node0_idx: int, shutdown_timeout: float) -> None:
        engine_id = f"group_{group.rank_offset}_engine_{node0_idx}"
        live_actors = self._get_live_engine_actors(group, node0_idx)
        try:
            await self._unregister_engine_dcs(engine_id, live_actors)
        except Exception as e:
            logger.warning(f"[ScaleIn] Failed to unregister DCS for engine {engine_id}: {e}")
        await self._shutdown_engine_actors(group, engine_id, live_actors, shutdown_timeout)

    def _cleanup_engine_groups(self, srv) -> None:
        with self._engine_lifecycle_lock:
            groups_to_remove = [
                group
                for group in srv.engine_groups
                if group.lifecycle_status in (EngineGroupLifecycle.ACTIVE, EngineGroupLifecycle.DRAINING)
                and all(engine is None for engine in group.all_engines)
                and not any(record.cleanup_pending for record in group.engine_init_records.values())
            ]
            monitors_to_remove = [
                monitor
                for monitor in self._health_monitors
                if any(monitor._engine_group is group for group in groups_to_remove)
            ]
            for group in groups_to_remove:
                group.lifecycle_status = EngineGroupLifecycle.REMOVING
                srv.engine_groups.remove(group)
            for monitor in monitors_to_remove:
                self._health_monitors.remove(monitor)

        for monitor in monitors_to_remove:
            monitor.stop()

        for group in groups_to_remove:
            if group.pg is not None:
                try:
                    self._remove_rollout_pg(group.pg[0])
                except Exception as e:
                    logger.warning(f"[ScaleIn] Failed to remove placement group: {e}")
            with self._engine_lifecycle_lock:
                group.lifecycle_status = EngineGroupLifecycle.REMOVED

        if groups_to_remove:
            logger.info(f"[ScaleIn] Cleaned up {len(groups_to_remove)} empty engine groups")

    @ray.method(concurrency_group="scale_in")
    def get_scale_in_status(self, request_id: str) -> Optional[dict]:
        request = self._scale_in_requests.get(request_id)
        return request.to_dict() if request else None

    @ray.method(concurrency_group="scale_in")
    def list_all_scale_in_requests(
        self, model_name: Optional[str] = None, status_filter: Optional[str] = None
    ) -> list[dict]:
        """List all scale-in requests with optional filtering.

        Args:
            model_name: Filter by target model name (e.g., "actor", "reward").
                       None returns requests for all models.
            status_filter: Filter by status (e.g., "PENDING", "DRAINING", "REMOVING", "COMPLETED", "FAILED").
                          None returns requests in all states.
                          Must be a valid ScaleInStatus value.

        Returns:
            list[dict]: Requests (sorted by created_at descending), each is a
                       ScaleInRequest.to_dict(). Empty list [] if none match.

        Raises:
            ValueError: If status_filter is not a valid ScaleInStatus value.

        Examples:
            # All requests
            requests = ray.get(
                rollout_manager.list_all_scale_in_requests.remote()
            )

            # All PENDING requests
            pending = ray.get(
                rollout_manager.list_all_scale_in_requests.remote(
                    status_filter="PENDING"
                )
            )

            # All COMPLETED requests for the 'actor' model
            actor_completed = ray.get(
                rollout_manager.list_all_scale_in_requests.remote(
                    model_name="actor",
                    status_filter="COMPLETED"
                )
            )
        """
        requests = list(self._scale_in_requests.values())

        # Filter by model_name
        if model_name is not None:
            requests = [r for r in requests if r.model_name == model_name]

        # Filter by status
        if status_filter is not None:
            try:
                status = ScaleInStatus(status_filter)
                requests = [r for r in requests if r.status == status]
            except ValueError:
                raise ValueError(
                    f"Invalid status: '{status_filter}'. Must be one of: {', '.join([s.value for s in ScaleInStatus])}"
                )

        # Sort by created_at descending (newest first)
        requests.sort(key=lambda r: r.created_at, reverse=True)

        logger.info(
            f"[ListScaleInRequests] model_name={model_name}, status_filter={status_filter}, found={len(requests)} requests"
        )

        return [r.to_dict() for r in requests]

    def _start_eviction_monitor(self):
        """Start a background thread that periodically polls engines for
        SIGTERM eviction."""
        if self._eviction_monitor_thread is not None:
            return

        self._eviction_monitor_stop.clear()
        self._eviction_monitor_thread = threading.Thread(
            target=self._eviction_monitor_loop,
            name="EvictionMonitor",
            daemon=True,
        )
        self._eviction_monitor_thread.start()
        logger.info("[Eviction] Eviction monitor started (interval=%.1fs)", self._eviction_check_interval)

    def _stop_eviction_monitor(self, timeout: float | None = None):
        """Stop the eviction monitor thread."""
        if self._eviction_monitor_thread is None:
            return
        self._eviction_monitor_stop.set()
        self._eviction_monitor_thread.join(timeout=self._eviction_check_interval + 5 if timeout is None else timeout)
        if self._eviction_monitor_thread.is_alive():
            if timeout != 0:
                logger.warning("[Eviction] Eviction monitor thread did not terminate in time")
            return
        self._eviction_monitor_thread = None
        logger.info("[Eviction] Eviction monitor stopped")

    def _eviction_monitor_loop(self):
        """Background loop: poll all engines for eviction status."""
        while not self._eviction_monitor_stop.is_set():
            if self._eviction_monitor_stop.wait(timeout=self._eviction_check_interval):
                break

            try:
                self._check_and_handle_evictions()
            except Exception:
                logger.exception("[Eviction] Unhandled error in eviction monitor loop")

    def _check_and_handle_evictions(self):
        """Poll live elastic actors independently for graceful SIGTERM
        intent."""
        pending = []
        evicted_engine_infos = []
        handled = set()
        with self._engine_lifecycle_lock:
            for server_name, srv in self.servers.items():
                for group in srv.engine_groups:
                    if (
                        not group.is_scaled_out
                        or group.pg is None
                        or group.lifecycle_status not in (EngineGroupLifecycle.ACTIVE, EngineGroupLifecycle.DRAINING)
                    ):
                        continue
                    for actor_idx, engine in enumerate(group.all_engines):
                        node0_idx = actor_idx // group.nodes_per_engine
                        if group.eviction_requested and actor_idx % group.nodes_per_engine == 0:
                            record = group.engine_init_records.get(actor_idx)
                            if record is not None and (
                                (record.router_removed and record.dcs_cleanup_pending)
                                or (engine is None and record.actor_confirmed_dead)
                            ):
                                evicted_engine_infos.append((server_name, group, node0_idx))
                                handled.add((id(group), node0_idx))
                                continue
                        if engine is None:
                            continue
                        try:
                            pending.append(
                                (
                                    engine.is_evicted.remote(),
                                    server_name,
                                    group,
                                    node0_idx,
                                )
                            )
                        except Exception as e:
                            logger.debug("[Eviction] Failed to submit graceful probe: %s", e)

        refs = [item[0] for item in pending]
        ready_set = set(ray.wait(refs, num_returns=len(refs), timeout=5)[0]) if refs else set()
        for ref, server_name, group, node0_idx in pending:
            if ref not in ready_set or (id(group), node0_idx) in handled:
                continue
            try:
                if ray.get(ref):
                    handled.add((id(group), node0_idx))
                    evicted_engine_infos.append((server_name, group, node0_idx))
            except Exception as e:
                # Hard actor failure belongs to the fault-recovery follow-up,
                # not this graceful-eviction path.
                logger.debug("[Eviction] Graceful probe failed: %s", e)

        if evicted_engine_infos:
            self._handle_evictions(evicted_engine_infos)

    def _handle_evictions(self, eviction_infos: list[tuple[str, EngineGroup, int]]) -> None:
        """Fence a ready eviction batch before performing one live removal."""
        claimed = []
        with self._engine_lifecycle_lock:
            self._require_unmanaged_engine_pool()
            for srv_name, group, node0_idx in eviction_infos:
                srv = self.servers.get(srv_name)
                if (
                    srv is None
                    or group not in srv.engine_groups
                    or group.lifecycle_status not in (EngineGroupLifecycle.ACTIVE, EngineGroupLifecycle.DRAINING)
                    or not group.is_scaled_out
                    or group.pg is None
                    or node0_idx >= len(group.engines)
                ):
                    continue
                if group.engines[node0_idx] is None:
                    record = group.engine_init_records.get(node0_idx * group.nodes_per_engine)
                    if not (
                        group.eviction_requested
                        and record is not None
                        and (record.actor_confirmed_dead or record.router_removed)
                    ):
                        continue
                group.eviction_requested = True
                group.lifecycle_status = EngineGroupLifecycle.DRAINING
                claimed.append((srv_name, srv, group, node0_idx))

            if not claimed:
                return

            # Signal-first fence: every ready intent is DRAINING before any
            # owner wait or cleanup.  An explicit scale-in remains the sole
            # removal owner and adopts matching DRAINING engines.
            active = self._find_active_scale_request()
            if active is not None and active["type"] == "scale_in":
                engine_ids = [f"group_{group.rank_offset}_engine_{idx}" for _, _, group, idx in claimed]
                logger.info(
                    "[Eviction] Scale-in request %s will adopt pending evictions %s (%s)",
                    active["request_id"],
                    engine_ids,
                    active["status"],
                )
                return
            if active is not None and active["type"] not in ("scale_out", "graceful_eviction"):
                return

        engine_ids = [f"group_{group.rank_offset}_engine_{idx}" for _, _, group, idx in claimed]
        logger.info("[Eviction] Gracefully removing engines %s", engine_ids)
        try:
            wait_timeout = self.args.scale_in_drain_timeout + 60.0
            deadline = time.monotonic() + wait_timeout
            while self._is_weight_updating:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning("[Eviction] Timed out waiting for the weight-update fence for %s", engine_ids)
                    return
                time.sleep(min(1.0, remaining))

            batches: dict[str, tuple[RolloutServer, list[tuple[EngineGroup, int]]]] = {}
            for srv_name, srv, group, node0_idx in claimed:
                if srv_name not in batches:
                    batches[srv_name] = (srv, [])
                batches[srv_name][1].append((group, node0_idx))

            async def _remove_batches():
                batch_items = list(batches.items())
                results = await asyncio.gather(
                    *[
                        self._remove_live_engines(
                            srv,
                            infos,
                            drain_timeout=self.args.scale_in_drain_timeout,
                            shutdown_timeout=self.args.scale_in_shutdown_timeout,
                            force=False,
                        )
                        for _, (srv, infos) in batch_items
                    ],
                    return_exceptions=True,
                )
                return [(srv_name, result) for (srv_name, _), result in zip(batch_items, results)]

            batch_results = asyncio.run(_remove_batches())
        except Exception:
            logger.exception("[Eviction] Graceful removal failed for %s", engine_ids)
            return

        removed_by_server = {}
        for srv_name, result in batch_results:
            if isinstance(result, BaseException):
                logger.warning("[Eviction] Graceful removal batch failed for %s: %s", srv_name, result)
                removed_by_server[srv_name] = set()
            else:
                removed, _ = result
                removed_by_server[srv_name] = set(removed)

        claimed_by_group: dict[int, tuple[EngineGroup, list[tuple[str, str]]]] = {}
        for srv_name, _, group, node0_idx in claimed:
            engine_id = f"group_{group.rank_offset}_engine_{node0_idx}"
            claimed_by_group.setdefault(id(group), (group, []))[1].append((srv_name, engine_id))

        with self._engine_lifecycle_lock:
            # Restore a surviving group only when every eviction claimed for
            # that group completed. Any timeout/failure remains fail-closed.
            for group, group_claims in claimed_by_group.values():
                completed = all(
                    engine_id in removed_by_server.get(srv_name, set()) for srv_name, engine_id in group_claims
                )
                if completed:
                    group.eviction_requested = False
                if completed and group.lifecycle_status is EngineGroupLifecycle.DRAINING:
                    group.lifecycle_status = EngineGroupLifecycle.ACTIVE

        on_eviction_settled = getattr(self, "_on_eviction_settled", None)
        if on_eviction_settled is not None:
            on_eviction_settled()


class GenRMEnginePool(EnginePool):
    role = Role.GENRM
    initialize = EnginePool._initialize_auxiliary

    def dispose_engines(self) -> None:
        super().dispose_engines()
        lock = getattr(self.static_server, "genrm_engine_lock", None)
        if lock is not None:
            ray.kill(lock)
            self.static_server.genrm_engine_lock = None

    async def get_genrm_engines_and_lock(self) -> Any:
        async with self._transition:
            return await _blocking(self.static_server.get_genrm_engines_and_lock)

    def start(self, args: Any, binding: Any, options: dict[str, Any]) -> None:
        if options.get("start_sleeping"):
            args = copy.copy(args)
            args.genrm_engine_config = dict(args.genrm_engine_config or {}, enable_memory_saver=True)
        self._start_server(args, binding, options, args.genrm_num_gpus, args.genrm_num_gpus_per_engine, {})
        try:
            self.static_server.genrm_engine_lock = Lock.options(
                **with_control_plane_affinity(args, {"num_cpus": 1, "num_gpus": 0})
            ).remote()
        except BaseException:
            self.dispose_engines()
            raise


class _ScoreRejectedError(RuntimeError):
    """An HTTP rejection that leaves no work in flight."""


class TeacherEnginePool(EnginePool):
    role = Role.TEACHER
    _session = None

    async def initialize(self, args: Any, binding: Any, options: dict[str, Any]) -> None:
        await self._initialize_auxiliary(args, binding, options)
        if "teacher_to_adts_id" in options:
            self._delta_leases: dict[str, asyncio.Future] = {}
            self._delta_urls = list(await self._engine_identities())
            self._package_dir = args.opd_teacher_delta_dir
            self._teacher_ids = options["teacher_to_adts_id"]
            self._base = self._teacher_ids[self.model_id]
            self._resident = dict.fromkeys(self._delta_urls, self._base)
            self._prepared_engines = {}
            self._tp_size = options["gpus_per_replica"]
            self._timeout = args.opd_teacher_timeout_s
            self._limit = getattr(args, "opd_teacher_connector_limit", 256)
            self._worker = None
            self._wakeup = asyncio.Event()
            self._token_budget = 131072  # per endpoint; a single longer request can still run alone
            self._max_wait_s = 2.0
            self._queues: dict[str, dict[asyncio.Future, tuple[float, dict | asyncio.Future, int]]] = {}

            self._session = aiohttp.ClientSession(
                # Retire idle connections before the SGLang HTTP server closes them (5s by default).
                connector=aiohttp.TCPConnector(limit=self._limit, keepalive_timeout=2),
                timeout=aiohttp.ClientTimeout(total=self._timeout),
            )
            if not self.start_sleeping:
                try:
                    await self._restore_replicas()
                except BaseException:
                    await self._session.close()
                    raise

    async def _engine_identities(self) -> dict[str, tuple[str, ...]]:
        (group,) = self.static_server.engine_groups
        return {
            url + "/generate": tuple(
                engine._actor_id.hex() for engine in group.all_engines[head : head + group.nodes_per_engine]
            )
            for head, url, ready in self.static_server.replica_endpoints()
            if ready
        }

    async def admit_request(
        self,
        model: str | None = None,
        route_key: str | None = None,
        replica_cursor: int | None = None,
        target: str | None = None,
    ) -> tuple[str, str, bool, str]:
        if self._session is None:
            return await super().admit_request(model, route_key, replica_cursor, target)
        teacher = model or route_key or self.model_id
        if self._closing or not self.memory_ready or self.ledger.fences:
            raise RoutingError("unavailable", "Teacher is not accepting requests", status_code=503, model_id=teacher)
        released = asyncio.get_running_loop().create_future()
        try:
            url = await self.reserve(teacher, released)
            if self._closing or self.ledger.fences or (target is not None and target != url):
                raise RoutingError(
                    "unavailable", "Teacher is not accepting requests", status_code=503, model_id=teacher
                )
            permit = self.ledger.admit()
            self._delta_leases[permit] = released
            return url, teacher, False, permit
        except BaseException:
            released.set_result(None)
            raise

    async def complete_request(self, permit: str) -> None:
        await super().complete_request(permit)
        if self._session is not None and (released := self._delta_leases.pop(permit, None)) is not None:
            released.set_result(None)

    async def score(self, teacher: str, payload: dict, *, token_count: int | None = None) -> dict:
        length = len(payload["input_ids"]) if token_count is None else token_count
        return await self._enqueue(teacher, payload, length)

    async def reserve(self, teacher: str, released: asyncio.Future) -> str:
        # Gateway requests own a replica until their external HTTP exchange settles.
        return await self._enqueue(teacher, released, 1)

    async def _enqueue(self, teacher, payload, length):
        if self.state is LifecycleState.DEAD:
            raise RuntimeError("Shared Teacher failed")
        if self._closing or not self.memory_ready or self.ledger.fences:
            raise RuntimeError("Shared Teacher is draining or offloaded")
        teacher = self._teacher_ids[teacher]

        reply = asyncio.get_running_loop().create_future()
        self._queues.setdefault(teacher, {})[reply] = time.monotonic(), payload, length
        self._wakeup.set()
        if self._worker is None:
            self._worker = asyncio.create_task(self._run_batches())
        try:
            return await reply
        except asyncio.CancelledError:
            # A queued request can be removed; a dispatched request must still drain.
            queue = self._queues.get(teacher)
            if queue is not None and reply in queue:
                del queue[reply]
                if not queue:
                    del self._queues[teacher]
            raise

    async def _send_command(self, url: str, operation: str, teacher: str) -> None:
        from relax.backends.sglang.adts import control_payload

        endpoint = url.removesuffix("/generate")
        target = self._package_dir if operation == "prepare" else teacher
        payload = control_payload(operation, target, self._tp_size, weight_version=teacher)
        async with self._session.post(endpoint + "/update_weights_from_tensor", json=payload) as response:
            response.raise_for_status()
            result = await response.json()
        if not result["success"]:
            raise RuntimeError(f"Teacher {operation} failed at {url}: {result.get('message')}")

        async with self._session.get(endpoint + "/get_weight_version") as response:
            response.raise_for_status()
            info = await response.json()
        if info.get("weight_version") != teacher:
            raise RuntimeError(f"Expected Teacher {teacher} at {url}, got {info.get('weight_version')}")

    async def _restore_replicas(self) -> None:
        self.ledger.fences.add("teacher_restore")
        identities = await self._engine_identities()

        async def restore(url):
            teacher = self._resident[url]
            if identities[url] == self._prepared_engines.get(url):
                await self._send_command(url, "restore", teacher)
            else:
                # A new actor starts from the base checkpoint and must prepare its own rank-local packages.
                await self._send_command(url, "prepare", self._base)
                if teacher != self._base:
                    await self._send_command(url, "switch", teacher)

        results = await asyncio.gather(*(restore(url) for url in self._delta_urls), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        self._prepared_engines = identities
        self.ledger.fences.discard("teacher_restore")

    async def _generate(self, url: str, payload: dict) -> dict:
        async with self._session.post(url, **aiohttp_json_post_kwargs(payload)) as response:
            if 400 <= response.status < 500 and response.status != 408:
                body = await response.text()
                raise _ScoreRejectedError(
                    f"Teacher score rejected at {url}: status={response.status}, body={body[:512]}"
                )
            response.raise_for_status()
            return await response.json()

    def _split_queue(self, queue, loads):
        """Place FIFO requests on the least-loaded eligible replica, returning
        the unplaced token count."""
        batches = {url: {} for url in loads}
        remaining = sum(length for _, _, length in queue.values())
        for reply, (_, payload, length) in queue.items():
            url = min(loads, key=loads.__getitem__, default=None)
            # A single oversized request can run alone. If it won't fit here, it won't fit on any peer.
            if url is None or (loads[url] and loads[url] + length > self._token_budget):
                break
            batches[url][reply] = payload, length
            loads[url] += length
            remaining -= length
        return batches, remaining

    def _plan_batches(self, serving, in_flight):
        idle = [url for url in self._delta_urls if url not in serving]
        counts = Counter(serving.values())
        drain = None
        if len(self._queues.keys() - counts.keys()) > len(idle):
            # An uncovered route needs an occupied engine to drain. Prefer a spare or the lightest one.
            spare = [url for url, t in serving.items() if t not in self._queues or counts[t] > 1]
            drain = min(spare or serving, key=in_flight.__getitem__, default=None)

        def split(teacher):
            loads = {url: in_flight[url] for url, t in serving.items() if t == teacher and url != drain}
            return self._split_queue(self._queues[teacher], loads)

        plans = {teacher: split(teacher) for teacher in self._queues}
        queued_at = {t: next(iter(queue.values()))[0] for t, queue in self._queues.items()}
        assigned = Counter()
        now = time.monotonic()
        while idle:
            residents = {self._resident[url] for url in idle}
            waiting = [
                t
                for t, q in self._queues.items()
                if len(q) > assigned[t] and (not counts[t] or plans[t][1] or t in residents)
            ]
            if not waiting:
                break
            unserved = [t for t in waiting if not counts[t]]
            if unserved:
                overdue = [t for t in unserved if now - queued_at[t] >= self._max_wait_s]
                resident = [t for t in unserved if t in residents]
                teacher = min(overdue or resident or unserved, key=queued_at.__getitem__)
            else:
                teacher = max(waiting, key=lambda t: (plans[t][1] / (counts[t] + 1), -queued_at[t]))

            matching = [url for url in idle if self._resident[url] == teacher]
            unused = [url for url in idle if self._resident[url] not in waiting]
            copies = Counter(self._resident[url] for url in idle)
            spare = [url for url in idle if self._resident[url] not in unserved or copies[self._resident[url]] > 1]
            url = (matching or unused or spare or idle)[0]
            idle.remove(url)
            serving[url] = teacher
            counts[teacher] += 1
            assigned[teacher] += 1
            # Rebalance only this route's unsent work when it gains a replica.
            plans[teacher] = split(teacher)
        return plans

    async def _run_batches(self) -> None:
        scoring: dict[asyncio.Future, tuple[str, asyncio.Future, int]] = {}
        switching: dict[asyncio.Task, tuple[str, str, dict]] = {}
        try:
            while self._queues or scoring or switching:
                self._wakeup.clear()
                self._finish_completed(scoring, switching)
                self._dispatch_queued(scoring, switching)
                if scoring or switching:
                    await self._wakeup.wait()
        except BaseException as exc:
            await self._fail_pending(exc, scoring, switching)
        finally:
            self._worker = None

    def _finish_completed(self, scoring: dict, switching: dict) -> None:
        for task in tuple(scoring):
            if not task.done():
                continue
            # Keep the reply registered until success so a lost connection fails its caller too.
            _, reply, _ = scoring[task]
            try:
                result = task.result()
            except _ScoreRejectedError as exc:
                if not reply.done():
                    reply.set_exception(exc)
            else:
                if not reply.done():
                    reply.set_result(result)
            del scoring[task]

        for task in tuple(switching):
            if not task.done():
                continue
            task.result()
            url, teacher, batch = switching.pop(task)
            self._resident[url] = teacher
            self._dispatch_scores(url, batch, scoring)

    def _dispatch_queued(self, scoring: dict, switching: dict) -> None:
        if not self._queues:
            return
        in_flight = Counter()
        for url, _, length in scoring.values():
            in_flight[url] += length
        serving = {url: self._resident[url] for url in in_flight}
        pending = {}
        for url, teacher, batch in switching.values():
            serving[url] = teacher
            pending[url] = batch
            in_flight[url] = sum(length for reply, (_, length) in batch.items() if not reply.done())

        for teacher, (batches, _) in self._plan_batches(serving, in_flight).items():
            queue = self._queues[teacher]
            for url, batch in batches.items():
                if not batch:
                    continue
                for reply in batch:
                    del queue[reply]
                if url in pending:
                    pending[url].update(batch)
                elif self._resident[url] == teacher:
                    self._dispatch_scores(url, batch, scoring)
                else:
                    task = self._start_engine_task(self._send_command(url, "switch", teacher))
                    switching[task] = (url, teacher, batch)
            if not queue:
                del self._queues[teacher]

    def _dispatch_scores(self, url: str, batch: dict, scoring: dict) -> None:
        for reply, (payload, length) in batch.items():
            if reply.done():
                continue
            if isinstance(payload, asyncio.Future):
                reply.set_result(url.removesuffix("/generate"))
                task = payload
                task.add_done_callback(lambda _: self._wakeup.set())
            else:
                task = self._start_engine_task(self._generate(url, payload))
            scoring[task] = (url, reply, length)

    def _start_engine_task(self, coro: Coroutine) -> asyncio.Task:
        task = asyncio.create_task(coro)
        task.add_done_callback(lambda _: self._wakeup.set())
        return task

    async def _fail_pending(self, exc: BaseException, scoring: dict, switching: dict) -> None:
        self.state = LifecycleState.DEAD
        replies = [reply for _, reply, _ in scoring.values()]
        replies.extend(reply for _, _, batch in switching.values() for reply in batch)
        replies.extend(reply for queue in self._queues.values() for reply in queue)
        for reply in replies:
            if not reply.done():
                reply.set_exception(exc)
        self._queues.clear()
        await asyncio.gather(*scoring, *switching, return_exceptions=True)
        logger.exception("Shared Teacher failed; rebuild the physical engine before reusing it")

    async def _drain_delta(self) -> None:
        self.ledger.fences.add("memory")
        await self.ledger.drain("memory", timeout=120)
        for permit in self._delta_leases.keys() - self.ledger.permits:
            self._delta_leases.pop(permit).set_result(None)
        if self._worker is not None:
            await asyncio.shield(self._worker)
        if self.state is LifecycleState.DEAD:
            raise RuntimeError("Shared Teacher failed while draining")

    async def _pool_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if self._session is not None and method == "onload" and self.state is LifecycleState.DEAD:
            raise RuntimeError("Shared Teacher failed")
        if self._session is not None and method == "offload":
            await self._drain_delta()
        result = await super()._pool_call(method, *args, **kwargs)
        if self._session is not None and method == "onload":
            await self._restore_replicas()
        return result

    async def _dispose(self) -> None:
        try:
            if self._session is not None:
                for released in self._delta_leases.values():
                    released.set_exception(RuntimeError("Shared Teacher shutting down with an active request"))
                self._delta_leases.clear()
                if self._worker is not None:
                    await self._worker
                await self._session.close()
        finally:
            await super()._dispose()

    def start(self, args: Any, binding: Any, options: dict[str, Any]) -> None:
        from relax.engine.inference.phase_plans import PHASE_GENERATE
        from relax.utils.opd.opd_utils import build_teacher_engine_args, build_teacher_overrides

        phase = options.get("phase", "resident")
        shared = phase != "resident"
        if options.get("start_sleeping"):
            args = copy.copy(args)
            args.teacher_sglang_enable_memory_saver = True
            if shared and phase != PHASE_GENERATE:
                args.rollout_num_gpus = 0
                args._requires_weights_cpu_backup = True
        tp = options["gpus_per_replica"]
        overrides = build_teacher_overrides(args, colocate_sync=shared)
        self._start_server(
            build_teacher_engine_args(args, overrides),
            binding,
            options,
            tp * options["num_replicas"],
            tp,
            overrides,
        )


@ray.remote(
    concurrency_groups={
        "health_monitoring": 1,
        "scale_out": 8,
        "scale_in": 8,
        "scale_coordination": 1,
        "recover_rollout_engines": 1,
        "reload": 1,
        "lora_publication": 1,
    }
)
class RolloutManager(RolloutEnginePool, ReloadableMixin):
    """The class to run rollout and convert rollout data to training data.

    Inherits ReloadableMixin to provide hot-reload capabilities, supporting:
    - reload_module(module_name): Reload the specified module
    - get_loaded_modules(): Retrieve information about loaded modules
    """

    def get_rollout_worker(self) -> None:
        return None

    async def pool_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        result = getattr(self, method)(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result

    def __init__(self, args, pg, data_source=None):
        import sys

        self.args = args
        self.data_source = data_source
        self._dynamic_global_batch_size = None
        self._eval_judge = None
        self._eval_judge_init_lock = asyncio.Lock()
        self._eval_judge_tasks: set[asyncio.Task] = set()
        self._eval_judge_errors: list[str] = []
        self._recovery_generate_active = False
        self._tokenizer = None
        init_tracking(args, primary=False)
        self.data_system_client = attach_tq_client(
            self.args.tq_config,
            role="rollout_worker",
        )
        logger.info(f"import {self.args.rollout_function_path} as generate_rollout function.")
        logger.info(f"import {self.args.eval_function_path} as eval_generate_rollout function.")
        self.generate_rollout = load_function(self.args.rollout_function_path)
        self.eval_generate_rollout = load_function(self.args.eval_function_path)
        self.custom_reward_post_process_func = None
        if self.args.custom_reward_post_process_path is not None:
            self.custom_reward_post_process_func = load_function(self.args.custom_reward_post_process_path)
        self.custom_convert_samples_to_train_data_func = None
        if self.args.custom_convert_samples_to_train_data_path is not None:
            self.custom_convert_samples_to_train_data_func = load_function(
                self.args.custom_convert_samples_to_train_data_path
            )
        if self.args.use_agentic_rollout:
            from relax.agentic.rollout import init_agentic_resident_pipeline

            init_agentic_resident_pipeline(self.args, self.data_source, self.data_system_client)

        super().__init__()
        self.initialize_rollout_engines(args, pg, managed=False)
        sys.modules[__name__]._LOCAL_ROLLOUT_MANAGER = self

    # A slow judge may finish before reload can proceed. Keep these synchronous
    # RPCs serialized without blocking the generation/health event loop.
    @ray.method(concurrency_group="reload")
    def reload_function_by_name(self, module_name: str) -> dict[str, Any]:
        return super().reload_function_by_name(module_name)

    @ray.method(concurrency_group="reload")
    def reload_module(self, module_name: str, module_path: str | None = None) -> dict[str, Any]:
        return super().reload_module(module_name, module_path)

    @ray.method(concurrency_group="reload")
    def reload_all_functions(self) -> dict[str, Any]:
        return super().reload_all_functions()

    def _on_custom_reward_reloaded(self, module_path: str) -> None:
        """Wait for this manager's background judge to refresh as well."""
        if self._eval_judge is not None:
            ray.get(self._eval_judge.reload_custom_reward.remote(module_path))

    @ray.method(concurrency_group="lora_publication")
    def dispose(self):
        try:
            # Normal completion drains before shutdown; this also cleans up on
            # failure without waiting indefinitely for a remote judge.
            if self._eval_judge is not None:
                try:
                    ray.get(self._eval_judge.close.remote(), timeout=10)
                except Exception:
                    logger.exception("Failed to close the eval judge pool")
                finally:
                    try:
                        ray.kill(self._eval_judge)
                    except Exception:
                        logger.exception("Failed to terminate the eval judge owner")
                    self._eval_judge = None
            self.dispose_rollout_engines()
        finally:
            try:
                if self.data_system_client is not None:
                    detach_tq_client()
            finally:
                self.data_system_client = None
                stop_launched_routers()

    def reset_data_window(self, timeout: float = 30.0) -> None:
        """Discard native generation carryover after every old operation
        settles."""
        from relax.engine.rollout.sglang_rollout import reset_data_window

        if self._recovery_generate_active or self._is_weight_updating:
            raise RuntimeError("RolloutManager must be idle before resetting its data window")
        reset_data_window(timeout)

    def dispose_for_recovery(self, timeout: float = 30.0) -> None:
        """Close idle native children, raising on any unconfirmed shutdown.

        The caller owns Ray actor termination after this method returns and
        must retain the shared training placement group.
        """
        from relax.distributed.settlement import wait_all

        if self._recovery_generate_active or self._is_weight_updating:
            raise RuntimeError("RolloutManager must be idle before local recovery disposal")
        eviction_thread = self._eviction_monitor_thread
        self._stop_eviction_monitor()
        if eviction_thread is not None and eviction_thread.is_alive():
            raise RuntimeError("Rollout eviction monitor did not stop")
        for monitor in self._health_monitors:
            monitor_thread = monitor._thread
            monitor.stop()
            if monitor_thread is not None and monitor_thread.is_alive():
                raise RuntimeError("Rollout health monitor did not stop")

        engines = [
            engine
            for server in self.servers.values()
            for group in server.engine_groups
            for engine in group.all_engines
            if engine is not None
        ]
        wait_all([engine.shutdown_for_recovery.remote() for engine in engines], timeout=timeout)
        # These are multiprocessing children of this Manager, so a driver-side
        # stop_launched_routers() cannot observe them.
        for process in self._recovery_router_processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            if process.is_alive():
                raise RuntimeError(f"Owned Router process {process.pid} did not stop")
        self._recovery_router_processes.clear()

    def get_dynamic_global_batch_size(self):
        """Return the actual sample count from the last rollout step.

        Used by training side to compute correct batch_size for TQ fetch when
        use_dynamic_global_batch_size is enabled.
        """
        assert self._dynamic_global_batch_size is not None, (
            "get_dynamic_global_batch_size called before first generate()"
        )
        return self._dynamic_global_batch_size

    def get_num_rollout_per_epoch(self):
        assert self.args.rollout_global_dataset
        return ray.get(self.data_source.lengths.remote()) // self.args.rollout_batch_size

    def _try_ci_fault_injection(self):
        """Try to inject fault during generate (when health monitor is
        running)."""
        if not self._ci_fault_injection_pending:
            return

        # Only inject fault once
        self._ci_fault_injection_pending = False

        if self.server and self.server.engine_groups[0].all_engines and self.server.engine_groups[0].all_engines[0]:
            logger.info("CI Fault Injection: Simulating crash on engine 0 during generate")
            try:
                # This will cause the ray actor to exit
                self.server.engine_groups[0].all_engines[0].simulate_crash.remote()
                # Wait for health monitor to detect the crash and mark engine as None
                # health_check_interval + health_check_timeout + buffer
                wait_time = self.args.rollout_health_check_interval + self.args.rollout_health_check_timeout + 5
                logger.info(f"CI Fault Injection: Waiting {wait_time}s for health monitor to detect crash")
                time.sleep(wait_time)
            except Exception as e:
                logger.warning(f"CI Fault Injection failed: {e}")

    def _generate_batch(self, rollout_id: int) -> Any:
        try:
            return call_rollout_fn(
                self.generate_rollout,
                self.args,
                rollout_id,
                self.data_source,
                self.data_system_client,
                evaluation=False,
            )
        finally:
            self._recovery_generate_active = False

    async def generate(self, rollout_id):
        self._begin_generation()
        self.rollout_id = rollout_id
        self.health_monitoring_resume()

        if (
            self.args.ci_test
            and self.args.use_fault_tolerance
            and not getattr(self.args, "inference_recovery", False)
            and rollout_id >= 2
        ):
            self._try_ci_fault_injection()

        self._recovery_generate_active = True
        output = await asyncio.to_thread(self._generate_batch, rollout_id)
        if self.args.partial_rollout and self.args.use_dynamic_global_batch_size:
            self._dynamic_global_batch_size = len(
                {sample.index for sample_group in output.samples for sample in sample_group}
            )
        return output.partition_complete

    async def eval(self, rollout_id):
        self._begin_generation()
        self.health_monitoring_resume()

        try:
            result, pending = await asyncio.to_thread(
                call_eval_with_deferred_rewards,
                self.eval_generate_rollout,
                self.args,
                rollout_id,
                self.data_source,
                self.data_system_client,
            )
            with eval_judge_errors(getattr(self.args, "inference_recovery", False)):
                await self.submit_eval_result(rollout_id, result, pending)
        except EvalJudgeError as exc:
            # The drain can run before this submission's ObjectRef delivers the error.
            self._eval_judge_errors.append(f"rollout {rollout_id}: {exc}")
            raise

    async def submit_eval_result(self, rollout_id: int, result: Any, pending: list[DeferredReward]) -> None:
        """Record inline scores or enqueue captured judges from RL or SFT."""
        if pending:
            async with self._eval_judge_init_lock:
                if self._eval_judge is None:
                    self._eval_judge = await asyncio.to_thread(
                        lambda: EvalJudgeWorker.options(**with_control_plane_affinity(self.args)).remote(self.args)
                    )
            # Ray serializes the snapshot before returning the ObjectRef. Keep
            # result + pending together to preserve their shared Sample refs.
            ref = await asyncio.to_thread(self._eval_judge.score.remote, self.args, (result, pending))
            task = asyncio.create_task(self._finish_eval_judge(rollout_id, ref))
            self._eval_judge_tasks.add(task)
            task.add_done_callback(self._eval_judge_tasks.discard)
            logger.info(
                "Queued eval judge for rollout %s (%d pending evaluations)", rollout_id, len(self._eval_judge_tasks)
            )
            return
        self._record_eval_result(rollout_id, result)

    def _record_eval_result(self, rollout_id: int, result: Any) -> None:
        data = result.data
        self._save_debug_rollout_data(data, rollout_id=rollout_id, evaluation=True)
        args = self.args
        if args.loss_type == "sft":
            # SFT already supplies completed training steps, not RL batch IDs.
            args = copy.copy(args)
            args.wandb_always_use_train_step = False
            args.reward_key = args.eval_reward_key or args.reward_key
            args.n_samples_per_prompt = 1
        _log_eval_rollout_data(rollout_id, args, data, result.metrics)

    async def _finish_eval_judge(self, rollout_id: int, ref: Any) -> None:
        start = time.monotonic()
        try:
            result = await ref
            result.metrics = dict(result.metrics or {})
            result.metrics.update({"eval/async_judge": 1, "eval/async_judge_seconds": time.monotonic() - start})
            await asyncio.to_thread(self._record_eval_result, rollout_id, result)
        except Exception as exc:
            self._eval_judge_errors.append(f"rollout {rollout_id}: {exc}")
            logger.exception("Background eval judge failed for rollout %s", rollout_id)

    async def drain_eval_judges(
        self,
        eval_refs: list[ray.ObjectRef] | None = None,
        *,
        recovering: bool = False,
        generation_failed: bool = False,
    ) -> None:
        """Drain accepted evaluations and their judges."""
        submissions = {asyncio.ensure_future(ref) for ref in eval_refs or ()}
        generation_error = None
        try:
            while submissions or self._eval_judge_tasks:
                if getattr(self.args, "inference_recovery", False) and self._eval_judge_errors:
                    break
                done, _ = await asyncio.wait(
                    submissions | self._eval_judge_tasks,
                    timeout=0 if generation_failed and not recovering else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in done:
                    if task not in submissions:
                        task.result()
                        continue
                    submissions.remove(task)
                    error = task.exception()
                    if isinstance(error, EvalJudgeError):
                        raise error
                    if generation_error is None:
                        generation_error = error
                # Inspect all ready scores before returning a known generation failure.
                if not recovering and (generation_failed or generation_error is not None):
                    break
            if self._eval_judge_errors:
                raise EvalJudgeError("Eval judge failures: " + "; ".join(self._eval_judge_errors))
            if not recovering and generation_error is not None:
                raise generation_error
        finally:
            # Release this drain's local ObjectRef waiters. The accepted Ray calls keep running.
            for task in submissions:
                task.cancel()
            if submissions:
                await asyncio.gather(*submissions, return_exceptions=True)

    async def run_predict(self, train_step: int) -> None:
        """Periodic SFT predict pass entry point.

        Restores KV/cuda-graph when rollout offloading is enabled, then delegates
        to ``run_predict_loop`` which renders the eval set, batches calls to
        ``self.generate_predict``, and writes
        ``<args.save>/predict/predictions_step_<train_step>.jsonl``.

        Mirrors the ``eval`` method: does NOT proactively offload afterward —
        the next training step's actor↔rollout coordination drives state
        transitions, same as PPL eval.
        """
        from relax.engine.sft.predict.loop import run_predict_loop

        if self.args.offload_rollout:
            await self.onload_kv()
        await run_predict_loop(self, self.args, train_step)

    async def generate_predict(
        self,
        prompts: list[str],
        multimodal_inputs_list: list[dict | None] | None = None,
        *,
        samples: list[Sample] | None = None,
    ) -> list[str]:
        """Generate completions for ``prompts`` concurrently.

        POSTs all prompts at once in round-robin order directly to engine
        workers, bypassing the router. Predict prompts share a long fixed
        prefix (``<|vision_start|><|image_pad|><|vision_end|>...``); cache-
        aware routing would pin every request to the engine that first
        cached the prefix, defeating multi-engine throughput.

        ``multimodal_inputs_list`` is a parallel list of dicts (or ``None``)
        carrying images/videos/audio for each prompt; encoded inline and
        merged into the payload, mirroring the RL ``generate()`` path.
        """
        from relax.engine.rollout.sglang_rollout import _encode_multimodal_inputs

        self.health_monitoring_resume()

        router_base = f"http://{self.args.sglang_router_ip}:{self.args.sglang_router_port}"
        worker_urls = await get_router_worker_urls(router_base)
        if not worker_urls:
            worker_urls = [router_base]

        # Reuse the shared --eval-* sampling args (no SFT-predict-specific
        # flags). Defaults preserve the original SFT predict behaviour
        # (greedy, max_new_tokens=512) when --eval-* is not provided.
        eval_temperature = self.args.eval_temperature
        eval_max_response_len = self.args.eval_max_response_len
        eval_top_p = self.args.eval_top_p
        sampling_params = {
            "temperature": 0.0 if eval_temperature is None else eval_temperature,
            "max_new_tokens": 512 if eval_max_response_len is None else eval_max_response_len,
            "top_p": 1.0 if eval_top_p is None else eval_top_p,
        }
        if multimodal_inputs_list is None:
            multimodal_inputs_list = [None] * len(prompts)
        if samples is not None and len(samples) != len(prompts):
            raise ValueError("SFT predict samples must align with prompts")

        async def _one(idx: int, prompt: str, mm: dict | None) -> str:
            url = f"{worker_urls[idx % len(worker_urls)]}/generate"
            payload: dict[str, Any] = {"text": prompt, "sampling_params": sampling_params}
            if self.args.lora_rank > 0 and self.args.lora_adapter_mode:
                from relax.utils.megatron_peft_utils import LORA_ADAPTER_NAME

                payload["lora_path"] = LORA_ADAPTER_NAME
            if samples is not None:
                # Preserve actual generated token IDs for custom eval rewards.
                payload["return_logprob"] = True
                payload["logprob_start_len"] = -1
            if mm:
                encoded_mm, _ = await _encode_multimodal_inputs(mm)
                payload.update(encoded_mm)
            output = await post(url, payload)
            if samples is not None:
                sample = samples[idx]
                sample.response = output["text"]
                meta_info = output["meta_info"]
                token_logprobs = meta_info.get("output_token_logprobs")
                if token_logprobs is not None:
                    response_tokens = [item[1] for item in token_logprobs]
                    sample.rollout_log_probs = [item[0] for item in token_logprobs]
                else:
                    response_tokens = output["output_ids"]
                sample.tokens.extend(response_tokens)
                sample.rollout_tokens = list(sample.tokens)
                sample.response_length = len(response_tokens)
                sample.update_from_meta_info(self.args, meta_info)
                if sample.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED):
                    raise RuntimeError(f"SFT predict sample {sample.index} did not complete: {sample.status}")
            if isinstance(output, dict) and "text" in output:
                return output["text"]
            if isinstance(output, str):
                return output
            return str(output)

        tasks = [
            asyncio.create_task(_one(i, p, m))
            for i, (p, m) in enumerate(zip(prompts, multimodal_inputs_list, strict=True))
        ]
        try:
            return await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def save(self, rollout_id):
        await self.data_source.save.remote(rollout_id)

    async def load(self, rollout_id=None):
        try:
            await self.data_source.load.remote(rollout_id)
        except Exception as e:
            logger.warning(f"Failed to load data source: {e}")
            if isinstance(e, DatasetStateMismatchError) or (self.args.sampling_config or {}).get("algorithm") == "art":
                raise

    async def offload(self):
        return self._offload_local()

    async def onload(self, tags: list[str] | None = None):
        return self._onload_local(tags)

    @property
    def tokenizer(self):
        """Lazy-initialized tokenizer for debug data saving."""
        if self._tokenizer is None:
            try:
                from relax.utils.data.processing_utils import load_tokenizer

                prepare_model_maybe_update_args(self.args, completeness="metadata")
                self._tokenizer = load_tokenizer(self.args.hf_checkpoint, trust_remote_code=True)
                logger.info(f"Loaded tokenizer from {self.args.hf_checkpoint}")
            except Exception as e:
                logger.warning(f"Failed to load tokenizer: {e}")
        return self._tokenizer

    def _save_debug_rollout_data(self, data, rollout_id, evaluation: bool):
        """Save debug rollout data using shared utility function."""
        save_debug_rollout_data(self.args, data, rollout_id, evaluation, tokenizer=self.tokenizer)


def _allocate_rollout_engine_addr_and_ports_external(args, rollout_engines):
    addr_and_ports = {}
    for rank, _ in rollout_engines:
        addr = args.rollout_external_engine_addrs[rank]
        [host, port] = addr.split(":")
        addr_and_ports[rank] = dict(
            dist_init_addr=addr,
            nccl_port=None,
            host=host,
            port=int(port),
        )
    return addr_and_ports


def _allocate_rollout_engine_addr_and_ports_normal(
    *,
    args,
    rollout_engines,
    worker_type="regular",
    num_gpus_per_engine=None,
    rank_offset=0,
    base_port=15000,
):
    gpus_per_engine = num_gpus_per_engine or args.rollout_num_gpus_per_engine
    nodes_per_engine = max(1, gpus_per_engine // args.num_gpus_per_node)
    addr_and_ports: dict[int, dict] = {}

    genrm_instances = getattr(args, "_genrm_instances_resolved", None)
    if genrm_instances is None:
        genrm_instances = getattr(args, "genrm_instances", None)
    genrm_count = (
        len(genrm_instances) if genrm_instances is not None else int(bool(getattr(args, "genrm_model_path", None)))
    )
    genrm_ports = None
    if genrm_count:
        from .genrm import _GENRM_PORT_BASE, _GENRM_PORT_WINDOW_SIZE

        genrm_ports = (_GENRM_PORT_BASE, _GENRM_PORT_BASE + genrm_count * _GENRM_PORT_WINDOW_SIZE)

    node_port_cursor: dict[str, int] = {}

    def allocate_port(engine, host: str, consecutive: int = 1) -> int:
        start = node_port_cursor.get(host, base_port)
        while True:
            _, port = ray.get(
                engine._get_current_node_ip_and_free_port.remote(start_port=start, consecutive=consecutive)
            )
            # GenRM can reserve a window before it binds any of its ports.
            if genrm_ports and port < genrm_ports[1] and port + consecutive > genrm_ports[0]:
                start = genrm_ports[1]
                continue
            node_port_cursor[host] = port + consecutive
            return port

    for rank, engine in sorted(rollout_engines, key=lambda item: item[0]):
        host, _ = ray.get(engine._get_current_node_ip_and_free_port.remote())
        ports = dict(host=host, port=allocate_port(engine, host), nccl_port=allocate_port(engine, host))
        if worker_type == "prefill":
            ports["disaggregation_bootstrap_port"] = allocate_port(engine, host)

        # Only the distributed rendezvous belongs to the TP group's head.
        head_rank = rank - (rank - rank_offset) % nodes_per_engine
        if rank == head_rank:
            ports["dist_init_addr"] = f"{host}:{allocate_port(engine, host, 30 + args.sglang_dp_size)}"
        else:
            ports["dist_init_addr"] = addr_and_ports[head_rank]["dist_init_addr"]
        addr_and_ports[rank] = ports
        logger.info(f"Ports for engine {rank}: {ports}")

    return addr_and_ports, node_port_cursor


def _start_router(
    args,
    *,
    has_pd_disaggregation: bool = False,
    force_new: bool = False,
    initial_pd_workers: list[dict] | None = None,
    owned_processes: list | None = None,
) -> tuple[str | None, int | None]:
    """Start the SGLang router and return (router_ip, router_port).

    If ``args.sglang_router_ip`` is already set (e.g. by the user) and
    ``force_new`` is False, skip launching and return the existing values. When
    ``force_new`` is True (multi-model), always allocate a fresh port. Managed
    P2C startup returns ``(None, None)`` until initial workers exist.
    """
    endpoint = (args.sglang_router_ip, args.sglang_router_port)
    owns_endpoint = getattr(args, "_relax_managed_pd_router_endpoint", None) == endpoint
    if not force_new and args.sglang_router_ip is not None and not owns_endpoint:
        if initial_pd_workers is not None:
            raise ValueError("Cannot initialize static workers on an external router")
        return args.sglang_router_ip, args.sglang_router_port
    if not force_new and owns_endpoint and any(proc.is_alive() for proc in _LAUNCHED_ROUTER_PROCESSES):
        raise RuntimeError("A managed PD router is already running; reconcile it before another startup")

    if (
        getattr(args, "use_rollout_routing_replay", False)
        and not args.debug_train_only
        and not args.load_debug_rollout_data
    ):
        # The Ray worker can have a different installation from the driver.
        from relax.backends.sglang.arguments import validate_router_replay_support

        validate_router_replay_support()

    if (
        initial_pd_workers is None
        and not force_new
        and has_pd_disaggregation
        and not args.debug_train_only
        and getattr(args, "router_decode_policy", None) == "power_of_two"
    ):
        # The owner chooses and binds the endpoint after engines are ready.
        # SessionShards receive it only after the registry has been verified.
        return None, None

    # Determine the bind address (can be 0.0.0.0 / wildcard) and the connection
    # address (must be a reachable IP for engines).  When SLIME_HOST_IP is set
    # to a wildcard ("0.0.0.0" / "::") the bind is fine but the wildcard is not
    # a usable connection target, so fall back to the real local IP for the
    # cross-node connection.  For any other explicit value (including the
    # single-node default 127.0.0.1) honor it for both bind and connect so the
    # two stay consistent.
    real_local_ip = _wrap_ipv6(get_host_info()[1])
    env_overwrite_local_ip = Envs.SLIME_HOST_IP
    if env_overwrite_local_ip:
        bind_ip = _wrap_ipv6(env_overwrite_local_ip)
        is_wildcard = env_overwrite_local_ip.strip("[]") in ("0.0.0.0", "::")
        router_ip = real_local_ip if is_wildcard else bind_ip
    else:
        bind_ip = real_local_ip
        router_ip = real_local_ip

    if force_new:
        router_port = find_available_port(random.randint(3000, 4000))
    else:
        router_port = args.sglang_router_port
        if router_port is None:
            router_port = find_available_port(random.randint(3000, 4000))

    from sglang_router.launch_router import RouterArgs

    from relax.utils.http_utils import run_router

    router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)
    router_args.host = bind_ip
    router_args.port = router_port
    router_args.prometheus_port = find_available_port(random.randint(4000, 5000))
    router_args.log_level = "warn"
    router_args.request_timeout_secs = args.sglang_router_request_timeout_secs

    if hasattr(args, "sglang_router_policy") and args.sglang_router_policy:
        router_args.policy = args.sglang_router_policy

    if has_pd_disaggregation:
        router_args.pd_disaggregation = True
    if initial_pd_workers is not None:
        if not has_pd_disaggregation:
            raise ValueError("Initial PD workers require PD disaggregation")
        _validate_initial_pd_workers(initial_pd_workers)
        router_args.prefill_urls = [
            (worker["url"], worker["bootstrap_port"])
            for worker in initial_pd_workers
            if worker["worker_type"] == "prefill"
        ]
        router_args.decode_urls = [worker["url"] for worker in initial_pd_workers if worker["worker_type"] == "decode"]

    logger.info(f"Launch router with args: {router_args}")

    process = multiprocessing.Process(
        target=run_router,
        args=(router_args,),
    )
    process.daemon = True
    process.start()
    processes = _LAUNCHED_ROUTER_PROCESSES if owned_processes is None else owned_processes
    processes.append(process)
    time.sleep(3)
    assert process.is_alive()
    if initial_pd_workers is not None and not force_new:
        args._relax_managed_pd_router_endpoint = (router_ip, router_port)
    logger.info(f"Router launched locally at {bind_ip}:{router_port} (connection address: {router_ip})")

    return router_ip, router_port


def _validate_initial_pd_workers(workers: list[dict]) -> None:
    urls = [worker.get("url") for worker in workers]
    if any(not isinstance(url, str) or not url.startswith(("http://", "https://")) for url in urls):
        raise ValueError("Initial PD workers require real HTTP URLs")
    if len({url.rstrip("/") for url in urls}) != len(urls):
        raise ValueError("Initial PD worker URLs must be unique")
    if any(worker.get("worker_type") not in {"prefill", "decode"} for worker in workers):
        raise ValueError("Only P/D workers may enter the initial PD registry")
    prefill = [worker for worker in workers if worker["worker_type"] == "prefill"]
    decode = [worker for worker in workers if worker["worker_type"] == "decode"]
    if not prefill or len(decode) < 2:
        raise ValueError("Managed power-of-two startup needs a P and at least two real D engines")
    if any(
        type(worker.get("bootstrap_port")) is not int or not 1 <= worker["bootstrap_port"] <= 65535
        for worker in prefill
    ):
        raise ValueError("Every initial P needs its effective bootstrap port")


def _wait_pd_router_workers(router_ip: str, router_port: int, expected: list[dict], timeout: float = 60.0) -> dict:
    """Return an exact, healthy static registry before publishing the
    server."""
    import requests

    _validate_initial_pd_workers(expected)
    specs = {worker["url"].rstrip("/"): worker for worker in expected}
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            response = requests.get(
                f"http://{router_ip}:{router_port}/workers",
                timeout=min(5.0, max(0.1, deadline - time.monotonic())),
            )
            response.raise_for_status()
            workers = response.json().get("workers", [])
            registry = {worker.get("url", "").rstrip("/"): worker for worker in workers}
            if len(registry) != len(workers) or set(registry) - specs.keys():
                raise ValueError("Static PD registry contains duplicate or unexpected workers")
            if registry.keys() == specs.keys() and all(worker.get("is_healthy") is True for worker in workers):
                for url, worker in registry.items():
                    spec = specs[url]
                    if (
                        worker.get("worker_type") != spec["worker_type"]
                        or not isinstance(worker.get("id"), str)
                        or not worker["id"]
                        or "@" in worker["id"]
                        or (
                            spec["worker_type"] == "prefill" and worker.get("bootstrap_port") != spec["bootstrap_port"]
                        )
                    ):
                        raise ValueError("Static PD registry identity or bootstrap mismatch")
                return registry
        except requests.RequestException as error:
            last_error = type(error).__name__
        time.sleep(0.25)
    raise TimeoutError(f"Static PD router workers did not become ready: {last_error}")


def _start_managed_pd_router(args, engine_groups: list[EngineGroup], *, force_new: bool) -> tuple[str, int]:
    entries = [(group, engine) for group in engine_groups for engine in group.engines if engine is not None]
    specs = ray.get([engine.get_pd_router_worker_spec.remote() for _, engine in entries])
    if any(
        spec is None or spec["worker_type"] != group.worker_type
        for (group, _), spec in zip(entries, specs, strict=True)
    ):
        raise ValueError("Initialized engines do not match the configured PD groups")
    _validate_initial_pd_workers(specs)
    router_ip, router_port = _start_router(
        args,
        has_pd_disaggregation=True,
        force_new=force_new,
        initial_pd_workers=specs,
    )
    registry = _wait_pd_router_workers(router_ip, router_port, specs)
    results = ray.get(
        [
            engine.bind_registered_pd_worker.remote(
                router_ip,
                router_port,
                registry[spec["url"].rstrip("/")],
            )
            for (_, engine), spec in zip(entries, specs, strict=True)
        ]
    )
    if not all(result is True for result in results):
        raise RuntimeError("An initialized PD engine did not adopt its static registration")
    for (group, engine), spec in zip(entries, specs, strict=True):
        slot = next(index for index, current in enumerate(group.all_engines) if current is engine)
        record = group.engine_init_records[slot]
        worker = registry[spec["url"].rstrip("/")]
        record.router_url = spec["url"]
        record.router_cleanup.worker_id = worker["id"]
        record.router_cleanup.pd_worker_type = spec["worker_type"]
        record.router_cleanup.bootstrap_port = spec["bootstrap_port"]
    for group in engine_groups:
        group.router_ip, group.router_port = router_ip, router_port
        group.skip_router_registration = False
    return router_ip, router_port


# Router processes launched via `_start_router`, tracked per calling process.
# Retained so RolloutManager can terminate its Routers before re-initializing —
# otherwise the daemon router survives with stale pre-restart engine URLs and
# spams "Connection refused" health-check WARNs against dead ports forever.
_LAUNCHED_ROUTER_PROCESSES: list[multiprocessing.Process] = []


def _get_launched_router_processes() -> list[multiprocessing.Process]:
    """Read the native module list even when Ray reconstructs class globals."""
    return _LAUNCHED_ROUTER_PROCESSES


def stop_launched_routers() -> int:
    """Terminate router processes owned by this process.

    Returns the number of processes that were alive and successfully killed —
    callers use this to decide whether to reset cached router endpoint state.
    """
    global _LAUNCHED_ROUTER_PROCESSES
    killed = 0
    survivors: list[multiprocessing.Process] = []
    for proc in _LAUNCHED_ROUTER_PROCESSES:
        try:
            if not proc.is_alive():
                continue
            logger.info(f"Terminating router process pid={proc.pid}")
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2)
            if proc.is_alive():
                logger.warning(f"Router pid={proc.pid} still alive after kill; leaking")
                survivors.append(proc)
            else:
                killed += 1
        except Exception as e:
            logger.warning(f"Failed to terminate router pid={getattr(proc, 'pid', None)}: {e}")
            survivors.append(proc)  # Retain ownership when cleanup could not be verified.
    _LAUNCHED_ROUTER_PROCESSES = survivors
    return killed


def _wait_engine_init_with_progress(
    init_handles: list,
    model_name: str,
    timeout: float,
    log_interval: float,
) -> None:
    """Soft barrier across all engine init() handles with periodic progress
    logs.

    Acts as a single rendezvous point at training startup: blocks until every
    engine has finished server launch + weight loading, so that stragglers
    caused by storage/IO jitter do not leak into downstream NCCL collectives.
    Logs the remaining engine ranks every ``log_interval`` seconds so slow
    nodes are visible without grepping per-engine logs.
    """
    total = len(init_handles)
    pending = {h: rank for rank, h in enumerate(init_handles)}
    deadline = time.monotonic() + timeout
    next_log = time.monotonic() + log_interval

    logger.info(f"[engine-init-barrier:{model_name}] waiting for {total} engines (timeout={timeout:.0f}s)")

    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"[engine-init-barrier:{model_name}] timed out after {timeout:.0f}s; "
                f"{len(pending)}/{total} engines still initializing, "
                f"slow ranks={sorted(pending.values())}"
            )
        wait_slice = min(remaining, max(0.1, next_log - time.monotonic()))
        done, _ = ray.wait(list(pending.keys()), num_returns=len(pending), timeout=wait_slice)
        for h in done:
            try:
                ray.get(h)
            except Exception as e:
                slow = sorted(pending.values())
                raise RuntimeError(
                    f"[engine-init-barrier:{model_name}] engine rank={pending[h]} init failed: {e}; "
                    f"other ranks still pending={slow}"
                ) from e
            pending.pop(h)
        if time.monotonic() >= next_log and pending:
            ready = total - len(pending)
            slow = sorted(pending.values())
            preview = slow if len(slow) <= 10 else slow[:10] + ["..."]
            logger.info(f"[engine-init-barrier:{model_name}] ready {ready}/{total}, still-waiting ranks={preview}")
            next_log = time.monotonic() + log_interval

    logger.info(f"[engine-init-barrier:{model_name}] all {total} engines ready")


def _rollback_rollout_startup(groups: list[EngineGroup], routers_before: tuple) -> None:
    """Close only native engine groups and routers created by this
    invocation."""
    global _LAUNCHED_ROUTER_PROCESSES
    pending = [group for group in reversed(groups) if not group.args.rollout_external]
    while pending:
        failed = []
        for group in pending:
            try:
                group.shutdown_engines(set(range(len(group.all_engines))))
            except Exception as error:
                logger.warning("Retrying rollback of engine group %s: %s", group.rank_offset, error)
                failed.append(group)
        pending = failed
        if pending:
            time.sleep(1)
    created = [process for process in _LAUNCHED_ROUTER_PROCESSES if process not in routers_before]
    previous = [process for process in _LAUNCHED_ROUTER_PROCESSES if process in routers_before]
    _LAUNCHED_ROUTER_PROCESSES = created
    try:
        while _LAUNCHED_ROUTER_PROCESSES:
            stop_launched_routers()
            if _LAUNCHED_ROUTER_PROCESSES:
                time.sleep(1)
    finally:
        _LAUNCHED_ROUTER_PROCESSES = previous + _LAUNCHED_ROUTER_PROCESSES


def start_rollout_servers(args, pg, *, servers: dict[str, RolloutServer] | None = None) -> dict[str, RolloutServer]:
    """Start the deployment atomically, retaining ownership on failure."""
    caller_owns_servers = servers is not None
    groups: list[EngineGroup] = []
    routers_before = tuple(_LAUNCHED_ROUTER_PROCESSES)
    try:
        servers = _start_rollout_servers_impl(args, pg, groups, servers)
        if getattr(args, "use_agentic_rollout", False):
            from relax.agentic.rollout import bind_agentic_router

            bind_agentic_router(args.sglang_router_ip, args.sglang_router_port)
        return servers
    except Exception:
        # A managed caller already owns the partial topology and disposes it
        # before stopping its routers. Standalone callers roll back here.
        if not caller_owns_servers:
            _rollback_rollout_startup(groups, routers_before)
        raise


def _start_rollout_servers_impl(args, pg, started_groups: list[EngineGroup], servers=None) -> dict[str, RolloutServer]:
    """Start rollout servers: one per model, each with its own router.

    Each model defined in the sglang config gets its own router and set
    of engine groups.  Engine groups within a model may have different
    ``num_gpus_per_engine`` (e.g. for PD disaggregation where prefill
    and decode use different TP sizes).

    Returns a dict mapping model name → ``RolloutServer``.

    Note: ``init_http_client`` should be called separately before this,
    as the HTTP client is shared across all servers.
    """
    config = _resolve_sglang_config(args)

    if servers is None:
        servers = {}
    gpu_offset = 0
    engine_offset = 0

    for model_idx, model_cfg in enumerate(config.models):
        model_cfg.resolve(args)

        if model_idx == 0 and args.train_backend == "fsdp_turbo":
            for group in model_cfg.engine_groups:
                if group.worker_type == "placeholder":
                    continue
                for field in ("dp_size", "pp_size", "attn_dp_size"):
                    value = group.overrides.get(field, getattr(args, f"sglang_{field}", 1))
                    if int(value or 1) != 1:
                        raise ValueError(f"fsdp_turbo weight synchronization requires final SGLang {field}=1")
                tp_size = int(group.overrides.get("tp_size", group.num_gpus_per_engine))
                if tp_size != group.num_gpus_per_engine:
                    raise ValueError("fsdp_turbo SGLang tp_size must match the allocated GPUs per engine")

        has_pd = model_cfg.has_pd_disaggregation
        endpoint = (args.sglang_router_ip, args.sglang_router_port)
        managed = (
            model_idx > 0
            or args.sglang_router_ip is None
            or getattr(args, "_relax_managed_pd_router_endpoint", None) == endpoint
        )
        defer_router = (
            has_pd
            and managed
            and getattr(args, "router_decode_policy", None) == "power_of_two"
            and not args.debug_train_only
        )
        if defer_router:
            if args.rollout_external or getattr(args, "rollout_engine_class_path", None):
                raise ValueError("Managed static PD startup requires native, framework-launched SGLang engines")
            if getattr(args, "router_dp_aware", False):
                raise ValueError("Managed static PD startup does not support DP-aware worker identities")
            decode_count = sum(
                group.num_gpus // group.num_gpus_per_engine
                for group in model_cfg.engine_groups
                if group.worker_type == "decode"
            )
            if decode_count < 2 or any(group.worker_type == "regular" for group in model_cfg.engine_groups):
                raise ValueError("Managed power-of-two startup requires at least two D engines and only PD groups")
            if any(
                group.overrides.get("dp_size", args.sglang_dp_size) != 1
                for group in model_cfg.engine_groups
                if group.worker_type != "placeholder"
            ):
                raise ValueError("Managed static PD startup currently requires dp_size=1")
            router_ip, router_port = None, None
        else:
            router_ip, router_port = _start_router(args, has_pd_disaggregation=has_pd, force_new=(model_idx > 0))

        # Write back for backward compat (first model only).
        if model_idx == 0 and not defer_router:
            args.sglang_router_ip = router_ip
            args.sglang_router_port = router_port

        engine_groups: list[EngineGroup] = []
        server = RolloutServer(engine_groups, router_ip, router_port, model_cfg.name)
        servers[model_cfg.name] = server
        all_init_handles: list = []
        port_cursors: dict[str, int] = {}

        for group_cfg in model_cfg.engine_groups:
            gpus_per_engine = group_cfg.num_gpus_per_engine
            num_gpu_per_engine_local = min(gpus_per_engine, args.num_gpus_per_node)
            num_engines = group_cfg.num_gpus // num_gpu_per_engine_local

            group = EngineGroup(
                args=args,
                pg=pg,
                all_engines=[None] * num_engines if group_cfg.worker_type != "placeholder" else [],
                num_gpus_per_engine=gpus_per_engine,
                num_new_engines=0,
                worker_type=group_cfg.worker_type,
                rank_offset=engine_offset,
                gpu_offset=gpu_offset,
                sglang_overrides=group_cfg.overrides,
                is_policy_engine=model_idx == 0,
                router_ip=router_ip,
                router_port=router_port,
                skip_router_registration=defer_router,
                require_router_registration=defer_router,
            )
            started_groups.append(group)
            engine_groups.append(group)
            handles, port_cursors = group.start_engines(port_cursors)
            all_init_handles.extend(handles)

            engine_offset += num_engines
            gpu_offset += group_cfg.num_gpus

        if all_init_handles:
            _wait_engine_init_with_progress(
                all_init_handles,
                model_name=model_cfg.name,
                timeout=args.rollout_engine_init_timeout,
                log_interval=60.0,
            )

        if defer_router:
            router_ip, router_port = _start_managed_pd_router(args, engine_groups, force_new=(model_idx > 0))
            if model_idx == 0:
                args.sglang_router_ip, args.sglang_router_port = router_ip, router_port

        server.router_ip = router_ip
        server.router_port = router_port

    return servers


def _resolve_sglang_config(args) -> SglangConfig:
    """Build a SglangConfig from args, choosing the right source."""
    if args.sglang_config is not None:
        config = SglangConfig.from_yaml(args.sglang_config)
        # Validate total GPUs match.
        expected = args.rollout_num_gpus
        actual = config.total_num_gpus
        assert actual == expected, f"sglang_config total GPUs ({actual}) != rollout_num_gpus ({expected})"
    elif args.prefill_num_servers is not None:
        config = SglangConfig.from_prefill_num_servers(args)
    else:
        # Default: single regular group.
        config = SglangConfig(
            models=[
                ModelConfig(
                    name="default",
                    engine_groups=[EngineGroupConfig(worker_type="regular", num_gpus=args.rollout_num_gpus)],
                )
            ]
        )
    # Both rollout and Agentic requests use the first model's endpoint. Carry
    # its resolved topology with args so request construction need not read YAML.
    args._sglang_router_pd_disaggregation = config.models[0].has_pd_disaggregation
    return config


def _log_eval_rollout_data(rollout_id, args, data, extra_metrics: dict[str, Any] | None = None):
    save_eval_summary_jsonl(args, rollout_id, data)

    if args.custom_eval_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_eval_rollout_log_function_path)
        if custom_log_func(rollout_id, args, data, extra_metrics):
            return

    log_dict = extra_metrics or {}
    for key in data.keys():
        if "num_prompts" in data[key]:
            expected = data[key]["num_prompts"]
            valid = data[key]["num_valid_prompts"]
            log_dict |= dict_add_prefix(
                {
                    "num_prompts": expected,
                    "num_valid_prompts": valid,
                    "num_dropped_prompts": expected - valid,
                    "coverage": valid / expected if expected else 0.0,
                    "partial": int(valid != expected),
                },
                f"eval/{key}/",
            )
        rewards = data[key]["rewards"]
        if not rewards:
            # Every rollout for this eval dataset failed or was dropped (e.g. all
            # sandbox containers failed setup), so there are no rewards to average.
            # Surface it loudly but don't crash the whole run on a division by zero.
            logger.warning(
                f"Eval dataset {key!r} produced no valid samples (all rollouts failed or were "
                f"dropped); skipping eval metrics for this dataset."
            )
            continue
        log_dict[f"eval/{key}"] = sum(rewards) / len(rewards)
        if (samples := data[key].get("samples")) is not None:
            log_dict |= dict_add_prefix(
                compute_metrics_from_samples(args, samples, include_rloo_diagnostics=False),
                f"eval/{key}/",
            )
        if "truncated" in data[key]:
            truncated = data[key]["truncated"]
            log_dict[f"eval/{key}-truncated_ratio"] = sum(truncated) / len(truncated)
        if args.log_passrate:
            log_dict |= dict_add_prefix(
                compute_pass_rate(
                    flat_rewards=rewards,
                    group_size=data[key].get("group_size", args.n_samples_per_eval_prompt),
                ),
                f"eval/{key}-",
            )

    logger.info(f"eval {rollout_id}: {log_dict}")

    step = compute_rollout_step(args, rollout_id)
    log_dict["eval/step"] = step
    tracking_utils.log(args, log_dict, step_key="eval/step")
    tracking_utils.flush_metrics(args, step)

    return log_dict


def _log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    save_rollout_result_jsonl(args, rollout_id, samples)

    if args.custom_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_rollout_log_function_path)
        if custom_log_func(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
            return

    if args.load_debug_rollout_data:
        return

    log_dict = {**(rollout_extra_metrics or {})}
    if samples:
        log_dict |= dict_add_prefix(
            compute_metrics_from_samples(args, samples, rollout_id=rollout_id),
            "rollout/",
        )
        log_dict |= dict_add_prefix(compute_perf_metrics_from_samples(args, samples, rollout_time), "perf/")
    rollout_log_dict = {key: value for key, value in log_dict.items() if not key.startswith(("perf/", "perf_detail/"))}
    perf_log_dict = {key: value for key, value in log_dict.items() if key.startswith(("perf/", "perf_detail/"))}
    logger.info(f"rollout {rollout_id}: {rollout_log_dict}")
    logger.info(f"perf {rollout_id}: {perf_log_dict}")
    # Keep tuning timings visible when the full metrics line exceeds log-forwarding limits.
    timing = {
        key: round(value, 2)
        for key, value in perf_log_dict.items()
        if isinstance(value, (int, float))
        and (key == "perf/rollout_time" or key.startswith(("perf/reward_time", "perf/genrm")))
    }
    if timing:
        logger.info(f"rollout timing {rollout_id}: {timing}")
    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    tracking_utils.log(args, log_dict, step_key="rollout/step")
    tracking_utils.flush_metrics(args, step)
