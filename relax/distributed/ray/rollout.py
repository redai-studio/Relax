# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# pyright: reportMissingTypeArgument=false, reportCallIssue=false, reportOptionalMemberAccess=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportUninitializedInstanceVariable=false, reportOptionalIterable=false, reportFunctionMemberAccess=false, reportPossiblyUnboundVariable=false, reportOperatorIssue=false, reportIndexIssue=false, reportReturnType=false

import asyncio
import copy
import dataclasses
import enum
import logging
import multiprocessing
import os
import random
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Optional
from urllib.parse import quote

import ray
import requests
import sglang_router
import yaml
from packaging.version import parse
from ray.actor import ActorHandle
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from relax.backends.sglang.admin_auth import get_engine_admin_headers, get_engine_admin_key, prepare_rollout_admin_key
from relax.backends.sglang.sglang_engine import (
    RouterWorkerCleanup,
    SGLangEngine,
    remove_dead_router_worker,
    router_worker_base_url,
)
from relax.core.node_group_affinity import (
    elastic_rollout_enabled,
    get_scale_out_node_group,
    with_control_plane_affinity,
)
from relax.distributed.ray.engine_env import finalize_engine_env
from relax.distributed.ray.rollout_scale_types import (
    ScaleInRequest,
    ScaleInStatus,
    ScaleOutMode,  # noqa: F401 - keep the existing import path
    ScaleOutRequest,
    ScaleOutStatus,
)
from relax.distributed.ray.rollout_validation import validate_server_group_gpu_indices
from relax.engine.rewards.async_eval import (
    DeferredReward,
    EvalJudgeError,
    EvalJudgeWorker,
    call_eval_with_deferred_rewards,
    eval_judge_errors,
)
from relax.engine.rollout.base_types import DatasetStateMismatchError, call_rollout_fn
from relax.utils import device as device_utils
from relax.utils import scale_utils, tracing, tracking_utils
from relax.utils.env import Envs
from relax.utils.health_monitor import RolloutHealthMonitor
from relax.utils.http_utils import (
    _wrap_ipv6,
    find_available_port,
    get_host_info,
    get_router_worker_urls,
    init_http_client,
    post,
)
from relax.utils.logging_utils import get_logger
from relax.utils.metrics.metric_checker import MetricChecker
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
    class_path = args.rollout_engine_class_path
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
    router_dp_aware: bool = False  # Per-model Router mode, including group-only YAML overrides.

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
            # Single-URL cleanup cannot own the Router's @rank identities, even @0.
            and not self.router_dp_aware
            and self.sglang_overrides.get("dp_size", self.args.sglang_dp_size) == 1
            and self.sglang_overrides.get("attn_dp_size", getattr(self.args, "sglang_attn_dp_size", 1)) == 1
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
        RolloutRayActor = ray.remote(_resolve_rollout_engine_class(self.args))

        rollout_engines = []
        for i in slots if slots is not None else range(len(self.all_engines)):
            if self.all_engines[i] is not None:
                continue

            self.engine_init_records.pop(i, None)

            global_rank = self.rank_offset + i
            num_gpus = 0.2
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
                    "RELAX_QWEN38_FP32_ROUTER": "0",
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
                    # Forward elastic rollout weight-sync backend & TENT transport
                    # selection from the driver/manager to worker actors on already-
                    # running Ray clusters.
                    "RELAX_SCALE_WEIGHT_SYNC_BACKEND": "auto",
                    "RELAX_SCALE_TENT_TRANSPORT": "auto",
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

            finalize_engine_env(env_vars)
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

        if self.args.rollout_external:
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
                sglang_overrides=self.sglang_overrides,
            )

        init_handles = []
        for rank, engine in rollout_engines:
            # Match _compute_server_args: group overrides win over allocation.
            engine_addr = addr_and_ports[rank] | self.sglang_overrides
            init_ref = engine.init.remote(
                **(addr_and_ports[rank]),
                router_ip=self.router_ip,
                router_port=self.router_port,
                skip_dcs_registration=self.skip_dcs_registration,
                skip_router_registration=self.skip_router_registration,
                **({"require_router_registration": True} if self.require_router_registration else {}),
            )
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
                ray.get(engine.health_generate.remote(timeout=timeout))
            except Exception as e:
                logger.warning(f"Engine {i} healthcheck failed: {e}")
                failed_indices.add(i)
        return failed_indices

    def shutdown_engines(self, indices: set[int]) -> None:
        """Shutdown engines at the given indices.

        This removes the engines from the group and unregisters them from
        router and DCS.
        """
        for i in indices:
            engine = self.all_engines[i]
            if engine is not None:
                try:
                    ray.get(engine.shutdown.remote(), timeout=10)
                except Exception as e:
                    logger.warning(f"Failed to shutdown engine {i}: {e}")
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
            logger.info(f"Shutdown engine at index {i}")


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
                for group, dead_indices in zip(groups, dead_per_group, strict=True):
                    if group.pg is not None and dead_indices:
                        group.shutdown_engines(set(dead_indices))
                self.num_new_engines = 0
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
        handles = []
        for g in self.engine_groups:
            handles.extend(g.offload())
        return ray.get(handles) if handles else []

    def onload(self, tags: list[str] | None = None):
        """Resume memory occupation across all groups (concurrent)."""
        handles = []
        for g in self.engine_groups:
            handles.extend(g.onload(tags))
        return ray.get(handles) if handles else []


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


@ray.remote(
    concurrency_groups={
        "health_monitoring": 1,
        "reload": 1,
        "scale_out": 8,
        "scale_in": 8,
        "scale_coordination": 1,
        "recover_rollout_engines": 1,
        "lora_publication": 1,
    }
)
class RolloutManager(ReloadableMixin):
    """The class to run rollout and convert rollout data to training data.

    Inherits ReloadableMixin to provide hot-reload capabilities, supporting:
    - reload_module(module_name): Reload the specified module
    - get_loaded_modules(): Retrieve information about loaded modules
    """

    # Scale-out weight-sync tunables; see relax.utils.env.Envs for semantics/defaults.
    _WEIGHT_SYNC_PORT_BASE = Envs.RELAX_WEIGHT_SYNC_PORT_BASE
    _WEIGHT_SYNC_PORT_MAX = Envs.RELAX_WEIGHT_SYNC_PORT_MAX
    _SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE = Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE
    _SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX = Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX
    _SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS = Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS
    _WEIGHT_SYNC_MAX_INIT_ATTEMPTS = Envs.RELAX_WEIGHT_SYNC_MAX_INIT_ATTEMPTS

    def __init__(self, args, pg, data_source=None):
        if getattr(args, "_genrm_rollout_state_name", None) and elastic_rollout_enabled(args):
            raise ValueError("--genrm-backend rollout is incompatible with an enabled --autoscaler-config.")
        tracing.set_process_role("rollout_manager", group="rollout")
        self.pg = pg
        self.args = args
        self._engine_actor_states = _get_engine_actor_states()
        self._dynamic_global_batch_size = None
        self._eval_judge = None
        self._eval_judge_init_lock = asyncio.Lock()
        self._eval_judge_tasks: set[asyncio.Task] = set()
        self._eval_judge_errors: list[str] = []
        self._recovery_generate_active = False
        self._recovery_router_processes: list[multiprocessing.Process] = []
        self._lora_runtime = None
        self._lora_configuring = False
        self._lora_training_config = None
        self._generation_started = False

        init_tracking(args, primary=False)
        prepare_rollout_admin_key(args)

        self.data_source = data_source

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

        if self.args.debug_train_only:
            self.servers: dict[str, RolloutServer] = {}
        else:
            init_http_client(args)
            previous_routers = len(_get_launched_router_processes())
            self.servers = start_rollout_servers(args, pg)
            self._recovery_router_processes = _get_launched_router_processes()[previous_routers:]
        self.rollout_engine_lock = Lock.options(
            **with_control_plane_affinity(self.args, {"num_cpus": 1, "num_gpus": 0})
        ).remote()
        self.rollout_id = -1
        self._metric_checker = MetricChecker.maybe_create(args)
        self._tokenizer = None  # Lazy-initialized tokenizer for debug data saving
        self._engine_lifecycle_lock = threading.RLock()
        existing_groups = [group for srv in self.servers.values() for group in srv.engine_groups]
        self._next_engine_rank = max(
            (group.rank_offset + len(group.all_engines) for group in existing_groups),
            default=0,
        )

        self._health_monitors = []
        if (
            not self.args.debug_train_only
            and self.args.use_fault_tolerance
            and not getattr(self.args, "inference_recovery", False)
        ):
            for srv in self.servers.values():
                for group in srv.engine_groups:
                    monitor = RolloutHealthMonitor(group, args)
                    monitor.start()
                    self._health_monitors.append(monitor)
            self._ci_fault_injection_pending = self.args.ci_test  # Flag for CI fault injection
        self.status = None
        # Fire-and-forget KV onload started by the training actor's weight
        # sync; generate/eval join it via _begin_generation before touching
        # engines.
        self._kv_onload_task = None

        # In-process singleton so user code running inside this actor (notably
        # custom_reward_post_process_func loaded and invoked on the rollout
        # actor's event loop) can call offload()/onload() directly without a
        # self-remote call that would deadlock.
        # We must write into sys.modules[__name__] explicitly: when Ray/cloudpickle
        # reconstructs the @ray.remote class in the worker, __init__.__globals__
        # can be a namespace distinct from sys.modules['relax.distributed.ray.rollout'],
        # so a plain `global _LOCAL_ROLLOUT_MANAGER` write becomes invisible to
        # any code that imports the module the normal way.
        import sys as _sys

        _sys.modules[__name__]._LOCAL_ROLLOUT_MANAGER = self

        # Elastic scale-out tracking
        self._scale_out_requests: dict[str, ScaleOutRequest] = {}
        self._port_cursors: dict[str, int] = {}

        # Elastic scale-in tracking
        self._scale_in_requests: dict[str, ScaleInRequest] = {}
        self._training_weight_updating: bool = False
        self._active_scale_out_weight_syncs: int = 0
        # Failed scale-out engines whose DCS unregistration could not be
        # confirmed yet: key = (rank, actor_id), value = engine_group (or None).
        # While non-empty, set_weight_updating(True) retries Coordinator DELETE
        # and defers Actor DCS publication until every failed target is purged.
        self._pending_failed_dcs_revocations: dict[tuple[int, str], Any] = {}
        # Failed external scale-out engines whose Router removal could not be
        # confirmed yet: key = (router_url, worker_url), value = metadata dict.
        # Because external SGLangEngine.shutdown() does not terminate the remote
        # server process, we immediately pause generation on the worker URL and
        # block new rollout traffic / retries until Router confirms removal.
        self._pending_failed_router_removals: dict[tuple[str, str], dict[str, Any]] = {}
        # Set of engine actor_id hex strings that completed the most recent
        # Actor -> Rollout DCS weight publication (or were cloned from a
        # current seed under _weight_sync_lock). None before the first Actor
        # publication is reported.
        self._last_synced_actor_ids: set[str] | None = None
        self._last_synced_weight_version: str | None = None
        self._synced_recipients_confirmed: bool = False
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
        self._eviction_monitor_stop = threading.Event()
        self._eviction_monitor_thread = None
        self._eviction_check_interval = getattr(args, "eviction_check_interval", 10.0)
        if not self.args.debug_train_only:
            self._start_eviction_monitor()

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
    def _scale_out_weight_updating(self) -> bool:
        with self._engine_lifecycle_lock:
            return self._active_scale_out_weight_syncs > 0

    @_scale_out_weight_updating.setter
    def _scale_out_weight_updating(self, value: bool) -> None:
        with self._engine_lifecycle_lock:
            self._active_scale_out_weight_syncs = 1 if value else 0

    @property
    def _is_weight_updating(self) -> bool:
        with self._engine_lifecycle_lock:
            return self._training_weight_updating or self._active_scale_out_weight_syncs > 0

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

    def get_rollout_admin_headers(self) -> dict[str, str] | None:
        """Give async weight senders the engine credentials without publishing
        them in the DCS topology."""
        return get_engine_admin_headers(self.args)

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
            # Ray resolves top-level references in the runtime actor, outside Session metadata.
            admin_ref = getattr(self.args, "_sglang_admin_key_ref", None)
            if admin_ref is None and (admin_key := get_engine_admin_key(self.args)):
                admin_ref = ray.put(admin_key)
            api_key = getattr(self.args, "sglang_api_key", None)
            ray.get(
                host.start.remote(
                    dict(zip(map(str, range(len(urls))), urls)),
                    probe_input_ids,
                    max_versions,
                    reconcile_interval_s,
                    admin_ref,
                    ray.put(api_key) if api_key else None,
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

    async def _begin_generation(self) -> None:
        task = getattr(self, "_kv_onload_task", None)
        if task is not None:
            # A fire-and-forget KV onload from weight sync may still be
            # draining - or may have already finished with an exception.
            # Generation must not touch engines before it lands, so always
            # await the task: a done() check would skip straight past a
            # failed onload and send requests to an un-restored engine. The
            # reference is only cleared after a successful await; a failed
            # task stays so every later generate/eval re-raises its original
            # error instead of silently resuming.
            await task
            self._kv_onload_task = None
        with self._engine_lifecycle_lock:
            pending_router = getattr(self, "_pending_failed_router_removals", None)
            if pending_router:
                reconcile_router = getattr(self, "_reconcile_pending_failed_router_removals", None)
                if not callable(reconcile_router) or not reconcile_router():
                    pending_urls = [url for _, url in pending_router.keys()]
                    raise RuntimeError(
                        f"Cannot dispatch rollout generation while failed external scale-out workers remain in Router: "
                        f"{pending_urls}"
                    )
            if getattr(self, "_lora_configuring", False) or getattr(self, "_lora_configuration_failed", False):
                raise RuntimeError("LoRA configuration is incomplete")
            if getattr(self, "_lora_training_config", None) is not None and self._lora_runtime is None:
                raise RuntimeError("initial training LoRA publication has not completed")
            self._generation_started = True

    @ray.method(concurrency_group="lora_publication")
    def dispose(self):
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
            host = getattr(self, "_lora_runtime", None)
            if host is not None:
                ray.get(host.close.remote())
                ray.kill(host)
                self._lora_runtime = None
            self._shutdown_all_engines()
        finally:
            try:
                # Deregister the worker's Mooncake segment before a fast restart.
                if getattr(self, "data_system_client", None) is not None:
                    detach_tq_client()
            finally:
                self.data_system_client = None
                # Routers are child processes of this Ray actor, so its process
                # owns the registry; the Controller driver's registry is separate.
                stop_launched_routers()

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

    def _shutdown_all_engines(self, timeout: float = 15.0):
        """Shut down all SGLang engine actors and their child processes.

        This method is called during dispose() to ensure SGLang subprocesses
        (scheduler, detokenizer, etc.) are properly terminated when training
        completes, instead of being orphaned.
        """
        if not self.servers:
            return

        all_engines = []
        for srv in self.servers.values():
            for group in srv.engine_groups:
                for engine in group.all_engines:
                    if engine is not None:
                        all_engines.append(engine)

        if not all_engines:
            return

        logger.info(f"[Shutdown] Shutting down {len(all_engines)} SGLang engine(s)...")

        # Step 1: Call shutdown() on each engine to kill child processes
        # (sglang::scheduler, sglang::detokenizer, etc.)
        shutdown_refs = []
        for engine in all_engines:
            try:
                ref = engine.shutdown.remote()
                shutdown_refs.append((engine, ref))
            except Exception as e:
                logger.warning(f"[Shutdown] Failed to call shutdown on engine: {e}")

        # Bound the whole batch so router cleanup can finish before the driver's
        # signal-exit watchdog, even when every engine is unresponsive.
        deadline = time.monotonic() + timeout
        for engine, ref in shutdown_refs:
            try:
                ray.get(ref, timeout=max(0.0, deadline - time.monotonic()))
            except Exception as e:
                logger.warning(f"[Shutdown] Engine shutdown timed out or failed: {e}")
                # Force-kill the Ray actor as a fallback
                try:
                    ray.kill(engine)
                except Exception:
                    pass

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

    # TODO maybe rename "rollout_engines" and "all_rollout_engines" later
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

    @tracing.traced(
        tracing.stages.rollout_generate,
        step="rollout_id",
        parent_headers="trace_headers",
    )
    async def generate(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> bool | None:
        await self._begin_generation()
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
        await self._begin_generation()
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
        with self._engine_lifecycle_lock:
            self._reconcile_pending_failed_router_removals()
            quarantined_worker_urls = {
                router_worker_base_url(w_url)
                for _, w_url in getattr(self, "_pending_failed_router_removals", {}).keys()
            }

        router_base = f"http://{self.args.sglang_router_ip}:{self.args.sglang_router_port}"
        worker_urls = await get_router_worker_urls(router_base)
        if quarantined_worker_urls:
            worker_urls = [u for u in worker_urls if router_worker_base_url(u) not in quarantined_worker_urls]
            if not worker_urls:
                raise RuntimeError(
                    f"No healthy non-quarantined Router workers available; pending failed external removals: "
                    f"{sorted(quarantined_worker_urls)}"
                )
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

    @tracing.traced(
        "relax.rollout.offload",
        parent_headers="trace_headers",
    )
    async def offload(self, *, trace_headers: dict[str, str] | None = None):
        task = self._kv_onload_task
        if task is not None:
            # A KV onload from the weight-sync round may still be draining in
            # the background: its completion flips status to "onload" only
            # after _offload_local's early-return check has run, which would
            # leave the engines loaded while the training side records them
            # offloaded. Let it finish first, then offload for real; a failed
            # task re-raises here instead of silently losing its exception.
            await task
            self._kv_onload_task = None
        self._offload_local()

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

    async def onload(self, tags: list[str] | None = None):
        self._onload_local(tags)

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
        await self.onload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    async def onload_kv(self):
        """Join an in-flight KV onload or run one inline, then flip status.

        The training actor triggers KV onload fire-and-forget during weight
        sync; SFT predict calls this to wait for it (or start one) before
        generation. An existing task is always awaited - done or not - so a
        failed one re-raises instead of being silently replaced, and the
        reference is cleared once drained.
        """
        task = self._kv_onload_task
        if task is not None:
            await task
            self._kv_onload_task = None
            return
        if self.status == "onload":
            return
        task = asyncio.create_task(self._onload_kv_impl())
        self._kv_onload_task = task
        try:
            await task
        finally:
            # Both outcomes must drop the reference: a failed task left
            # parked here would re-raise its stale exception on every later
            # onload_kv/offload instead of retrying, and a completed one
            # would make the next onload_kv join it and skip the real KV
            # restore after an offload in between. The identity guard keeps
            # a concurrent replacement of the field from being cleared.
            if self._kv_onload_task is task:
                self._kv_onload_task = None

    async def start_kv_onload(self):
        """Fire-and-forget KV onload for the training actor's weight
        sync: start draining KV cache back in the background; the next
        generate or eval joins it via _begin_generation. An existing task is
        awaited and cleared first: a failed one re-raises to the registrant
        instead of being silently replaced."""
        task = self._kv_onload_task
        if task is not None:
            await task
            self._kv_onload_task = None
            return
        if self.status == "onload":
            return
        self._kv_onload_task = asyncio.create_task(self._onload_kv_impl())

    async def _onload_kv_impl(self):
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
            await self.onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])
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
    def register_recovered_engines(
        self,
        synced_actor_ids: list[str],
        weight_version: str | int | None = None,
    ) -> None:
        """Publish only current recovered generations that completed weight
        sync."""
        synced = set(synced_actor_ids)
        with self._engine_lifecycle_lock:
            self._last_synced_actor_ids = set(synced)
            self._last_synced_weight_version = (
                str(weight_version)
                if weight_version is not None
                and not isinstance(weight_version, bool)
                and str(weight_version) != "default"
                else None
            )
            self._synced_recipients_confirmed = True
            if not self._training_weight_updating or not synced:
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

    def set_train_parallel_config(self, config: dict):
        self.train_parallel_config = config

    # ===================== Elastic Rollout Scale-Out Methods ==============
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
        addr = RolloutManager._normalize_engine_addr(addr)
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
        if getattr(self.args, "_genrm_rollout_state_name", None):
            # Scale-out releases the weight lock before DCS and Router registration.
            # A late engine could miss a publication and serve an older policy.
            return {
                "request_id": str(uuid.uuid4()),
                "status": "CONFLICT",
                "message": "Scale-out is unavailable with --genrm-backend rollout.",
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

            normalized_input = [self._normalize_engine_addr(u) for u in engine_urls]
            existing_urls: set[str] = set()
            in_flight_urls: set[str] = set()
            for m_name, m_srv in self.servers.items():
                existing_urls |= self._collect_existing_engine_addrs(m_srv)
                in_flight_urls |= self._collect_in_flight_engine_addrs(m_name)
            new_urls = [url for url in normalized_input if url not in (existing_urls | in_flight_urls)]
            if not new_urls:
                return {
                    "request_id": str(uuid.uuid4()),
                    "status": "NOOP",
                    "message": f"All {len(engine_urls)} URLs are already active or in-flight; no new engines to add",
                }

            with self._engine_lifecycle_lock:
                pending_router = getattr(self, "_pending_failed_router_removals", None) or {}
                if pending_router:
                    self._reconcile_pending_failed_router_removals()
                    quarantined_norms = {
                        self._normalize_engine_addr(w_url)
                        for _, w_url in (getattr(self, "_pending_failed_router_removals", None) or {}).keys()
                    }
                    blocked_urls = [u for u in new_urls if u in quarantined_norms]
                    if blocked_urls:
                        return {
                            "request_id": str(uuid.uuid4()),
                            "status": "CONFLICT",
                            "message": f"Quarantined stale Router worker removal still pending for: {blocked_urls}",
                        }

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
                            ray.util.remove_placement_group(per_replica_pgs[idx])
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
                                ray.util.remove_placement_group(per_replica_pgs[idx])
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
                            try:
                                ray.util.remove_placement_group(per_replica_pgs[replica_idx_for_result])
                            except Exception:
                                pass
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
                                ray.util.remove_placement_group(per_replica_pgs[idx])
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
                    ray.util.remove_placement_group(per_replica_pgs[idx])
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
            gpu_ids = await asyncio.gather(*[actor.get_ip_and_gpu_id.remote() for actor in info_actors])
            for actor in info_actors:
                ray.kill(actor)
            info_actors = []

            bundle_infos = [(i, gpu_ids[i][0], gpu_ids[i][1]) for i in range(num_gpus)]
            sorted_bundle_infos = sorted(bundle_infos, key=sort_key)
            pg_reordered_bundle_indices = [info[0] for info in sorted_bundle_infos]
            pg_reordered_gpu_ids = [gpu_ids[info[0]][1] for info in sorted_bundle_infos]
            pg_tuple = (pg, pg_reordered_bundle_indices, pg_reordered_gpu_ids)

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
                router_dp_aware=template_group.router_dp_aware,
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
        engine_ranks: dict[Any, int] = {}
        engine_worker_urls: dict[Any, str] = {}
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

                assigned_rank = total_engines + i
                worker_url = f"http://{_wrap_ipv6(host)}:{port}"
                normalized_worker_url = router_worker_base_url(worker_url)
                with self._engine_lifecycle_lock:
                    pending_router = getattr(self, "_pending_failed_router_removals", None) or {}
                    has_stale_router = any(
                        router_worker_base_url(w_url) == normalized_worker_url for _, w_url in pending_router.keys()
                    )
                    if has_stale_router:
                        self._reconcile_pending_failed_router_removals()
                        has_stale_router = any(
                            router_worker_base_url(w_url) == normalized_worker_url
                            for _, w_url in (getattr(self, "_pending_failed_router_removals", None) or {}).keys()
                        )
                if has_stale_router:
                    request.failed_engines.append(f"engine_{i}")
                    failure_reasons.append(
                        ScaleOutFailure(
                            ScaleOutFailureCategory.ROUTER_REGISTRATION_FAILED,
                            f"quarantined stale router worker removal still pending for {normalized_worker_url}",
                        )
                    )
                    logger.warning(
                        f"Refusing to admit external engine {addr} while stale Router worker removal remains pending"
                    )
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
                    rank=assigned_rank,
                    worker_type="regular",
                    base_gpu_id=0,
                    num_gpus_per_engine=self.args.rollout_num_gpus_per_engine,
                )
                engine_ranks[engine] = assigned_rank
                engine_worker_urls[engine] = worker_url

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
                            "external_engine_need_check_fields": [
                                "tp_size",
                                "dp_size",
                                "attn_dp_size",
                                "pp_size",
                                "ep_size",
                                "dtype",
                            ],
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
                engine_ranks=engine_ranks,
                engine_worker_urls=engine_worker_urls,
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

    # ===================== Scale-Out Helper Methods ==============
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
        engine_ranks: Mapping[Any, int] | None = None,
        engine_worker_urls: Mapping[Any, str] | None = None,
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
        # Hold _weight_sync_lock across weight sync, DCS registration, and
        # Router admission so no Actor DCS update can slip in between clone
        # completion and DCS/Router registration.
        request.update_status(ScaleOutStatus.WEIGHT_SYNCING)
        logger.info(f"{log_prefix} {replica_str}: starting weight sync from seed engine...")
        sync_timeout = max(30.0, request.timeout_secs - (time.time() - request.created_at))
        sync_reasons: list[ScaleOutFailure] = []
        live_engines = [engine for engine in engines if engine is not None]
        lock_lease: dict[str, bool] = {"owner_acquired": False, "lock_acquired": False}

        async def _rollback_admission(
            category: ScaleOutFailureCategory,
            exc: Exception,
            *,
            router_engines: Sequence[Any],
            unconfirmed_suffix: str,
        ) -> EngineFinalizeResult:
            rollback_ok = await self._confirm_partial_admission_rollback(
                dcs_engines=live_engines,
                router_engines=router_engines,
                engine_group=engine_group,
                rank_offset=rank_offset,
                engine_ranks=engine_ranks,
                engine_worker_urls=engine_worker_urls,
                router_ip=router_ip or getattr(srv, "router_ip", None),
                router_port=router_port or getattr(srv, "router_port", None),
                external_mode=(engine_init_pairs is not None or bool(request.engine_urls)),
            )
            detail = str(exc) if rollback_ok else f"{exc} ({unconfirmed_suffix})"
            return EngineFinalizeResult(False, reason=ScaleOutFailure(category, detail))

        try:
            sync_ok = await self._sync_weights_from_seed_engine(
                engines,
                timeout=sync_timeout,
                model_name=request.model_name,
                run_precheck=(engine_group is not None and self.args.scale_weight_sync_precheck),
                reason_sink=sync_reasons,
                lock_lease=lock_lease,
                allow_tent=(engine_init_pairs is None and not request.engine_urls),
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
            logger.info(f"{log_prefix} {replica_str}: weight sync completed")

            # Step 3: Register to DCS coordinator only after weight sync succeeds.
            logger.info(f"{log_prefix} {replica_str}: registering {len(engines)} engines to DCS...")
            try:
                register_handles = [engine.register_dcs.remote() for engine in live_engines]
                if register_handles:
                    remaining_dcs = max(10.0, request.timeout_secs - (time.time() - request.created_at))
                    dcs_results = await asyncio.wait_for(
                        asyncio.gather(*register_handles, return_exceptions=True),
                        timeout=remaining_dcs,
                    )
                    dcs_errors = [
                        res
                        for res in dcs_results
                        if isinstance(res, Exception)
                        or res is False
                        or (isinstance(res, dict) and res.get("success") is False)
                    ]
                    if dcs_errors:
                        first_err = dcs_errors[0]
                        if isinstance(first_err, Exception):
                            raise first_err
                        raise RuntimeError(f"DCS registration failed for {len(dcs_errors)} engine(s): {first_err}")
                logger.info(f"{log_prefix} {replica_str}: DCS registration completed")
            except Exception as e:
                logger.error(f"{log_prefix} {replica_str}: DCS registration failed: {e}")
                return await _rollback_admission(
                    ScaleOutFailureCategory.DCS_REGISTRATION_FAILED,
                    e,
                    router_engines=(),
                    unconfirmed_suffix="dcs unregistration unconfirmed",
                )

            # Step 4: Register to router (AFTER weight sync and DCS registration)
            logger.info(f"{log_prefix} {replica_str}: registering to router...")
            try:
                register_router_handles = [engine.register_to_router.remote() for engine in live_engines]
                if register_router_handles:
                    register_results = await asyncio.wait_for(
                        asyncio.gather(*register_router_handles, return_exceptions=True),
                        timeout=30,
                    )
                    router_errors = [res for res in register_results if isinstance(res, Exception) or res is not True]
                    if router_errors:
                        first_router_err = next((r for r in router_errors if isinstance(r, Exception)), None)
                        if first_router_err is not None:
                            raise first_router_err
                        rejected_count = sum(res is not True for res in register_results)
                        raise RuntimeError(f"Router rejected {rejected_count} engine(s)")
                logger.info(f"{log_prefix} {replica_str}: router registration completed")
            except Exception as e:
                logger.error(f"{log_prefix} {replica_str}: router registration failed: {e}")
                return await _rollback_admission(
                    ScaleOutFailureCategory.ROUTER_REGISTRATION_FAILED,
                    e,
                    router_engines=live_engines,
                    unconfirmed_suffix="router/dcs unregistration unconfirmed",
                )

            admitted_ids = [aid for e in live_engines if (aid := self._engine_actor_id_hex(e)) is not None]
            with self._engine_lifecycle_lock:
                if getattr(self, "_last_synced_actor_ids", None) is not None and admitted_ids:
                    self._last_synced_actor_ids.update(admitted_ids)
            logger.info(
                f"[ScaleOut][Timeline] event=admitted_in_lock "
                f"actor_ids={admitted_ids} mono_ms={time.monotonic() * 1e3:.2f}"
            )
        finally:
            await self._release_scale_out_weight_sync_lock(lock_lease)

        # Step 5: Create or use existing EngineGroup
        if engine_group is None:
            engine_group = EngineGroup(
                args=self.args,
                pg=None,  # External mode doesn't need placement group
                is_policy_engine=srv is self.server,
                all_engines=engines,
                engine_init_records={
                    i: _EngineInitRecord(
                        ref,
                        router_url=engine_worker_urls.get(eng),
                        router_cleanup=RouterWorkerCleanup(aid)
                        if (aid := self._engine_actor_id_hex(eng)) is not None
                        else None,
                    )
                    for i, (eng, ref) in enumerate(engine_init_pairs or [])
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
        srv.engine_groups.append(engine_group)
        engine_group.num_new_engines = 0

        # Step 7: Register health monitor
        if self.args.use_fault_tolerance and not getattr(self.args, "inference_recovery", False):
            on_actor_dead = (
                engine_group.cleanup_confirmed_dead_engine if engine_group.uses_elastic_registry_cleanup() else None
            )
            monitor = RolloutHealthMonitor(engine_group, self.args, on_actor_dead=on_actor_dead)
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

    @staticmethod
    def _engine_actor_id_hex(engine: Any) -> str | None:
        hex_fn = getattr(getattr(engine, "_actor_id", None), "hex", None)
        val = hex_fn() if callable(hex_fn) else None
        return val if isinstance(val, str) else None

    @staticmethod
    def _parse_version_rank(version: str) -> int | None:
        stripped = str(version).strip().lstrip("vV")
        return int(stripped) if stripped.isdigit() else None

    @classmethod
    def _versions_match(cls, v1: str | int | None, v2: str | int | None) -> bool:
        if v1 is None or v2 is None:
            return False
        r1, r2 = cls._parse_version_rank(str(v1)), cls._parse_version_rank(str(v2))
        return (r1 == r2) if (r1 is not None and r2 is not None) else (str(v1).strip() == str(v2).strip())

    def _get_healthy_seed_engines(self, model_name: str = "default") -> list:
        """Return healthy seed engines preferring initial engines and filtering
        out replicas that missed the latest confirmed DCS weight update."""
        srv = self._get_server(model_name)
        if srv is None or getattr(self, "_synced_recipients_confirmed", True) is False:
            return []
        last_synced = getattr(self, "_last_synced_actor_ids", None)
        last_synced_ver = getattr(self, "_last_synced_weight_version", None)
        all_versioned: list[tuple[Any, str, bool]] = []
        for group in srv.engine_groups:
            is_initial = not group.is_scaled_out
            for engine in group.engines:
                if engine is not None:
                    try:
                        version = ray.get(engine.get_weight_version.remote(), timeout=5)
                        if version is not None and version != "default":
                            all_versioned.append((engine, str(version), is_initial))
                    except Exception:
                        continue
        if not all_versioned:
            return []
        numeric_ranks = [r for _, v, _ in all_versioned if (r := self._parse_version_rank(v)) is not None]
        max_rank = max(numeric_ranks) if numeric_ranks else None
        candidates: list[tuple[Any, bool]] = []
        for engine, version, is_initial in all_versioned:
            rank_val = self._parse_version_rank(version)
            if max_rank is not None and rank_val is not None and rank_val != max_rank:
                continue
            if last_synced is not None:
                actor_hex = self._engine_actor_id_hex(engine)
                if (last_synced_ver is not None and not self._versions_match(version, last_synced_ver)) or (
                    actor_hex not in last_synced
                ):
                    continue
            candidates.append((engine, is_initial))
        return [e for e, init in candidates if init] + [e for e, init in candidates if not init]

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

    def _release_scale_out_lifecycle_owner(self) -> None:
        with self._engine_lifecycle_lock:
            self._active_scale_out_weight_syncs = max(0, self._active_scale_out_weight_syncs - 1)

    async def _release_scale_out_weight_sync_lock(self, lock_lease: dict[str, bool] | None = None) -> None:
        """Release the per-call scale-out lifecycle owner and distributed
        _weight_sync_lock held across weight sync and DCS/Router admission."""
        if not lock_lease:
            return
        try:
            if lock_lease.get("owner_acquired"):
                lock_lease["owner_acquired"] = False
                self._release_scale_out_lifecycle_owner()
        finally:
            if lock_lease.get("lock_acquired"):
                lock_lease["lock_acquired"] = False
                ray.get(self._weight_sync_lock.release.remote())
                logger.info(f"[ScaleOut][Timeline] event=lock_released mono_ms={time.monotonic() * 1e3:.2f}")

    @staticmethod
    def _delete_dcs_node_http(coord_url: str, rank: int, actor_id: str) -> bool:
        try:
            response = requests.delete(
                f"{coord_url}/unregister",
                params={"role": "rollout", "rank": rank, "actor_id": actor_id},
                timeout=3.0,
            )
            if response.status_code != 404 or response.json() != {"detail": "Node not found"}:
                response.raise_for_status()
            return True
        except Exception as error:
            logger.warning(
                "Failed to unregister rollout rank %s (actor_id=%s) from DCS (%s)",
                rank,
                actor_id,
                type(error).__name__,
            )
            return False

    def _unregister_dcs_by_actor_id(
        self,
        engine: Any,
        *,
        engine_group: EngineGroup | None = None,
        fallback_rank: int | None = None,
    ) -> bool | None:
        """Directly confirm DCS removal by ``(role='rollout', rank,
        actor_id)``."""
        actor_id = self._engine_actor_id_hex(engine)
        if engine_group is not None and actor_id:
            for slot, record in (getattr(engine_group, "engine_init_records", None) or {}).items():
                if getattr(getattr(record, "router_cleanup", None), "actor_id", None) == actor_id and callable(
                    getattr(engine_group, "unregister_elastic_dcs", None)
                ):
                    return bool(engine_group.unregister_elastic_dcs(slot, record))
        coord_url = str(getattr(getattr(self, "args", None), "coordinator_url", "") or "").rstrip("/")
        if not coord_url or not actor_id or fallback_rank is None:
            return None
        return self._delete_dcs_node_http(coord_url, fallback_rank, actor_id)

    def _reconcile_pending_failed_dcs_revocations(self) -> bool:
        """Retry direct DCS unregistration for quarantined scale-out
        failures."""
        pending = getattr(self, "_pending_failed_dcs_revocations", None)
        if not pending:
            return True
        coord_url = str(getattr(getattr(self, "args", None), "coordinator_url", "") or "").rstrip("/")
        for (rank, actor_id), engine_group in list(pending.items()):
            confirmed = False
            if engine_group is not None:
                for slot, record in (getattr(engine_group, "engine_init_records", None) or {}).items():
                    if getattr(getattr(record, "router_cleanup", None), "actor_id", None) == actor_id and callable(
                        getattr(engine_group, "unregister_elastic_dcs", None)
                    ):
                        confirmed = bool(engine_group.unregister_elastic_dcs(slot, record))
                        break
            if not confirmed and coord_url and actor_id:
                confirmed = self._delete_dcs_node_http(coord_url, rank, actor_id)
            if confirmed:
                pending.pop((rank, actor_id), None)
        return not pending

    def _pause_external_worker_direct(self, worker_url: str, timeout: float = 3.0) -> bool:
        """Pause generation directly on a remote SGLang HTTP server."""
        if not worker_url:
            return False
        base = worker_url.rstrip("/")
        headers = get_engine_admin_headers(getattr(self, "args", None))
        paused = False
        try:
            resp = requests.post(f"{base}/pause_generation", json={}, headers=headers, timeout=timeout)
            resp.raise_for_status()
            paused = True
        except Exception as exc:
            logger.warning("Direct /pause_generation to external worker %s failed (%s)", base, type(exc).__name__)
        try:
            requests.post(f"{base}/abort_request", json={"abort_all": True}, headers=headers, timeout=timeout)
        except Exception:
            pass
        return paused

    @staticmethod
    def _direct_unregister_worker_from_router(
        router_url: str,
        worker_url: str,
        *,
        actor_id: str | None = None,
        timeout: float = 5.0,
    ) -> bool:
        """Remove ``worker_url`` directly from Router and confirm absence in
        ``GET /workers``."""
        if not router_url or not worker_url:
            return True
        router_base = router_url.rstrip("/")
        normalized_url = router_worker_base_url(worker_url)
        deadline = time.monotonic() + max(1.0, timeout)

        def _matches_target(w: Any) -> bool:
            if not isinstance(w, dict) or router_worker_base_url(str(w.get("url", ""))) != normalized_url:
                return False
            meta = w.get("metadata")
            owner_id = meta.get("relax_actor_id") if isinstance(meta, dict) else None
            return not (actor_id and owner_id and owner_id != actor_id)

        try:
            list_resp = requests.get(f"{router_base}/workers", timeout=min(3.0, max(1.0, deadline - time.monotonic())))
            list_resp.raise_for_status()
            matching = [w for w in list_resp.json().get("workers", []) if _matches_target(w)]
            if not matching:
                return True
            for worker in matching:
                worker_id = worker.get("id")
                if worker_id is None or str(worker_id) == "":
                    return False
                del_resp = requests.delete(
                    f"{router_base}/workers/{quote(str(worker_id), safe='')}",
                    timeout=min(3.0, max(1.0, deadline - time.monotonic())),
                )
                if del_resp.status_code != 404:
                    del_resp.raise_for_status()
            while True:
                verify_resp = requests.get(
                    f"{router_base}/workers",
                    timeout=min(3.0, max(0.5, deadline - time.monotonic())),
                )
                verify_resp.raise_for_status()
                if not any(_matches_target(w) for w in verify_resp.json().get("workers", [])):
                    return True
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.2)
        except Exception as exc:
            logger.warning(
                "Direct Router worker removal for %s at %s failed (%s)",
                normalized_url,
                router_base,
                type(exc).__name__,
            )
            return False

    @staticmethod
    def _record_worker_url(record: Any) -> str | None:
        val = getattr(record, "value", None)
        if isinstance(val, dict) and isinstance(val.get("url"), str) and val["url"]:
            return val["url"]
        for attr in ("router_url", "worker_url"):
            url = getattr(record, attr, None)
            if isinstance(url, str) and url:
                return url
        return None

    def _active_admitted_worker_owners(self) -> dict[str, set[str | None]]:
        owners: dict[str, set[str | None]] = {}
        for srv in (getattr(self, "servers", None) or {}).values():
            for grp in getattr(srv, "engine_groups", ()):
                for record in (getattr(grp, "engine_init_records", None) or {}).values():
                    url = self._record_worker_url(record)
                    if url:
                        aid = getattr(getattr(record, "router_cleanup", None), "actor_id", None)
                        owners.setdefault(router_worker_base_url(url), set()).add(aid)
                for eng in getattr(grp, "all_engines", ()):
                    if (
                        eng is not None
                        and isinstance((url_attr := getattr(eng, "worker_url", None)), str)
                        and url_attr
                    ):
                        owners.setdefault(router_worker_base_url(url_attr), set()).add(self._engine_actor_id_hex(eng))
            if callable(getattr(self, "_collect_existing_engine_addrs", None)):
                for addr in self._collect_existing_engine_addrs(srv):
                    owners.setdefault(router_worker_base_url(f"http://{addr}"), set()).add(None)
        return owners

    def _reconcile_pending_failed_router_removals(self) -> bool:
        """Retry direct Router unregistration for quarantined external scale-
        out workers without pausing or deleting any URL currently owned by an
        active admitted replica."""
        pending = getattr(self, "_pending_failed_router_removals", None)
        if not pending:
            return True
        active_owners = self._active_admitted_worker_owners()
        for (router_url, worker_url), meta in list(pending.items()):
            actor_id = meta.get("actor_id") if isinstance(meta, dict) else None
            norm_url = router_worker_base_url(worker_url)
            live_owner_ids = active_owners.get(norm_url, set())
            if live_owner_ids and (
                actor_id is None
                or any(oid is not None and oid != actor_id for oid in live_owner_ids)
                or live_owner_ids == {None}
            ):
                pending.pop((router_url, worker_url), None)
                continue
            self._pause_external_worker_direct(worker_url, timeout=2.0)
            if self._direct_unregister_worker_from_router(
                router_url,
                worker_url,
                actor_id=actor_id,
                timeout=3.0,
            ):
                pending.pop((router_url, worker_url), None)
        return not pending

    def _resolve_engine_worker_url(
        self,
        engine: Any,
        *,
        engine_group: EngineGroup | None = None,
        engine_worker_urls: Mapping[Any, str] | None = None,
    ) -> str | None:
        if engine_worker_urls and engine in engine_worker_urls:
            return engine_worker_urls[engine]
        actor_id = self._engine_actor_id_hex(engine)
        if engine_group is not None:
            for record in (getattr(engine_group, "engine_init_records", None) or {}).values():
                cleanup = getattr(record, "router_cleanup", None)
                if actor_id and getattr(cleanup, "actor_id", None) == actor_id:
                    url = self._record_worker_url(record)
                    if url:
                        return url
        return None

    async def _confirm_partial_admission_rollback(
        self,
        *,
        dcs_engines: Sequence[Any],
        router_engines: Sequence[Any],
        engine_group: EngineGroup | None = None,
        rank_offset: int = 0,
        engine_ranks: Mapping[Any, int] | None = None,
        engine_worker_urls: Mapping[Any, str] | None = None,
        router_ip: str | None = None,
        router_port: int | None = None,
        external_mode: bool = False,
    ) -> bool:
        """Unregister partially admitted targets from Router and DCS inside
        ``_weight_sync_lock`` and quarantine any unconfirmed revocations."""
        is_external = bool(external_mode or getattr(getattr(self, "args", None), "rollout_external", False))
        eff_router_ip = (
            router_ip
            or getattr(engine_group, "router_ip", None)
            or getattr(getattr(self, "args", None), "sglang_router_ip", None)
        )
        eff_router_port = (
            router_port
            or getattr(engine_group, "router_port", None)
            or getattr(getattr(self, "args", None), "sglang_router_port", None)
        )
        router_url = (
            f"http://{_wrap_ipv6(eff_router_ip)}:{eff_router_port}" if eff_router_ip and eff_router_port else ""
        )

        if is_external:
            for engine in dict.fromkeys(e for e in (*router_engines, *dcs_engines) if e is not None):
                pause_remote = getattr(getattr(engine, "pause_generation", None), "remote", None)
                paused_via_actor = False
                if callable(pause_remote):
                    try:
                        pref = pause_remote()
                        if hasattr(pref, "__await__"):
                            await asyncio.wait_for(pref, timeout=5)
                        paused_via_actor = True
                    except Exception as exc:
                        logger.warning(f"[ScaleOut] External rollback pause_generation RPC failed: {exc}")
                w_url = self._resolve_engine_worker_url(
                    engine, engine_group=engine_group, engine_worker_urls=engine_worker_urls
                )
                if not paused_via_actor and w_url:
                    self._pause_external_worker_direct(w_url, timeout=3.0)

        all_confirmed = True
        for engine in router_engines:
            w_url = self._resolve_engine_worker_url(
                engine, engine_group=engine_group, engine_worker_urls=engine_worker_urls
            )
            actor_id = self._engine_actor_id_hex(engine)
            unreg_router_remote = getattr(getattr(engine, "unregister_from_router", None), "remote", None)
            confirmed = False
            if callable(unreg_router_remote):
                for _ in range(2):
                    try:
                        try:
                            ref = unreg_router_remote(wait_for_removal=True)
                        except TypeError:
                            ref = unreg_router_remote()
                        res = await asyncio.wait_for(ref, timeout=15) if hasattr(ref, "__await__") else ref
                        if res is True or (isinstance(res, dict) and res.get("success") is True):
                            confirmed = True
                            break
                    except Exception as exc:
                        logger.warning(f"[ScaleOut] Router rollback unregister attempt failed: {exc}")
            elif not w_url or not router_url:
                continue

            if not confirmed and router_url and w_url:
                confirmed = self._direct_unregister_worker_from_router(
                    router_url, w_url, actor_id=actor_id, timeout=5.0
                )
            if not confirmed:
                logger.error("[ScaleOut] Could not confirm Router unregistration during partial admission rollback")
                all_confirmed = False
                if is_external and w_url:
                    self._pause_external_worker_direct(w_url, timeout=3.0)
                    if router_url:
                        with self._engine_lifecycle_lock:
                            pending_router = getattr(self, "_pending_failed_router_removals", None)
                            if pending_router is None:
                                pending_router = {}
                                self._pending_failed_router_removals = pending_router
                            pending_router[(router_url, router_worker_base_url(w_url))] = {"actor_id": actor_id}

        nodes_per_engine = max(1, getattr(engine_group, "nodes_per_engine", 1))
        base_rank = getattr(engine_group, "rank_offset", rank_offset) if engine_group is not None else rank_offset
        group_all_engines = list(getattr(engine_group, "all_engines", None) or ()) if engine_group is not None else []
        for idx, engine in enumerate(dcs_engines):
            if engine_ranks and engine in engine_ranks:
                fallback_rank = int(engine_ranks[engine])
            elif group_all_engines and engine in group_all_engines:
                fallback_rank = base_rank + group_all_engines.index(engine)
            else:
                fallback_rank = base_rank + idx * nodes_per_engine
            actor_id = self._engine_actor_id_hex(engine)
            unreg_dcs_remote = getattr(getattr(engine, "unregister_dcs", None), "remote", None)

            engine_stopped_registering = not callable(unreg_dcs_remote)
            engine_unreg_ok = False
            if callable(unreg_dcs_remote):
                try:
                    ref = unreg_dcs_remote()
                    res = await asyncio.wait_for(ref, timeout=10) if hasattr(ref, "__await__") else ref
                    engine_stopped_registering = True
                    engine_unreg_ok = res is True or (
                        res is not False
                        and res is not None
                        and not (isinstance(res, dict) and res.get("success") is False)
                    )
                except Exception as exc:
                    logger.warning(f"[ScaleOut] Engine-side unregister_dcs failed on rank {fallback_rank}: {exc}")
                    shutdown_fn = getattr(getattr(engine, "shutdown", None), "remote", None)
                    if callable(shutdown_fn):
                        try:
                            sref = shutdown_fn()
                            if hasattr(sref, "__await__"):
                                await asyncio.wait_for(sref, timeout=5)
                            engine_stopped_registering = True
                        except Exception:
                            pass
                    if not engine_stopped_registering:
                        try:
                            ray.kill(engine)
                            engine_stopped_registering = True
                        except Exception:
                            pass

            direct_ok = self._unregister_dcs_by_actor_id(
                engine, engine_group=engine_group, fallback_rank=fallback_rank
            )
            confirmed = (
                engine_stopped_registering
                if direct_ok is True
                else bool(direct_ok is None and (engine_unreg_ok or not callable(unreg_dcs_remote)))
            )
            if not confirmed and engine_stopped_registering and callable(unreg_dcs_remote):
                try:
                    ref = unreg_dcs_remote()
                    res = await asyncio.wait_for(ref, timeout=5) if hasattr(ref, "__await__") else ref
                    confirmed = (
                        res is True
                        or self._unregister_dcs_by_actor_id(
                            engine, engine_group=engine_group, fallback_rank=fallback_rank
                        )
                        is True
                    )
                except Exception:
                    pass

            if not confirmed:
                logger.error(
                    f"[ScaleOut] Could not confirm DCS unregistration for rank={fallback_rank} actor_id={actor_id}"
                )
                all_confirmed = False
                try:
                    ray.kill(engine)
                except Exception:
                    pass
                with self._engine_lifecycle_lock:
                    pending = getattr(self, "_pending_failed_dcs_revocations", None)
                    if pending is None:
                        pending = {}
                        self._pending_failed_dcs_revocations = pending
                    pending[(fallback_rank, actor_id or f"unknown_rank_{fallback_rank}")] = engine_group
        return all_confirmed

    async def _wait_for_active_weight_publication(self, timeout: float) -> None:
        """Wait for an overlapping training weight publication to finish before
        evaluating seed candidates."""
        if not getattr(self, "_training_weight_updating", False):
            return
        deadline = time.monotonic() + max(1.0, timeout)
        logger.info("[ScaleOut][SeedSelect] Waiting for active DCS weight publication to finish...")
        while getattr(self, "_training_weight_updating", False) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    async def _select_and_precheck_seed_candidates(
        self,
        candidates: list[Any],
        new_engines: list[Any],
        *,
        run_precheck: bool,
        tp_size: int,
        timeout: float,
        reason_sink: list[ScaleOutFailure] | None = None,
        prior_prechecked_seed: Any = None,
    ) -> list[Any] | None:
        """Select seed candidate(s) and run Stage-1/Stage-2 NCCL precheck when
        enabled, reusing ``prior_prechecked_seed`` if it remains in
        ``candidates``."""
        if not run_precheck:
            return candidates
        if prior_prechecked_seed is not None and prior_prechecked_seed in candidates:
            return [prior_prechecked_seed]
        selected_seed = None
        selected_address = None
        for candidate in candidates:
            validated = await self._validate_seed_engine(candidate)
            if validated is not None:
                _, selected_address = validated
                selected_seed = candidate
                break
        if selected_seed is None or selected_address is None:
            logger.error("[ScaleOut][Precheck] No valid seed available")
            if reason_sink is not None:
                reason_sink.append(
                    ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL, "no valid seed available")
                )
            return None
        precheck_result = await self._run_scale_weight_sync_precheck(
            selected_seed,
            new_engines,
            master_address=selected_address,
            tp_size=tp_size,
            timeout=timeout,
        )
        if not precheck_result.success:
            logger.error("[ScaleOut][Precheck] Failed; real direct sync will not run")
            if reason_sink is not None:
                reason_sink.append(
                    precheck_result.reason or ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL)
                )
            return None
        return [selected_seed]

    async def _invoke_tent_control(
        self,
        engine: Any,
        per_rank_commands: list[dict[str, Any]],
        *,
        flush_cache: bool = False,
        weight_version: str | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any] | None:
        """Invoke ``engine.tent_seed_sync_control.remote`` if supported and
        awaitable, failing closed on in-flight timeouts or lost receipts."""
        ctrl = getattr(engine, "tent_seed_sync_control", None)
        remote_fn = getattr(ctrl, "remote", None)
        if not callable(remote_fn):
            return None
        ref = remote_fn(
            per_rank_commands,
            flush_cache=flush_cache,
            weight_version=weight_version,
            timeout=timeout,
        )
        if not hasattr(ref, "__await__"):
            return None
        op = per_rank_commands[0].get("op") if per_rank_commands else ""
        try:
            res = await asyncio.wait_for(ref, timeout=timeout + 10.0)
        except Exception as exc:
            if op in ("transfer_push", "finalize_target", "refresh_post_load") or (
                isinstance(exc, asyncio.TimeoutError) and op != "prepare_target"
            ):
                raise _WeightSyncTimeoutError(
                    f"[ScaleOut][TENT] TENT control RPC timed out or failed during {op}: {exc}"
                ) from exc
            logger.warning(f"[ScaleOut][TENT] Control RPC failed ({op}): {exc}")
            if op == "prepare_target":
                return {
                    "success": False,
                    "phase": "in_flight_uncertain",
                    "all_terminated_confirmed": False,
                    "receipt_lost": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    "ranks": [],
                }
            return None
        return res if isinstance(res, dict) else None

    async def _retire_target_tent(self, new_engine: Any, tp_size: int, timeout: float = 30.0) -> bool:
        """Best-effort retirement of target TENT memory regions; returns True
        only on confirmed deregistration."""
        try:
            res = await self._invoke_tent_control(
                new_engine,
                [{"op": "retire_target"} for _ in range(tp_size)],
                timeout=min(timeout, 30.0),
            )
            return bool(res and res.get("success") is True and res.get("all_terminated_confirmed", True))
        except Exception as exc:
            logger.warning(f"[ScaleOut][TENT] Failed to retire target TENT state: {exc}")
            return False

    async def _sync_single_engine_weights_tent(
        self,
        seed_engine: Any,
        new_engine: Any,
        engine_index: int,
        total_engines: int,
        master_address: str,
        seed_weight_version: str,
        tp_size: int,
        timeout: float,
        prepared_target_reply: dict[str, Any] | None,
    ) -> tuple[str, str]:
        """Attempt TENT one-sided weight clone from ``seed_engine`` to
        ``new_engine``, returning
        ``("tent_succeeded"|"fallback_nccl"|"layout_mismatch", detail)``."""
        from relax.backends.sglang.tent_seed_sync import TentSeedSyncPhase

        if prepared_target_reply is None or not prepared_target_reply.get("success"):
            return "fallback_nccl", "target_tent_prep_unavailable"

        async def _retire_or_raise(context: str) -> None:
            if not await self._retire_target_tent(new_engine, tp_size, timeout):
                raise _WeightSyncTimeoutError(
                    f"[ScaleOut][TENT] Could not confirm target MR retirement after {context} "
                    f"on engine {engine_index + 1}"
                )

        target_ranks = prepared_target_reply.get("ranks") or []
        if len(target_ranks) != tp_size:
            await _retire_or_raise("target tp_size mismatch")
            return "layout_mismatch", f"target tp_size={len(target_ranks)} != expected {tp_size}"

        transport_mode = str(getattr(Envs, "RELAX_SCALE_TENT_TRANSPORT", "auto") or "auto")
        seed_export = await self._invoke_tent_control(
            seed_engine,
            [
                {"op": "export_seed", "hostname": master_address, "transport_mode": transport_mode}
                for _ in range(tp_size)
            ],
            timeout=min(timeout, 60.0),
        )
        if seed_export is None or not seed_export.get("success"):
            await _retire_or_raise("seed export failure")
            seed_err = str((seed_export or {}).get("error", "unavailable"))
            if "Dynamic EPLB" in seed_err:
                return "layout_mismatch", seed_err
            return "fallback_nccl", f"seed_tent_export_failed:{seed_err}"

        seed_ranks = seed_export.get("ranks") or []
        if len(seed_ranks) != tp_size:
            await _retire_or_raise("seed tp_size mismatch")
            return "layout_mismatch", f"seed tp_size={len(seed_ranks)} != expected {tp_size}"

        for r in range(tp_size):
            s_digest = seed_ranks[r].get("layout_digest")
            t_digest = target_ranks[r].get("layout_digest")
            if not s_digest or s_digest != t_digest:
                await _retire_or_raise("layout_digest mismatch")
                return (
                    "layout_mismatch",
                    f"layout_digest mismatch on tp_rank={r} (seed={s_digest!r} != target={t_digest!r})",
                )

        t_clone0 = time.monotonic()
        xfer_timeout_s = float(min(timeout, 300.0))
        push_cmds = [
            {
                "op": "transfer_push",
                "hostname": master_address,
                "transport_mode": transport_mode,
                "peer_rank_info": target_ranks[r],
                "timeout_s": xfer_timeout_s,
            }
            for r in range(tp_size)
        ]
        push_reply = await self._invoke_tent_control(seed_engine, push_cmds, timeout=xfer_timeout_s)
        if push_reply is None:
            raise _WeightSyncTimeoutError(
                f"[ScaleOut][TENT] Missing termination receipt for transfer_push on engine {engine_index + 1}"
            )

        if not push_reply.get("success"):
            phase = push_reply.get("phase", TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN)
            terminated = bool(push_reply.get("all_terminated_confirmed", False))
            err_msg = str(push_reply.get("error") or "TENT transfer failed")
            failed_ranks = push_reply.get("failed_ranks") or []
            if phase == TentSeedSyncPhase.LAYOUT_MISMATCH:
                await _retire_or_raise("transfer layout mismatch")
                return "layout_mismatch", err_msg
            if not terminated or phase == TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN:
                raise _WeightSyncTimeoutError(
                    f"[ScaleOut][TENT] In-flight transfer state uncertain on engine {engine_index + 1} "
                    f"(failed_ranks={failed_ranks}): {err_msg}"
                )
            await _retire_or_raise(f"partial write (failed_ranks={failed_ranks})")
            logger.warning(
                f"[ScaleOut][TENT] Partial/pre-write failure on engine {engine_index + 1}/{total_engines} "
                f"(phase={phase}, failed_ranks={failed_ranks}) confirmed terminated; falling back to in-place NCCL"
            )
            return "fallback_nccl", err_msg

        fin_reply = await self._invoke_tent_control(
            new_engine,
            [{"op": "finalize_target"} for _ in range(tp_size)],
            flush_cache=True,
            weight_version=str(seed_weight_version),
            timeout=min(timeout, 60.0),
        )
        fin_ranks = (fin_reply or {}).get("ranks") or []
        if fin_reply is None or not fin_reply.get("success") or (fin_ranks and len(fin_ranks) != tp_size):
            raise _WeightSyncTimeoutError(
                f"[ScaleOut][TENT] Target finalization failed on engine {engine_index + 1}: "
                f"{(fin_reply or {}).get('error', 'missing or incomplete per-rank finalization receipt')}"
            )

        # Target MRs are now deregistered. Retry the read-only version check
        # once on timeout; if still unconfirmed, fail closed without letting a
        # second seed push to the retired addresses.
        post_target_ver = None
        post_seed_ver = None
        last_ver_err: Exception | None = None
        for _ in range(2):
            try:
                post_target_ver = await asyncio.wait_for(new_engine.get_weight_version.remote(), timeout=10.0)
                post_seed_ver = await asyncio.wait_for(seed_engine.get_weight_version.remote(), timeout=10.0)
                last_ver_err = None
                break
            except Exception as exc:
                last_ver_err = exc
        if last_ver_err is not None:
            raise _WeightSyncTimeoutError(
                f"[ScaleOut][TENT] Could not confirm post-clone weight version on engine {engine_index + 1} "
                f"after target finalization: {last_ver_err}"
            ) from last_ver_err
        if str(post_target_ver) != str(seed_weight_version) or str(post_seed_ver) != str(seed_weight_version):
            raise _WeightSyncTimeoutError(
                f"[ScaleOut][TENT] Post-clone version mismatch on engine {engine_index + 1}: "
                f"expected={seed_weight_version}, seed={post_seed_ver}, target={post_target_ver}"
            )
        elapsed_ms = (time.monotonic() - t_clone0) * 1e3
        logger.info(
            f"[ScaleOut][Timeline] event=clone_done backend=tent engine={engine_index + 1}/{total_engines} "
            f"actor={self._engine_actor_id_hex(new_engine)} weight_version={seed_weight_version} "
            f"clone_ms={elapsed_ms:.2f} mono_ms={time.monotonic() * 1e3:.2f}"
        )
        return "tent_succeeded", ""

    async def _sync_target_from_seed(
        self,
        *,
        seed_engine: Any,
        new_engine: Any,
        engine_index: int,
        total_engines: int,
        master_address: str,
        seed_weight_version: str,
        tp_size: int,
        timeout: float,
        prepared_tent_targets: dict[int, dict[str, Any]],
    ) -> tuple[bool, str, bool, str]:
        """Install ``seed_weight_version`` from ``seed_engine`` onto
        ``new_engine`` via TENT or in-place NCCL fallback."""
        if engine_index in prepared_tent_targets:
            prep_reply = prepared_tent_targets.get(engine_index)
            tent_status, tent_detail = await self._sync_single_engine_weights_tent(
                seed_engine=seed_engine,
                new_engine=new_engine,
                engine_index=engine_index,
                total_engines=total_engines,
                master_address=master_address,
                seed_weight_version=seed_weight_version,
                tp_size=tp_size,
                timeout=timeout,
                prepared_target_reply=prep_reply,
            )
            # In all terminal TENT outcomes (success, layout mismatch, or
            # confirmed-retired fallback to NCCL), the prepared target MRs have
            # been retired and must never be reused by another seed.
            prepared_tent_targets.pop(engine_index, None)
            if tent_status == "tent_succeeded":
                return True, "tent", False, ""
            if tent_status == "layout_mismatch":
                logger.error(
                    f"[ScaleOut][TENT] Layout mismatch on engine {engine_index + 1}: {tent_detail}; "
                    "not falling back to NCCL"
                )
                return False, "tent", False, tent_detail

        nccl_ok = await self._sync_single_engine_weights(
            seed_engine=seed_engine,
            new_engine=new_engine,
            engine_index=engine_index,
            total_engines=total_engines,
            master_address=master_address,
            tp_size=tp_size,
            timeout=timeout,
        )
        return nccl_ok, "nccl", not nccl_ok, ""

    async def _sync_weights_from_seed_engine(
        self,
        new_engines: list,
        timeout: float = 180.0,
        model_name: str = "default",
        run_precheck: bool = False,
        reason_sink: list[ScaleOutFailure] | None = None,
        lock_lease: dict[str, bool] | None = None,
        allow_tent: bool = True,
    ) -> bool:
        if not new_engines:
            logger.info("[ScaleOut][WeightSync] No new engines to sync")
            return True

        def _record(failure: ScaleOutFailure) -> None:
            if reason_sink is not None:
                reason_sink.append(failure)

        logger.info(
            f"[ScaleOut][Timeline] event=weight_sync_start engines={len(new_engines)} "
            f"mono_ms={time.monotonic() * 1e3:.2f}"
        )

        await self._wait_for_active_weight_publication(timeout)
        seed_candidates = self._get_healthy_seed_engines(model_name)
        if not seed_candidates:
            logger.warning("[ScaleOut][WeightSync] No healthy seed engines found, weight sync failed")
            _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "no healthy seed engine"))
            return False

        pp_size = max(self.args.sglang_pp_size, 1)
        rollout_gpus_per_engine = max(self.args.rollout_num_gpus_per_engine, 1)
        tp_size = max(rollout_gpus_per_engine // pp_size, 1)

        sync_succeeded = False
        scale_out_owner_acquired = False
        weight_sync_lock_acquired = False
        prepared_tent_targets: dict[int, dict[str, Any]] = {}
        tent_synced_indices: set[int] = set()
        nccl_synced_versions: dict[int, str] = {}

        async def _engine_hostname(eng: Any) -> str:
            from urllib.parse import urlparse

            try:
                url = await asyncio.wait_for(eng.get_url.remote(), timeout=5.0)
                return (urlparse(url).hostname if url else None) or "127.0.0.1"
            except Exception:
                return "127.0.0.1"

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
                    if not has_draining_elastic_group:
                        self._active_scale_out_weight_syncs += 1
                        scale_out_owner_acquired = True
                        break
                if time.monotonic() >= owner_deadline:
                    _record(
                        ScaleOutFailure(
                            ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                            "timed out waiting for elastic removal",
                        )
                    )
                    return False
                await asyncio.sleep(0.5)

            # Pause generation on all new engines before taking _weight_sync_lock
            # so out-of-lock precheck / TENT MR preparation never contends with
            # Actor weight publication.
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
                        _record(
                            ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "could not pause new engines")
                        )
                        return False
                except Exception as e:
                    logger.warning(f"[ScaleOut][WeightSync] Failed to pause new engines: {e}")
                    _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, f"pause error: {e}"))
                    return False

            # Out-of-lock TENT target preparation (memory_snapshot segment registration).
            from relax.backends.sglang.tent_seed_sync import resolve_scale_weight_sync_backend

            existing_admitted_engines = {
                eng
                for srv in (getattr(self, "servers", None) or {}).values()
                for grp in getattr(srv, "engine_groups", ())
                for eng in getattr(grp, "all_engines", ())
                if eng is not None
            }
            is_new_admission = allow_tent and not any(
                engine in existing_admitted_engines for engine in new_engines if engine is not None
            )
            scale_backend = (
                resolve_scale_weight_sync_backend(getattr(self, "args", None)) if is_new_admission else "nccl"
            )
            transport_mode = str(getattr(Envs, "RELAX_SCALE_TENT_TRANSPORT", "auto") or "auto")
            if scale_backend in ("auto", "tent"):
                for idx, engine in enumerate(new_engines):
                    if engine is None:
                        continue
                    target_host = await _engine_hostname(engine)
                    prep_reply = await self._invoke_tent_control(
                        engine,
                        [
                            {"op": "prepare_target", "hostname": target_host, "transport_mode": transport_mode}
                            for _ in range(tp_size)
                        ],
                        timeout=min(timeout, 60.0),
                    )
                    if prep_reply is not None:
                        if prep_reply.get("success") is True:
                            prepared_tent_targets[idx] = prep_reply
                        elif not prep_reply.get("loader_unavailable", False):
                            prep_err = str(prep_reply.get("error") or "")
                            if "Dynamic EPLB" in prep_err:
                                await self._retire_target_tent(engine, tp_size, timeout)
                                _record(
                                    ScaleOutFailure(
                                        ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                                        prep_err,
                                    )
                                )
                                return False
                            if not await self._retire_target_tent(engine, tp_size, timeout):
                                logger.error(
                                    f"[ScaleOut][TENT] Could not confirm target MR retirement after failed "
                                    f"prepare_target on engine {idx + 1}"
                                )
                                _record(
                                    ScaleOutFailure(
                                        ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                                        "could not retire partially prepared target TENT state",
                                    )
                                )
                                return False
                if prepared_tent_targets and seed_candidates:
                    warm_seed = seed_candidates[0]
                    seed_host = await _engine_hostname(warm_seed)
                    per_rank_peer_sids: list[list[str]] = [[] for _ in range(tp_size)]
                    for prep in prepared_tent_targets.values():
                        t_ranks = prep.get("ranks") or []
                        if len(t_ranks) == tp_size:
                            for r in range(tp_size):
                                sid = t_ranks[r].get("session_id")
                                if sid:
                                    per_rank_peer_sids[r].append(sid)
                    await self._invoke_tent_control(
                        warm_seed,
                        [
                            {
                                "op": "export_seed",
                                "hostname": seed_host,
                                "transport_mode": transport_mode,
                                "warmup_peer_session_ids": per_rank_peer_sids[r],
                            }
                            for r in range(tp_size)
                        ],
                        timeout=min(timeout, 60.0),
                    )
                if prepared_tent_targets:
                    logger.info(
                        f"[ScaleOut][Timeline] event=tent_prep_done prepared={len(prepared_tent_targets)} "
                        f"mono_ms={time.monotonic() * 1e3:.2f}"
                    )

            # When TENT targets are prepared, run Stage-1 + Stage-2 NCCL precheck
            # before taking _weight_sync_lock so the probe subprocess does not
            # block Actor weight publication.
            out_of_lock_prechecked_seed = None
            if run_precheck and prepared_tent_targets:
                prechecked = await self._select_and_precheck_seed_candidates(
                    seed_candidates,
                    new_engines,
                    run_precheck=True,
                    tp_size=tp_size,
                    timeout=timeout,
                    reason_sink=reason_sink,
                )
                if not prechecked:
                    return False
                seed_candidates = prechecked
                out_of_lock_prechecked_seed = prechecked[0]

            # Prevent Actor-side DCS weight sync from overlapping with this
            # remote instance sync. If an Actor DCS publication has already set
            # _training_weight_updating=True before reaching _weight_sync_lock,
            # release _weight_sync_lock immediately, wait for the publication to
            # finish, and re-acquire so Actor and scale-out never deadlock.
            logger.info(f"[ScaleOut][Timeline] event=lock_wait_start mono_ms={time.monotonic() * 1e3:.2f}")
            lock_deadline = time.monotonic() + max(1.0, timeout)
            while True:
                while not weight_sync_lock_acquired:
                    weight_sync_lock_acquired = await asyncio.to_thread(
                        ray.get, self._weight_sync_lock.acquire.remote()
                    )
                    if not weight_sync_lock_acquired:
                        if time.monotonic() >= lock_deadline:
                            _record(
                                ScaleOutFailure(
                                    ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                                    "timed out acquiring weight sync lock",
                                )
                            )
                            return False
                        await asyncio.sleep(0.5)
                if not getattr(self, "_training_weight_updating", False):
                    break
                logger.info(
                    "[ScaleOut][SeedSelect] Releasing weight sync lock to let active DCS weight publication finish..."
                )
                weight_sync_lock_acquired = False
                await asyncio.to_thread(ray.get, self._weight_sync_lock.release.remote())
                remaining_wait = max(0.0, lock_deadline - time.monotonic())
                if remaining_wait <= 0.0:
                    _record(
                        ScaleOutFailure(
                            ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                            "timed out waiting for active weight publication",
                        )
                    )
                    return False
                await self._wait_for_active_weight_publication(remaining_wait)
                if getattr(self, "_training_weight_updating", False):
                    _record(
                        ScaleOutFailure(
                            ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                            "timed out waiting for active weight publication",
                        )
                    )
                    return False
            logger.info(f"[ScaleOut][Timeline] event=lock_acquired mono_ms={time.monotonic() * 1e3:.2f}")

            in_lock_candidates = self._get_healthy_seed_engines(model_name)
            if not in_lock_candidates:
                logger.error("[ScaleOut][WeightSync] No healthy seed engines available inside weight sync lock")
                _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "no healthy seed engine in lock"))
                return False
            checked_candidates = await self._select_and_precheck_seed_candidates(
                in_lock_candidates,
                new_engines,
                run_precheck=run_precheck,
                tp_size=tp_size,
                timeout=timeout,
                reason_sink=reason_sink,
                prior_prechecked_seed=out_of_lock_prechecked_seed,
            )
            if not checked_candidates:
                return False
            seed_candidates = checked_candidates

            start_time = time.time()
            pending_engines = [(i, e) for i, e in enumerate(new_engines) if e is not None]
            synced_indices: set[int] = set()
            layout_mismatch_details: dict[int, str] = {}
            total_live = len(pending_engines)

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

                logger.info(
                    f"[ScaleOut][WeightSync] Using seed candidate {seed_idx} "
                    f"(version={seed_weight_version}) for {len(pending_engines)} engine(s)"
                )

                max_concurrent = getattr(self.args, "scale_out_max_concurrent_weight_syncs", 4)
                semaphore = asyncio.Semaphore(max_concurrent)
                remaining = max(30.0, timeout - (time.time() - start_time))

                async def _sync_one(
                    idx,
                    engine,
                    _seed=seed_engine,
                    _addr=master_address,
                    _ver=str(seed_weight_version),
                    _rem=remaining,
                ):
                    async with semaphore:
                        ok, backend_used, can_retry, detail = await self._sync_target_from_seed(
                            seed_engine=_seed,
                            new_engine=engine,
                            engine_index=idx,
                            total_engines=len(new_engines),
                            master_address=_addr,
                            seed_weight_version=_ver,
                            tp_size=tp_size,
                            timeout=_rem,
                            prepared_tent_targets=prepared_tent_targets,
                        )
                        if ok and backend_used == "tent":
                            tent_synced_indices.add(idx)
                        elif ok and backend_used == "nccl":
                            nccl_synced_versions[idx] = _ver
                        elif not ok and not can_retry:
                            layout_mismatch_details[idx] = detail
                        return ok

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
                        if i not in layout_mismatch_details:
                            next_pending.append((i, e))
                    else:
                        synced_indices.add(i)
                pending_engines = next_pending

                if layout_mismatch_details:
                    first_detail = next((d for d in layout_mismatch_details.values() if d), "")
                    msg = f"layout_mismatch: {first_detail}" if first_detail else "layout_mismatch"
                    _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, msg))
                    break

                if pending_engines:
                    logger.info(
                        f"[ScaleOut][WeightSync] {len(pending_engines)} engine(s) failed "
                        f"with seed {seed_idx}, trying next candidate"
                    )

            success_count = len(synced_indices)

            if success_count == 0 and total_live > 0:
                logger.warning("[ScaleOut][WeightSync] Failed to sync any engines")
                _record(
                    ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, "NCCL sync failed for all engines")
                )
                return False

            if success_count != total_live:
                _record(
                    ScaleOutFailure(
                        ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, f"only {success_count}/{total_live} engines synced"
                    )
                )
                return False

            # Refresh post-load derived inference weights (e.g. MLA w_kc/w_vc),
            # shared draft heads, CUDA graphs, KV cache flush, and weight_version
            # commit on all NCCL-cloned targets via a single collective RPC when
            # tent_seed_sync_loader is installed, falling back to separate
            # flush_cache + update_weight_version RPCs only when unavailable.
            nccl_refresh_targets = [
                (idx, engine)
                for idx, engine in enumerate(new_engines)
                if engine is not None and idx not in tent_synced_indices
            ]
            fallback_flush_targets: list[tuple[int, Any]] = []
            if nccl_refresh_targets:
                refresh_cmds = [{"op": "refresh_post_load"} for _ in range(tp_size)]
                refresh_results = await asyncio.gather(
                    *[
                        self._invoke_tent_control(
                            engine,
                            refresh_cmds,
                            flush_cache=True,
                            weight_version=nccl_synced_versions.get(idx),
                            timeout=30.0,
                        )
                        for idx, engine in nccl_refresh_targets
                    ],
                    return_exceptions=True,
                )
                for (idx, engine), res in zip(nccl_refresh_targets, refresh_results):
                    if isinstance(res, Exception):
                        logger.warning(f"[ScaleOut][WeightSync] Post-load refresh raised on engine {idx}: {res}")
                        _record(
                            ScaleOutFailure(
                                ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                                f"post_load_weights refresh failed: {res}",
                            )
                        )
                        return False
                    if isinstance(res, dict) and res.get("success") is True:
                        continue
                    if isinstance(res, dict) and res.get("success") is False and not res.get("loader_unavailable"):
                        err = res.get("error") or "post_load_weights refresh failed"
                        logger.warning(f"[ScaleOut][WeightSync] Post-load refresh failed on engine {idx}: {err}")
                        _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, str(err)))
                        return False
                    fallback_flush_targets.append((idx, engine))

            if fallback_flush_targets:
                logger.info("[ScaleOut][WeightSync] Flushing cache on new engines")
                try:
                    flush_results = await asyncio.wait_for(
                        asyncio.gather(
                            *[engine.flush_cache.remote() for _, engine in fallback_flush_targets],
                            return_exceptions=True,
                        ),
                        timeout=30,
                    )
                    flush_errors = [
                        res
                        for res in flush_results
                        if isinstance(res, Exception)
                        or res is False
                        or (isinstance(res, dict) and res.get("success") is False)
                    ]
                    if flush_errors:
                        logger.warning(
                            f"[ScaleOut][WeightSync] Failed to flush cache on {len(flush_errors)} engine(s)"
                        )
                        _record(
                            ScaleOutFailure(
                                ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                                "failed to flush cache on new engines",
                            )
                        )
                        return False
                except Exception as e:
                    logger.warning(f"[ScaleOut][WeightSync] Flush cache failed on new engines: {e}")
                    _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, f"flush_cache error: {e}"))
                    return False

                for idx, engine in fallback_flush_targets:
                    target_ver = nccl_synced_versions.get(idx)
                    upd_remote = getattr(getattr(engine, "update_weight_version", None), "remote", None)
                    if not target_ver or not callable(upd_remote):
                        continue
                    try:
                        ver_ref = upd_remote(target_ver)
                        if hasattr(ver_ref, "__await__"):
                            ver_res = await asyncio.wait_for(ver_ref, timeout=30.0)
                            if ver_res is False or (isinstance(ver_res, dict) and ver_res.get("success") is False):
                                err = (
                                    ver_res.get("message") or ver_res.get("error") or "update_weight_version failed"
                                    if isinstance(ver_res, dict)
                                    else "update_weight_version returned False"
                                )
                                raise RuntimeError(str(err))
                    except Exception as e:
                        logger.warning(f"[ScaleOut][WeightSync] Failed to commit weight_version on engine {idx}: {e}")
                        _record(
                            ScaleOutFailure(
                                ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                                f"update_weight_version error: {e}",
                            )
                        )
                        return False

            logger.info(f"[ScaleOut][WeightSync] Weight sync completed: {success_count}/{total_live} engines synced")

            # Resume generation inside _weight_sync_lock; when called from
            # _finalize_engines (hold_lock_on_success=True), keep the lock held
            # so _finalize_engines completes DCS and Router admission before release.
            logger.info("[ScaleOut][WeightSync] Resuming generation on new engines...")
            resume_refs = [engine.continue_generation.remote() for engine in new_engines if engine is not None]
            if resume_refs:
                try:
                    resume_results = await asyncio.wait_for(
                        asyncio.gather(*resume_refs, return_exceptions=True),
                        timeout=30,
                    )
                    resume_errors = [
                        res
                        for res in resume_results
                        if isinstance(res, Exception)
                        or res is False
                        or (isinstance(res, dict) and res.get("success") is False)
                    ]
                    if resume_errors:
                        logger.warning(f"[ScaleOut][WeightSync] Failed to resume {len(resume_errors)} new engine(s)")
                        _record(
                            ScaleOutFailure(
                                ScaleOutFailureCategory.WEIGHT_SYNC_FAILED,
                                "could not resume new engines",
                            )
                        )
                        return False
                except Exception as e:
                    logger.warning(f"[ScaleOut][WeightSync] Failed to resume new engines: {e}")
                    _record(ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED, f"resume error: {e}"))
                    return False
            sync_succeeded = True

            if lock_lease is not None:
                lock_lease["owner_acquired"] = scale_out_owner_acquired
                lock_lease["lock_acquired"] = weight_sync_lock_acquired
                scale_out_owner_acquired = False
                weight_sync_lock_acquired = False

            return True

        finally:
            try:
                for idx in list(prepared_tent_targets):
                    if idx not in tent_synced_indices and idx < len(new_engines) and new_engines[idx] is not None:
                        try:
                            await self._retire_target_tent(new_engines[idx], tp_size, timeout=10.0)
                        except Exception:
                            pass
                if not sync_succeeded:
                    logger.warning("[ScaleOut][WeightSync] Keeping failed new engines paused for rollback")
            finally:
                if scale_out_owner_acquired:
                    self._release_scale_out_lifecycle_owner()
                if weight_sync_lock_acquired:
                    await self._release_scale_out_weight_sync_lock({"lock_acquired": True})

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

    async def _rollback_engines(self, engines_or_group, *, external_mode: bool = False) -> None:
        """Rollback failed engines.

        Steps:
        1. Unregister from DCS coordinator
        2. In external mode, pause generation before dropping the proxy actor
        3. Graceful shutdown (unregisters from router + kills sglang process)
        4. Force-kill Ray actor if shutdown fails or in external mode
        """
        if isinstance(engines_or_group, EngineGroup):
            engines = engines_or_group.all_engines
        else:
            engines = engines_or_group
        is_external = bool(external_mode or getattr(getattr(self, "args", None), "rollout_external", False))

        for engine in engines:
            if engine is None:
                continue
            try:
                # Unregister from DCS coordinator
                await asyncio.wait_for(engine.unregister_dcs.remote(), timeout=10)
            except Exception as e:
                logger.warning(f"Failed to unregister DCS for engine during rollback: {e}")
            if is_external:
                pause_remote = getattr(getattr(engine, "pause_generation", None), "remote", None)
                if callable(pause_remote):
                    try:
                        pref = pause_remote()
                        if hasattr(pref, "__await__"):
                            await asyncio.wait_for(pref, timeout=5)
                    except Exception as e:
                        logger.warning(f"Failed to pause external engine during rollback: {e}")
            shutdown_ok = False
            try:
                # Graceful shutdown (unregisters from router + kills sglang process)
                await asyncio.wait_for(engine.shutdown.remote(), timeout=30)
                shutdown_ok = True
            except Exception as e:
                logger.warning(f"Failed to shutdown engine during rollback: {e}")
            # Force-kill Ray actor if shutdown failed, or in external mode where
            # SGLangEngine.shutdown() leaves the proxy Ray actor alive.
            if not shutdown_ok or is_external:
                try:
                    ray.kill(engine)
                except Exception as e:
                    logger.warning(f"Failed to kill engine actor during rollback: {e}")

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

    def get_router_address(self, model_name: str | None = "default") -> dict:
        srv = self._get_server(model_name)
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

    def _reconcile_quarantined_topology(self) -> bool:
        dcs_clean = self._reconcile_pending_failed_dcs_revocations()
        router_clean = self._reconcile_pending_failed_router_removals()
        if not dcs_clean:
            logger.warning(
                "Quarantined scale-out DCS registrations remain unconfirmed: "
                f"{list(getattr(self, '_pending_failed_dcs_revocations', {}).keys())}"
            )
        if not router_clean:
            logger.warning(
                "Quarantined external scale-out Router workers remain unconfirmed: "
                f"{list(getattr(self, '_pending_failed_router_removals', {}).keys())}"
            )
        return dcs_clean and router_clean

    @ray.method(concurrency_group="scale_in")
    def confirm_dcs_topology_clean(self) -> bool:
        """Re-verify inside ``_weight_sync_lock`` that no quarantined failed
        scale-out DCS registrations or external Router workers remain."""
        with self._engine_lifecycle_lock:
            return self._reconcile_quarantined_topology()

    @ray.method(concurrency_group="scale_in")
    def set_weight_updating(self, is_updating: bool) -> bool:
        """Acquire or release the fully-async topology lease."""
        with self._engine_lifecycle_lock:
            if is_updating:
                if not self._reconcile_quarantined_topology():
                    return False
                if any(
                    group.is_scaled_out and group.lifecycle_status is EngineGroupLifecycle.DRAINING
                    for srv in self.servers.values()
                    for group in srv.engine_groups
                ):
                    return False
            self._training_weight_updating = is_updating
            if is_updating:
                self._synced_recipients_confirmed = False
            return True

    @ray.method(concurrency_group="scale_in")
    async def sync_weights_for_scaled_out_engines(
        self,
        model_name: str = "default",
        timeout: float = 180.0,
    ) -> dict:
        """Sync weights for scaled-out engines after DCS weight sync completes.

        This method should be called by Actor after DCS weight update completes.
        It syncs weights to engines that were added via scale-out (is_scaled_out=True)
        and are not registered in DCS topology.

        Args:
            model_name: Model name to sync weights for.
            timeout: Timeout in seconds for weight sync.

        Returns:
            Dict with sync result:
                - success: bool - whether sync completed successfully
                - synced_count: int - number of engines synced
                - failed_engines: list - engine IDs that failed to sync
                - error_message: str | None - error details if failed
        """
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
            if not group.is_scaled_out:
                continue
            for engine in group.engines:
                if engine is not None:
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
            success = await self._sync_weights_from_seed_engine(
                scaled_out_engines,
                timeout=timeout,
                model_name=model_name,
                reason_sink=sync_reasons,
                allow_tent=False,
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
        for (i, engine), result in zip(live_actors, shutdown_results):
            if isinstance(result, BaseException):
                logger.warning(f"[ScaleIn] Failed to shutdown engine {engine_id}[{i}]: {result}")
                try:
                    ray.kill(engine)
                except Exception as e:
                    logger.warning(f"[ScaleIn] Failed to kill engine actor {engine_id}[{i}]: {e}")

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
                    ray.util.remove_placement_group(group.pg[0])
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

    # ===================== Eviction Monitoring ==============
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
    sglang_overrides=None,
):
    # Reserve one derived scheduler port per attention-DP rank inside the TP group.
    overrides = sglang_overrides or {}
    dp_size = overrides.get("dp_size", args.sglang_dp_size)
    attn_dp_size = overrides.get("attn_dp_size", getattr(args, "sglang_attn_dp_size", 1))
    dist_ports = 30 + dp_size * attn_dp_size
    server_ports = 1
    if getattr(args, "rollout_engine_class_path", None):
        server_ports = getattr(_resolve_rollout_engine_class(args), "server_port_count", 1)
    gpus_per_engine = num_gpus_per_engine or args.rollout_num_gpus_per_engine
    nodes_per_engine = max(1, gpus_per_engine // args.num_gpus_per_node)
    addr_and_ports: dict[int, dict] = {}

    genrm_instances = getattr(args, "_genrm_instances_resolved", None)
    if genrm_instances is None:
        genrm_instances = args.genrm_instances
    genrm_count = len(genrm_instances) if genrm_instances is not None else int(bool(args.genrm_model_path))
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
        ports = dict(host=host, port=allocate_port(engine, host, server_ports), nccl_port=allocate_port(engine, host))
        if worker_type == "prefill":
            ports["disaggregation_bootstrap_port"] = allocate_port(engine, host)

        # Only the distributed rendezvous belongs to the TP group's head.
        head_rank = rank - (rank - rank_offset) % nodes_per_engine
        if rank == head_rank:
            ports["dist_init_addr"] = f"{host}:{allocate_port(engine, host, dist_ports)}"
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

    if args.use_rollout_routing_replay and not args.debug_train_only and not args.load_debug_rollout_data:
        # The Ray worker can have a different installation from the driver.
        from relax.backends.sglang.arguments import validate_router_replay_support
        from relax.distributed.replay_manager.config import references_enabled

        validate_router_replay_support(pd_references=has_pd_disaggregation and references_enabled())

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
    _LAUNCHED_ROUTER_PROCESSES.append(process)
    time.sleep(3)
    if not process.is_alive():
        process.join()
        _LAUNCHED_ROUTER_PROCESSES.remove(process)
        raise RuntimeError(
            f"Router failed to start: bind={bind_ip}:{router_port}, connect={router_ip}:{router_port}, "
            f"pid={process.pid}, exitcode={process.exitcode}"
        )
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
    for group in reversed(groups):
        if group.args.rollout_external:
            continue
        try:
            group.shutdown_engines(set(range(len(group.all_engines))))
        except Exception as error:
            logger.warning("Failed to roll back engine group %s: %s", group.rank_offset, error)
    created = [process for process in _LAUNCHED_ROUTER_PROCESSES if process not in routers_before]
    previous = [process for process in _LAUNCHED_ROUTER_PROCESSES if process in routers_before]
    _LAUNCHED_ROUTER_PROCESSES = created
    try:
        stop_launched_routers()
    finally:
        _LAUNCHED_ROUTER_PROCESSES = previous + _LAUNCHED_ROUTER_PROCESSES


def start_rollout_servers(args, pg) -> dict[str, RolloutServer]:
    """Start the deployment atomically, retaining ownership on failure."""
    groups: list[EngineGroup] = []
    routers_before = tuple(_LAUNCHED_ROUTER_PROCESSES)
    try:
        servers = _start_rollout_servers_impl(args, pg, groups)
        if args.use_agentic_rollout:
            from relax.agentic.rollout import bind_agentic_router

            bind_agentic_router(args.sglang_router_ip, args.sglang_router_port)
        return servers
    except Exception:
        _rollback_rollout_startup(groups, routers_before)
        raise


def _validate_fsdp_turbo_engine_groups(args, model_cfg) -> None:
    """Reject engine-group parallelism unsupported by the colocated weight
    sync.

    Engine-level DP/PP stay rejected. Attention DP is supported when enabled
    through the CLI flag; a YAML-only ``attn_dp_size`` override is rejected
    because the PLE shard sync follows the CLI-derived
    ``sglang_enable_dp_attention`` and would silently miss shards.
    """
    for group in model_cfg.engine_groups:
        if group.worker_type == "placeholder":
            continue
        for field in ("dp_size", "pp_size"):
            value = group.overrides.get(field, getattr(args, f"sglang_{field}", 1))
            if int(value or 1) != 1:
                raise ValueError(f"fsdp_turbo weight synchronization requires final SGLang {field}=1")
        attn_dp = int(group.overrides.get("attn_dp_size", getattr(args, "sglang_attn_dp_size", 1)) or 1)
        if attn_dp > 1 and not getattr(args, "sglang_enable_dp_attention", False):
            raise ValueError(
                "fsdp_turbo weight synchronization requires --sglang-attn-dp-size to enable engine-group "
                "attn_dp_size (the PLE shard sync follows the CLI-derived flag)"
            )
        tp_size = int(group.overrides.get("tp_size", group.num_gpus_per_engine))
        if tp_size != group.num_gpus_per_engine:
            raise ValueError("fsdp_turbo SGLang tp_size must match the allocated GPUs per engine")


def _start_rollout_servers_impl(args, pg, started_groups: list[EngineGroup]) -> dict[str, RolloutServer]:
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

    servers: dict[str, RolloutServer] = {}
    gpu_offset = 0
    engine_offset = 0

    for model_idx, model_cfg in enumerate(config.models):
        model_cfg.resolve(args)

        if model_idx == 0 and args.train_backend == "fsdp_turbo":
            _validate_fsdp_turbo_engine_groups(args, model_cfg)

        has_pd = model_cfg.has_pd_disaggregation
        endpoint = (args.sglang_router_ip, args.sglang_router_port)
        managed = (
            model_idx > 0
            or args.sglang_router_ip is None
            or getattr(args, "_relax_managed_pd_router_endpoint", None) == endpoint
        )
        # Per-group YAML overrides are resolved after CLI validation. Keep
        # attention-DP worker identities local to this model's router.
        router_args = args
        if (
            managed
            and not getattr(args, "router_dp_aware", False)
            and any(
                group.overrides.get("attn_dp_size", 1) > 1
                for group in model_cfg.engine_groups
                if group.worker_type != "placeholder"
            )
        ):
            router_args = copy.copy(args)
            router_args.router_dp_aware = True
        defer_router = (
            has_pd
            and managed
            and getattr(args, "router_decode_policy", None) == "power_of_two"
            and not args.debug_train_only
        )
        if defer_router:
            if args.rollout_external or args.rollout_engine_class_path:
                raise ValueError("Managed static PD startup requires native, framework-launched SGLang engines")
            if getattr(router_args, "router_dp_aware", False):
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
            router_ip, router_port = _start_router(
                router_args, has_pd_disaggregation=has_pd, force_new=(model_idx > 0)
            )

        # Write back for backward compat (first model only).
        if model_idx == 0 and not defer_router:
            args.sglang_router_ip = router_ip
            args.sglang_router_port = router_port

        engine_groups: list[EngineGroup] = []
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
                router_dp_aware=getattr(router_args, "router_dp_aware", False),
                router_ip=router_ip,
                router_port=router_port,
                skip_router_registration=defer_router,
                require_router_registration=defer_router,
            )
            started_groups.append(group)
            handles, port_cursors = group.start_engines(port_cursors)
            all_init_handles.extend(handles)
            engine_groups.append(group)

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

        servers[model_cfg.name] = RolloutServer(
            engine_groups=engine_groups,
            router_ip=router_ip,
            router_port=router_port,
            model_name=model_cfg.name,
        )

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
