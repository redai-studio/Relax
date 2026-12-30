# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DeviceDirectBackend - Communication backend using PyTorch distributed (NCCL/GLOO).

Supports:
- NCCL: For GPU-to-GPU communication, high efficiency
- GLOO: For CPU-based communication, fully async with device computation

Features:
- Process group management
- Broadcast, send/recv operations
- Async operations with CUDA streams
"""

import logging
import re
import socket
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import closing
from datetime import timedelta
from functools import lru_cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import ray
import requests
import torch
import torch.distributed as dist
from tqdm import tqdm
from urllib3.exceptions import NewConnectionError

from relax.core.node_group_affinity import with_control_plane_affinity
from relax.distributed.checkpoint_service.backends.base import CommBackend, TensorFusion
from relax.distributed.checkpoint_service.config import BackendType, RoleInfo
from relax.utils import tracing
from relax.utils.device import device_module
from relax.utils.distributed_utils import get_gloo_group, init_process_group
from relax.utils.env import Envs
from relax.utils.http_utils import _wrap_ipv6
from relax.utils.logging_utils import get_logger
from relax.utils.megatron_peft_utils import (
    LORA_ADAPTER_NAME,
    is_lora_adapter_mode,
    is_lora_adapter_param,
    is_lora_enabled,
    is_lora_merge_mode,
)


if TYPE_CHECKING:
    import asyncio


logging.getLogger("httpx").setLevel(logging.WARNING)

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _load_megatron_dependencies() -> SimpleNamespace:
    """Load DeviceDirect's optional Megatron implementation on first use."""
    try:
        from megatron.core import mpu

        from relax.backends.megatron.weight_conversion import convert_to_hf
        from relax.backends.megatron.weight_update.common import (
            all_gather_param,
            fsdp_gather_local_param,
            named_params_and_buffers,
        )
        from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import (
            _adapter_base_prefix,
            _base_param_prefix,
        )
        from relax.backends.megatron.weight_update.lora_adapter_sync import LoraAdapterSync
        from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
        from relax.distributed.checkpoint_service.utils import load_weight
        from relax.models.deepseek_v4.weight_sync import get_dcs_bucket_splitter
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == "megatron" or missing.startswith("megatron."):
            raise ModuleNotFoundError(
                "DeviceDirectBackend requires the optional Megatron dependencies; "
                "install or use the Relax Megatron training environment."
            ) from exc
        raise
    return SimpleNamespace(
        mpu=mpu,
        convert_to_hf=convert_to_hf,
        all_gather_param=all_gather_param,
        fsdp_gather_local_param=fsdp_gather_local_param,
        named_params_and_buffers=named_params_and_buffers,
        adapter_base_prefix=_adapter_base_prefix,
        base_param_prefix=_base_param_prefix,
        get_dcs_bucket_splitter=get_dcs_bucket_splitter,
        LoraAdapterSync=LoraAdapterSync,
        WeightSyncFilter=WeightSyncFilter,
        load_weight=load_weight,
    )


def _serialize_shard_p2p_payload(payload: list[tuple[str, torch.Tensor]]) -> str:
    """Serialize a Shard P2P control command payload for SGLang HTTP tensor
    RPC."""
    from sglang.srt.utils import MultiprocessingSerializer

    return MultiprocessingSerializer.serialize(payload, output_str=True)


def bucket_tensor_counts(sizes: Sequence[int], max_bytes: int) -> list[int]:
    """Split a tensor sequence into buckets of at most ``max_bytes``.

    Returns the NUMBER OF TENSORS per bucket (not byte totals), because that is what
    both ends of a broadcast need to stay in lockstep: the sender walks its tensors and
    the receiver walks the matching ``names``/``shapes`` metadata, so an explicit count
    list removes any chance of the two deriving different boundaries from the same rule.

    A tensor larger than ``max_bytes`` gets a bucket of its own rather than being split
    — the transport is per-tensor, so this is the smallest achievable unit.

    Args:
        sizes: Byte size of each tensor, in broadcast order.
        max_bytes: Soft cap per bucket.

    Returns:
        Tensor counts per bucket; ``sum(result) == len(sizes)``.
    """
    counts: list[int] = []
    count = 0
    total = 0
    for size in sizes:
        if count and total + size > max_bytes:
            counts.append(count)
            count = 0
            total = 0
        count += 1
        total += size
    if count:
        counts.append(count)
    return counts


class DeviceDirectBackend(CommBackend):
    """PyTorch distributed communication backend using NCCL (GPU) or GLOO
    (CPU).

    Example:
        backend = DeviceDirectBackend(
            backend_type=BackendType.GLOO,
            role_info=RoleInfo(...)
        )
        backend.init_process_group()
        backend.send({"weight": tensor}, dst=1)
        tensors = backend.recv(src=0)
    """

    def __init__(
        self,
        args,
        backend_type: BackendType,
        role_info: RoleInfo | None,
        model: Sequence[torch.nn.Module],
        *,
        model_name: str,
        quantization_config: dict[str, int | str | list[str]] | None,
        coordinator_url=None,
        lock: Any = None,
        timeout_seconds: int = 300,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]] | None = None,
    ) -> None:
        """Initialize DeviceDirectBackend.

        Args:
            args: Backend arguments
            backend_type: GLOO or NCCL
            role_info: Current node information
            model: Model instance(s)
            model_name: Model identifier
            quantization_config: Optional quantization settings
            coordinator_url: URL of the coordinator service
            lock: Remote lock for coordinating weight updates
            timeout_seconds: Operation timeout (default 300)
            weights_getter: Optional snapshot source; defaults to the live model.
        """
        super().__init__(backend_type, role_info)
        self._megatron = _load_megatron_dependencies()
        self.args = args
        self.model = model
        self.model_name = model_name
        self.quantization_config = quantization_config
        # Published rollout ordinal carried in every weight payload and echoed
        # back by generation. Only a sync that actually reaches the rollout
        # engines advances it, so generation labels and training consumption
        # stamps stay on one sequence.
        self.weight_version = 0
        self.param_filter = self._megatron.WeightSyncFilter(args, model)
        self._raw_sync_world_size = 1
        self.http_client = httpx.Client(timeout=30.0)
        self.coordinator_url = coordinator_url
        self.lock = lock
        self.timeout_seconds = timeout_seconds
        self._weights_getter = weights_getter
        self.device = next(model[0].parameters()).device if model else device_module.current_device()

        self._comm_stream: Any | None = None  # CUDA stream
        self._thread_pool = ThreadPoolExecutor(max_workers=4)
        self._tensor_fusion = TensorFusion()

        # For recv, we need to know tensor shapes in advance or use a metadata channel
        self._pending_recvs: dict[str, asyncio.Future] = {}
        self._model_update_groups = None
        self._model_update_groups_for_actor_fwd_ref = None
        self._skip_empty_actor_fwd_ref_sync = False

        # World size for process group initialization
        self.world_size: int | None = None

        # Ray actors for rollout communication
        self.rollout_admin_headers: dict[str, str] | None = None
        self.rollout_engines: dict[int, Any] = {}  # rank -> Ray actor handle
        # Signature of the rollout topology the current engines + NCCL weight-update
        # group were built for. When unchanged (and engines healthy), the group and
        # proxy actors are reused across weight updates instead of being torn down
        # and rebuilt every step. None forces a (re)build on the next update.
        self._rollout_topology_signature: frozenset | None = None
        self._native_group_topology_signature: frozenset | None = None
        device_module.set_device(self.device)

        # Bridge-based HF weight converter (lazy-initialized on first use)
        self._use_bridge = args.megatron_to_hf_mode == "bridge"
        self._rollout_bucket_splitter = self._megatron.get_dcs_bucket_splitter(
            model_name, use_bridge=self._use_bridge, has_model=bool(model)
        )
        if self._use_bridge:
            from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter

            self._bridge_converter = BridgeConverter(args=args, model=model, quantization_config=quantization_config)

        # LoRA weight-sync state. Mirrors the colocate UpdateWeightFromTensor fields so the
        # fully-async path supports both merge mode (fold adapter into base, reuse the NCCL
        # broadcast) and adapter mode (base synced once, adapter pushed to SGLang each step).
        self._lora_enabled = is_lora_enabled(args)
        self._lora_merge_mode = is_lora_merge_mode(args) if self._lora_enabled else False
        self._lora_adapter_mode = is_lora_adapter_mode(args) if self._lora_enabled else False
        # Cross-call state (the backend instance is long-lived across update_weights_for_rollout).
        # Adapter-mode incremental-sync state (base-once + adapter-delta protocol) lives in the
        # shared LoraAdapterSync helper; the merge-mode fields below stay on the backend.
        self._lora_sync = self._megatron.LoraAdapterSync(args, model) if self._lora_adapter_mode else None
        self._lora_adapter_full = None  # merge mode: per-call {base_prefix: {"in","out"}} full tensors
        self._lora_skip_rollout_base = False  # adapter mode: set per-call once base is synced
        self._lora_moe_etp_checked = False  # guard the (actor-side) MoE ETP=1 assertion to run once
        self._managed_lora_publisher = None

        self.delta_exporter = None
        if role_info is not None and role_info.role_name == "actor" and bool(model):
            from relax.backends.megatron.weight_update.delta_weight_sync.factory import (
                create_delta_exporter,
                validate_fully_async_inference_topology,
            )

            if self._lora_enabled:
                validate_fully_async_inference_topology(self.args)
            else:
                self.delta_exporter = create_delta_exporter(
                    self.args,
                    self.model,
                    model_name=self.model_name,
                    quantization_config=self.quantization_config,
                    param_filter=self.param_filter,
                )

        # Snapshot names are rank-local; bridge conversion needs global PP/VP names.
        # Track live Parameter names because snapshots are plain Tensors.
        self._vanilla_to_global_name: dict[str, str] | None = None
        self._live_param_global_names: frozenset | None = None
        self._live_param_tp_attrs: dict[str, dict[str, Any]] = {}
        if weights_getter is not None and self._use_bridge:
            vanilla_items = list(
                self._megatron.named_params_and_buffers(
                    self.args, self.model, convert_to_global_name=False, include_persistent_buffers=True
                )
            )
            global_items = list(
                self._megatron.named_params_and_buffers(
                    self.args, self.model, convert_to_global_name=True, include_persistent_buffers=True
                )
            )
            self._vanilla_to_global_name = {
                v_name: g_name for (v_name, _), (g_name, _) in zip(vanilla_items, global_items, strict=True)
            }
            self._live_param_global_names = frozenset(
                g_name
                for (_, v_param), (g_name, _) in zip(vanilla_items, global_items, strict=True)
                if isinstance(v_param, torch.nn.Parameter)
            )
            for (_, v_param), (g_name, _) in zip(vanilla_items, global_items, strict=True):
                attrs = {
                    attr: getattr(v_param, attr)
                    for attr in ("tensor_model_parallel", "partition_dim", "partition_stride", "parallel_mode")
                    if hasattr(v_param, attr)
                }
                if attrs:
                    self._live_param_tp_attrs[g_name] = attrs

        # Shard P2P bounded-staging direct weight sync (actor -> rollout)
        self._use_shard_p2p = False
        self._shard_p2p_driver: Any = None
        self._shard_p2p_bound_signature: frozenset | None = None
        self._shard_p2p_active_topology_signature: frozenset | None = None
        self._shard_p2p_direct_megatron_params: frozenset[str] = frozenset()
        self._shard_p2p_quant_recipes: dict[str, Any] = {}
        self._shard_p2p_has_fallback_non_experts: bool = False
        self._shard_p2p_has_fallback_experts: bool = False
        self._shard_p2p_sync_seq: int = 0
        self._shard_p2p_parallel_coords: tuple[int, ...] | None = None
        if role_info is not None and role_info.role_name == "actor" and bool(model) and args.use_shard_p2p_weight_sync:
            from relax.distributed.checkpoint_service.backends.shard_p2p.common import shard_p2p_admission_reason

            reject_reason = shard_p2p_admission_reason(
                args,
                lora_enabled=self._lora_enabled,
                quantization_config=quantization_config,
            )
            if reject_reason is None:
                self._use_shard_p2p = True
                if self._megatron.mpu.model_parallel_is_initialized():
                    from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import (
                        UnifiedMegatronSource,
                    )

                    self._shard_p2p_parallel_coords = UnifiedMegatronSource._parallel_coords()
            elif not dist.is_initialized() or dist.get_rank(group=get_gloo_group()) == 0:
                logger.warning(
                    "Shard P2P disabled in DeviceDirectBackend by admission check (%s); "
                    "falling back to native weight sync",
                    reject_reason,
                )

    @property
    def managed_lora_publication_enabled(self) -> bool:
        return getattr(self, "_managed_lora_publisher", None) is not None

    @property
    def published_weight_version(self) -> int | None:
        """Ordinal the rollout engines currently serve.

        Managed LoRA publication labels generation from its own confirmed
        version sequence, so that sequence is what a consumed-samples audit
        must join. A capacity-skipped publication keeps the previous default,
        which this reports rather than the attempt count. The traditional path
        has no such sequence and uses ``weight_version``.
        """
        publisher = self._managed_lora_publisher
        if publisher is None:
            return self.weight_version
        return publisher.published_version

    def configure_lora_publication(self, config: Any, rollout_manager: Any) -> None:
        """Install the same immutable publication configuration on every
        rank."""
        from relax.engine.lora_versions.training import TrainingLoRAPublisher

        if not self._lora_adapter_mode or self.weight_version != 0:
            raise ValueError("managed publication requires adapter mode before the first weight sync")
        if self.managed_lora_publication_enabled:
            raise RuntimeError("training publication is already configured")
        for module in self.model:
            if any(
                param.requires_grad and not is_lora_adapter_param(name) for name, param in module.named_parameters()
            ):
                raise ValueError("managed LoRA publication requires all non-adapter parameters to be frozen")
        self._managed_lora_publisher = TrainingLoRAPublisher(
            self._lora_sync, config, rollout_manager, float(self.args.rollout_http_timeout)
        )

    def validate_lora_base_recipients(self, topology: dict | None = None) -> None:
        """Never bootstrap a version against a partially synchronized pool."""
        if topology is None:
            if not self._is_pp_src_rank:
                return
            nodes = self.rollout_topology
        else:
            nodes = topology.get("nodes", {}).get("rollout", {})
        recipients = [(node.get("metadata") or {}).get("actor_id") for node in nodes.values()]
        expected = self._managed_lora_publisher.config.engine_actor_ids
        if len(recipients) != len(expected) or set(recipients) != set(expected):
            raise RuntimeError("initial LoRA base synchronization requires every configured engine generation")

    def _publish_managed_lora(self) -> dict[str, Any]:
        all_params = dict(self._megatron.named_params_and_buffers(self.args, self.model, convert_to_global_name=False))
        result = self._managed_lora_publisher.publish(all_params)
        if result["status"] == "published":
            self._lora_sync.adapter_loaded = True
        return result

    def _named_params_and_buffers(
        self, name_filter: Callable[[str], bool] | None = None
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield live weights or snapshots, translating names and preserving TP
        metadata.

        Filter before H2D so expert/non-expert pushes only stage their own
        subset.
        """
        if self._weights_getter is not None:
            from megatron.core.tensor_parallel import copy_tensor_model_parallel_attributes

            for name, tensor in self._weights_getter().items():
                vanilla_to_global = getattr(self, "_vanilla_to_global_name", None)
                if vanilla_to_global is not None:
                    name = vanilla_to_global.get(name, name)
                if self.param_filter.should_skip(name):
                    continue
                if name_filter is not None and not name_filter(name):
                    continue
                if tensor.device != self.device:
                    moved = tensor.to(self.device)
                    copy_tensor_model_parallel_attributes(moved, tensor)
                    if hasattr(tensor, "parallel_mode"):
                        moved.parallel_mode = tensor.parallel_mode
                    tensor = moved
                yield name, tensor
            return
        for name, tensor in self._megatron.named_params_and_buffers(
            self.args, self.model, include_persistent_buffers=self._use_bridge
        ):
            if self.param_filter.should_skip(name):
                continue
            if name_filter is not None and not name_filter(name):
                continue
            yield name, tensor

    def disconnect_actor(self) -> None:
        """Detach both ends of an idle weight transport before replacing the
        sender."""
        if self.role_info.role_name == "actor_fwd":
            groups = self._model_update_groups_for_actor_fwd_ref
            if groups is not None:
                for group in groups.values():
                    dist.destroy_process_group(group)
                self._model_update_groups_for_actor_fwd_ref = None
            return

        self.reset_inference_transport("actor_fwd")
        if self._model_update_groups is not None:
            requests = self._batch_request("/destroy_weights_update_group", {"group_name": self._group_name})
            dist.destroy_process_group(self._model_update_groups)
            self._model_update_groups = None
            _await_rollout_futures(requests, timeout=60)
        self.reset_inference_transport("rollout")

    def _close_shard_p2p(self) -> None:
        """Close Shard P2P driver/staging state safely (safe when bypassed in
        tests)."""
        driver = getattr(self, "_shard_p2p_driver", None)
        if driver is not None:
            driver.close()
            self._shard_p2p_driver = None
        self._shard_p2p_bound_signature = None
        self._shard_p2p_active_topology_signature = None
        self._shard_p2p_direct_megatron_params = frozenset()
        self._shard_p2p_quant_recipes = {}
        self._shard_p2p_has_fallback_non_experts = False
        self._shard_p2p_has_fallback_experts = False

    def close(self) -> None:
        """Release backend resources cleanly."""
        delta = getattr(self, "delta_exporter", None)
        if delta is not None:
            delta.disconnect(retire_receivers=False)
        for rank, engine in list(getattr(self, "rollout_engines", {}).items()):
            if isinstance(engine, _LocalRolloutEngine):
                engine.close()
                del self.rollout_engines[rank]
        pool = getattr(self, "_local_rollout_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
            self._local_rollout_pool = None
        self._close_shard_p2p()

    async def close_async(self) -> None:
        """Async resource cleanup hook called by
        CheckpointEngineClient.stop()."""
        self.close()

    def reset_inference_transport(self, role: str) -> None:
        """Discard one idle Actor-to-inference transport before replacement.

        The caller must hold the recovery reservation and have observed every
        old sender/receiver RPC finish. This does not abort collectives. Any
        failure propagates to global restart; training process groups and model
        state are never reset here.
        """
        if role not in {"rollout", "actor_fwd"}:
            raise ValueError(f"Unsupported inference transport: {role}")
        if self.role_info is None or self.role_info.role_name != "actor":
            raise RuntimeError("Only the Actor sender can reset an inference transport")

        self.param_filter.reset("raw" if role == "actor_fwd" else "rollout")
        if role == "actor_fwd":
            group = self._model_update_groups_for_actor_fwd_ref
            if group is not None:
                dist.destroy_process_group(group)
                self._model_update_groups_for_actor_fwd_ref = None
            return

        if self._lora_adapter_mode:
            raise NotImplementedError("Rollout transport recovery does not support LoRA adapter mode")
        delta = getattr(self, "delta_exporter", None)
        if delta is not None:
            is_decided_full = delta.auto_select.is_decided_full
            delta.disconnect(
                retire_receivers=False,
                raise_on_close_error=True,
                permanent_fallback=is_decided_full,
            )
            if is_decided_full:
                self.delta_exporter = None
            else:
                delta.on_topology_changed()
        if self._model_update_groups is not None:
            dist.destroy_process_group(self._model_update_groups)
            self._model_update_groups = None
        # These are HTTP proxy actors (or local HTTP clients), not the inference engines themselves.
        # Do not use _cleanup_rollout_engines: it suppresses cleanup failures.
        for rank, engine in list(self.rollout_engines.items()):
            _close_rollout_engine(engine, no_restart=True)
            del self.rollout_engines[rank]
        pool = getattr(self, "_local_rollout_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
            self._local_rollout_pool = None
        self.rollout_topology = {}
        self._rollout_topology_signature = None
        self._close_shard_p2p()

    @staticmethod
    def _rollout_topology_signature_of(rollout_topology: dict[Any, dict[str, Any]]) -> frozenset:
        """Build a stable signature of the rollout topology.

        Two topologies with the same signature describe the same set of engines
        (same actor generation, rank, endpoint and per-engine GPU count, the
        latter affecting the NCCL group world size), so the existing engines +
        weight-update group can be reused without a teardown/rebuild.
        """
        sig = set()
        for rank, info in rollout_topology.items():
            meta = (info.get("metadata") or {}) if isinstance(info, dict) else {}
            sig.add(
                (
                    int(rank),
                    info.get("ip") if isinstance(info, dict) else None,
                    info.get("port") if isinstance(info, dict) else None,
                    meta.get("num_gpus_per_engine"),
                    meta.get("actor_id"),
                )
            )
        return frozenset(sig)

    def _create_rollout_engines(self, rollout_topology: dict[int, dict[str, Any]]) -> None:
        """Create rollout HTTP clients (in-process pooled HTTP when delta sync
        is active to skip ~36s Ray actor cold start, otherwise Ray actors)."""
        from relax.backends.sglang.admin_auth import get_engine_admin_headers

        # Hybrid DCS clients receive the job reference directly from the driver.
        headers = getattr(self, "rollout_admin_headers", None) or get_engine_admin_headers(self.args)
        api_key = getattr(self.args, "sglang_api_key", None)
        if getattr(self, "delta_exporter", None) is not None:
            needed = max(4, len(rollout_topology))
            pool = getattr(self, "_local_rollout_pool", None)
            pool_workers = getattr(self, "_local_rollout_pool_workers", 0)
            if pool is None or needed > pool_workers:
                old_pool = pool
                pool = ThreadPoolExecutor(max_workers=needed, thread_name_prefix="relax-rollout-http")
                self._local_rollout_pool = pool
                self._local_rollout_pool_workers = needed
                if old_pool is not None:
                    old_pool.shutdown(wait=True)
            logger.info(f"Creating {len(rollout_topology)} local HTTP rollout clients...")
            for rank, node_info in rollout_topology.items():
                self.rollout_engines[int(rank)] = _LocalRolloutEngine(
                    int(rank), node_info, pool, headers, api_key=api_key
                )
            return
        logger.info(f"Creating {len(rollout_topology)} RolloutEngine actors...")
        for rank, node_info in rollout_topology.items():
            actor = RolloutEngine.options(**with_control_plane_affinity(self.args)).remote(
                int(rank), node_info, headers, api_key=api_key
            )
            self.rollout_engines[int(rank)] = actor
            logger.info(f"Created RolloutEngine actor for rank {rank}")

    def _batch_request(
        self,
        endpoint: str,
        payload: dict | None = None,
        get_rank: bool = False,
        *,
        timeout: float | None = None,
    ) -> list[Any]:
        """Send HTTP requests to all rollout engines and collect futures.

        Args:
            endpoint: Endpoint path (e.g. '/init_weights_update_group').
            payload: Optional JSON payload to send.
            get_rank: If True, payload is expected to be a dict keyed by rank.
            timeout: Optional per-request HTTP timeout in seconds.

        Returns:
            Ray object references or local HTTP request futures.
        """
        if not self.rollout_engines:
            logger.warning("No rollout engines available for batch request")
            return []

        req_timeout = timeout
        if req_timeout is None and endpoint == "/continue_generation":
            req_timeout = float(getattr(self, "timeout_seconds", 300))

        futures = []
        for rank, engine in self.rollout_engines.items():
            if get_rank:
                payload_cur = payload.get(int(rank), {}) if payload else None
            else:
                payload_cur = payload
            future = (
                engine.make_request.remote(endpoint, payload_cur, timeout=req_timeout)
                if req_timeout is not None
                else engine.make_request.remote(endpoint, payload_cur)
            )
            futures.append(future)
        return futures

    def _healthcheck_rollout_engines(self, timeout_seconds: int = 5, *, generate: bool | None = None) -> set[int]:
        # Allow raising the cold-start healthcheck timeout via env for slow starts.
        env_timeout = Envs.RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT
        if env_timeout is not None:
            timeout_seconds = env_timeout
        default_generate = not (self.args.hybrid and self.args.offload_rollout)
        run_generate = default_generate if generate is None else generate

        def _probe(targets: dict[int, Any], probe_generate: bool, *, check_ready: bool = False) -> set[int]:
            failed: set[int] = set()
            futures_to_rank: dict[Any, int] = {}
            for rank, engine in targets.items():
                try:
                    future = (
                        engine.health.remote(timeout=float(timeout_seconds), generate=probe_generate, check_ready=True)
                        if check_ready
                        else engine.health.remote(timeout=float(timeout_seconds), generate=probe_generate)
                    )
                    futures_to_rank[future] = rank
                except Exception as e:
                    logger.warning(f"RolloutEngine #{rank} failed to schedule healthcheck: {e}")
                    failed.add(rank)
            if not futures_to_rank:
                return failed
            ready_futures, _ = _wait_rollout_futures(list(futures_to_rank.keys()), timeout=timeout_seconds)
            for future in ready_futures:
                rank = futures_to_rank[future]
                try:
                    _await_rollout_futures(future)
                except Exception as e:
                    logger.warning(f"RolloutEngine #{rank} healthcheck failed: {e}")
                    failed.add(rank)
            for future in futures_to_rank:
                if future not in ready_futures:
                    logger.warning(f"RolloutEngine #{futures_to_rank[future]} healthcheck timed out")
                    failed.add(futures_to_rank[future])
            return failed

        engines = dict(self.rollout_engines)
        failed_ranks = _probe(engines, run_generate, check_ready=(not run_generate and default_generate))
        # /get_server_info has a 2s internal state timeout under heavy prefill, and
        # /ready catches SIGTERM graceful-exit draining; confirm failures with /health_generate.
        if failed_ranks and generate is False and default_generate:
            retry_targets = {r: engines[r] for r in failed_ranks if r in engines}
            if retry_targets:
                failed_ranks = _probe(retry_targets, True)
        return failed_ranks

    def _remove_failed_engines(self, failed_ranks: set[int]) -> None:
        for rank in failed_ranks:
            if rank in self.rollout_engines:
                try:
                    _close_rollout_engine(self.rollout_engines[rank])
                except Exception as e:
                    logger.warning(f"Error killing failed RolloutEngine #{rank}: {e}")
                del self.rollout_engines[rank]

            for key in [str(rank), rank]:
                if key in self.rollout_topology:
                    del self.rollout_topology[key]

        if failed_ranks:
            logger.info(f"Removed {len(failed_ranks)} failed engines: {failed_ranks}")

    def _cleanup_rollout_engines(self) -> None:
        """Cleanup rollout HTTP clients or Ray actors."""
        for rank, actor in self.rollout_engines.items():
            try:
                _close_rollout_engine(actor)
                logger.debug(f"Closed RolloutEngine for rank {rank}")
            except Exception as e:
                logger.warning(f"Error killing RolloutEngine #{rank}: {e}")
        self.rollout_engines.clear()
        if getattr(self, "delta_exporter", None) is None and getattr(self, "_local_rollout_pool", None) is not None:
            self._local_rollout_pool.shutdown(wait=False)
            self._local_rollout_pool = None
            self._local_rollout_pool_workers = 0

    def _update_rollout_engines(self, max_retries: int = 30, retry_interval: float = 10.0) -> None:
        """Wait for rollout engines to be ready with retries.

        In fully-async mode, Rollout engines may still be initializing (loading model)
        when Actor attempts to sync weights. This method retries health checks until
        engines are ready, without modifying topology during retries.

        Args:
            max_retries: Maximum number of retry attempts (default: 30).
            retry_interval: Seconds to wait between retries (default: 10.0).

        Raises:
            RuntimeError: Only if **no** healthy engine remains after all
                retries. Engines that stay unhealthy are pruned and the weight
                sync proceeds with whatever engines are still healthy.
        """
        if not self.rollout_topology:
            raise RuntimeError("No rollout engines configured")

        for attempt in range(max_retries):
            failed_ranks = self._healthcheck_rollout_engines()

            if not failed_ranks:
                if attempt > 0:
                    logger.info(f"Rollout engines ready after {attempt + 1} attempts")
                return

            logger.warning(
                f"Healthcheck failed for engines: {failed_ranks}, "
                f"retrying in {retry_interval}s (attempt {attempt + 1}/{max_retries})"
            )
            time.sleep(retry_interval)

        # All retries exhausted. Prune whatever is still unhealthy and continue
        # with the engines that remain healthy, instead of unconditionally
        # raising. Only give up (and let the caller trigger recovery) when *no*
        # healthy engine is left. Previously this raised even when healthy
        # engines remained (e.g. a dead scale-out engine while the seed was
        # fine), which failed the actor weight sync and escalated to a full
        # global restart -- losing all training progress. Pruning here also
        # updates ``self.rollout_topology`` (via ``_remove_failed_engines``), so
        # the caller rebuilds the weight-update group over the surviving set.
        final_failed = self._healthcheck_rollout_engines()
        if final_failed:
            logger.error(f"Pruning engines still unhealthy after {max_retries} retries: {final_failed}")
            self._remove_failed_engines(final_failed)

        if not self.rollout_engines:
            raise RuntimeError(f"No healthy rollout engines available after {max_retries} retries")

        if final_failed:
            logger.warning(
                f"Proceeding with {len(self.rollout_engines)} healthy rollout engine(s) after pruning {final_failed}"
            )

    _MASTER_PORT_MIN = 11000
    _MASTER_PORT_MAX = 11999

    @staticmethod
    def _find_free_port_in_range(port_min: int, port_max: int) -> int:
        """Find a free port within [port_min, port_max] by attempting to bind.

        Raises RuntimeError if no free port is found in the range.
        """
        import random

        ports = list(range(port_min, port_max + 1))
        random.shuffle(ports)
        for port in ports:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("", port))
                    return port
            except OSError:
                continue
        raise RuntimeError(f"No free port available in range [{port_min}, {port_max}]")

    def init_process_group_for_rollout(self, topology_data: dict | None = None) -> None:
        """Agree on healthy recipients before any PP source rebuilds its
        group."""
        group = get_gloo_group()
        # This Gloo group spans the training world in global-rank order, so
        # its rank IDs are also valid global ``src`` IDs for broadcasts below.
        training_rank = dist.get_rank(group)
        state = {
            "rank": training_rank,
            "source": False,
            "pp_rank": None,
            "sig_ok": False,
            "has_native_group": False,
            "has_engines": False,
            "error": None,
        }
        try:
            if self.role_info is None:
                raise RuntimeError("Role info not set. Cannot initialize process group.")
            if topology_data is None:
                raise RuntimeError("topology_data is required for init_process_group_for_rollout")
            self._is_pp_src_rank = (
                self._megatron.mpu.get_data_parallel_rank(with_context_parallel=True) == 0
                and self._megatron.mpu.get_tensor_model_parallel_rank() == 0
            )
            state["source"] = self._is_pp_src_rank
            if self._is_pp_src_rank:
                state["pp_rank"] = self._megatron.mpu.get_pipeline_model_parallel_rank()
                self._group_name = f"slime-pp_{state['pp_rank']}"
                self.rollout_topology = dict(topology_data.get("nodes", {}).get("rollout", {}))
                current_sig = self._rollout_topology_signature_of(self.rollout_topology)
                state["sig_ok"] = bool(
                    self._rollout_topology_signature is not None and current_sig == self._rollout_topology_signature
                )
                native_sig = getattr(self, "_native_group_topology_signature", self._rollout_topology_signature)
                state["has_native_group"] = bool(self._model_update_groups is not None and native_sig == current_sig)
                state["has_engines"] = bool(self.rollout_engines)
        except Exception as error:
            state["error"] = f"{type(error).__name__}: {error}"

        states = [None] * dist.get_world_size(group)
        dist.all_gather_object(states, state, group=group)
        errors = [item["error"] for item in states if item["error"] is not None]
        if errors:
            raise RuntimeError(f"Rollout weight group preparation failed: {errors}")
        sources = sorted((item for item in states if item["source"]), key=lambda item: item["pp_rank"])
        if not sources or len({item["pp_rank"] for item in sources}) != len(sources):
            raise RuntimeError("Rollout weight sync requires exactly one source for each pipeline stage")

        # Only one source probes shared servers. Every training rank waits for
        # this decision, so no other PP can block health checks with NCCL init.
        health_source = sources[0]["rank"]
        delta_cur = getattr(self, "delta_exporter", None)
        skip_native_cur = delta_cur is not None and not getattr(
            getattr(delta_cur, "auto_select", None), "needs_native_rollout_group", False
        )

        def _source_reusable(item: dict[str, Any]) -> bool:
            if not item["sig_ok"]:
                return False
            if skip_native_cur:
                return item["rank"] != health_source or item["has_engines"]
            return item["has_native_group"] and item["has_engines"]

        decision = [None]
        if training_rank == health_source:
            try:
                health_reuse = _source_reusable(sources[0])
                if not health_reuse:
                    self._cleanup_rollout_engines()
                    self._create_rollout_engines(self.rollout_topology)
                # On unchanged steady-state topology reuse, probe liveness with
                # lightweight /get_server_info instead of running /health_generate
                # right before /pause_generation.
                if health_reuse:
                    initial_failed = self._healthcheck_rollout_engines(generate=False)
                else:
                    initial_failed = self._healthcheck_rollout_engines()
                if initial_failed:
                    self._update_rollout_engines()
                if not self.rollout_engines:
                    raise RuntimeError("No healthy rollout engines available")
                decision[0] = {
                    "error": None,
                    "rebuild": bool(initial_failed) or not all(_source_reusable(item) for item in sources),
                    "topology": self.rollout_topology,
                }
            except Exception as error:
                decision[0] = {"error": f"{type(error).__name__}: {error}"}
        dist.broadcast_object_list(decision, src=health_source, group=group)
        if decision[0]["error"] is not None:
            raise RuntimeError(f"Rollout weight group health check failed: {decision[0]['error']}")
        if not decision[0]["rebuild"]:
            if self._is_pp_src_rank:
                logger.info("Reusing rollout weight-update group (topology unchanged).")
            return

        self.param_filter.reset()
        self._shard_p2p_active_topology_signature = self._rollout_topology_signature_of(decision[0]["topology"])
        self._shard_p2p_bound_signature = None
        if delta_cur is not None and hasattr(delta_cur, "on_topology_changed"):
            delta_cur.on_topology_changed()
        self._rebuild_sources_rollout_groups(
            group,
            sources,
            training_rank=training_rank,
            topology=decision[0]["topology"],
            health_source=health_source,
            label="Rollout weight group",
        )

        sp2p_flags = [None] * dist.get_world_size(group)
        dist.all_gather_object(sp2p_flags, bool(getattr(self, "_use_shard_p2p", False)), group=group)
        if not all(sp2p_flags):
            self._use_shard_p2p = False
            self._close_shard_p2p()
        if getattr(self, "_use_shard_p2p", False):
            self._validate_shard_p2p_receivers(group, health_source)

    def _rebuild_sources_rollout_groups(
        self,
        group: Any,
        sources: Sequence[Mapping[str, Any]],
        *,
        training_rank: int,
        topology: Mapping[Any, Any] | None = None,
        health_source: int | None = None,
        label: str,
    ) -> None:
        # SGLang schedulers see each PP's destroy/init in the same order. The
        # completion/error broadcast also keeps non-source training ranks aligned.
        for source in sources:
            outcome = [None]
            if training_rank == source["rank"]:
                try:
                    if topology is not None:
                        self.rollout_topology = dict(topology)
                    delta = getattr(self, "delta_exporter", None)
                    skip_native = delta is not None and not getattr(
                        getattr(delta, "auto_select", None), "needs_native_rollout_group", False
                    )
                    expected_ranks = {int(r) for r in self.rollout_topology}
                    if topology is not None:
                        reuse_engines = training_rank == health_source and set(self.rollout_engines) == expected_ranks
                        if not reuse_engines:
                            self._cleanup_rollout_engines()
                            if not skip_native or training_rank == health_source:
                                self._create_rollout_engines(self.rollout_topology)
                        self._rollout_topology_signature = None
                        if skip_native:
                            new_sig = self._rollout_topology_signature_of(self.rollout_topology)
                            self._rollout_topology_signature = new_sig
                            if getattr(self, "_native_group_topology_signature", None) != new_sig:
                                self._native_group_topology_signature = None
                        else:
                            self._rebuild_rollout_process_group()
                    else:
                        current_sig = (
                            self._rollout_topology_signature_of(self.rollout_topology)
                            if self.rollout_topology
                            else None
                        )
                        native_sig = getattr(self, "_native_group_topology_signature", None)
                        if not (
                            self._model_update_groups is not None
                            and current_sig is not None
                            and native_sig == current_sig
                            and set(self.rollout_engines) == expected_ranks
                        ):
                            if set(self.rollout_engines) != expected_ranks:
                                self._cleanup_rollout_engines()
                                if self.rollout_topology:
                                    self._create_rollout_engines(self.rollout_topology)
                            self._rollout_topology_signature = None
                            self._native_group_topology_signature = None
                            self._rebuild_rollout_process_group()
                except Exception as error:
                    outcome[0] = f"{type(error).__name__}: {error}"
            dist.broadcast_object_list(outcome, src=source["rank"], group=group)
            if outcome[0] is not None:
                raise RuntimeError(f"{label} PP{source['pp_rank']} rebuild failed: {outcome[0]}")

    def _build_delta_endpoints(self) -> list[Any]:
        from relax.backends.sglang.admin_auth import get_engine_admin_headers
        from relax.distributed.delta_weight_sync.driver import EngineEndpoint

        default_gpus = self.args.rollout_num_gpus_per_engine
        admin_map = getattr(self, "rollout_admin_headers", None) or get_engine_admin_headers(self.args)
        default_admin_headers = tuple(sorted(admin_map.items())) if admin_map else ()
        api_key = getattr(self.args, "sglang_api_key", None)
        api_headers = (("Authorization", f"Bearer {api_key}"),) if api_key else ()
        existing = getattr(self, "rollout_engines", None) or {}
        endpoints: list[EngineEndpoint] = []
        for rank, info in sorted(self.rollout_topology.items(), key=lambda kv: int(kv[0])):
            meta = (info.get("metadata") or {}) if isinstance(info, dict) else {}
            headers = default_admin_headers
            if meta.get("weight_versioned_hicache"):
                engine = existing.get(int(rank))
                cached = (
                    (getattr(engine, "_admin_request_kwargs", None) or {}).get("headers")
                    if engine is not None
                    else None
                )
                if cached:
                    headers = tuple(sorted(cached.items()))
                else:
                    from relax.backends.sglang.hicache_weight_namespace import load_hicache_admin_key

                    headers = (("Authorization", f"Bearer {load_hicache_admin_key()}"),)
            endpoints.append(
                EngineEndpoint(
                    actor_id=str(meta.get("actor_id") or f"rollout-{rank}"),
                    base_url=f"http://{_wrap_ipv6(info['ip'])}:{info['port']}",
                    tp_size=int(meta.get("num_gpus_per_engine") or default_gpus),
                    headers=headers,
                    api_headers=api_headers,
                )
            )
        return endpoints

    def _rebuild_native_rollout_groups_for_fallback(self) -> None:
        """Build native DCS rollout NCCL groups across all PP sources after a
        delta runtime fallback."""
        group = get_gloo_group()
        training_rank = dist.get_rank(group)
        is_src = bool(getattr(self, "_is_pp_src_rank", False))
        pp_rank = self._megatron.mpu.get_pipeline_model_parallel_rank() if is_src else None
        states = [None] * dist.get_world_size(group)
        dist.all_gather_object(states, {"rank": training_rank, "source": is_src, "pp_rank": pp_rank}, group=group)
        sources = sorted((item for item in states if item["source"]), key=lambda item: item["pp_rank"])
        self._rebuild_sources_rollout_groups(
            group, sources, training_rank=training_rank, label="Fallback native rollout group"
        )

    def _validate_shard_p2p_receivers(self, group: Any, health_source: int) -> None:
        """Verify every healthy rollout engine supports Shard P2P (CUDA device,
        supported parallelism, loader registered); otherwise disable Shard P2P
        collectively."""
        from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
            retire_rollout_engines,
            validate_shard_p2p_server_infos,
        )

        training_rank = dist.get_rank(group)
        reject: list[str | None] = [None]
        if training_rank == health_source:
            try:
                engines, _ = self._shard_p2p_ordered_engines()
                infos = ray.get([eng.get_server_info.remote() for eng in engines])
                reject[0] = validate_shard_p2p_server_infos(infos, require_loader=True)
            except Exception as exc:
                reject[0] = f"receiver server_info query failed ({type(exc).__name__}: {exc})"
        dist.broadcast_object_list(reject, src=health_source, group=group)
        if reject[0] is not None:
            if self._shard_p2p_driver is not None:
                ordered_engines: list[Any] = []
                ordered_gpu_counts: list[int] = []
                launcher = None
                if training_rank == 0 and self.rollout_engines:
                    ordered_engines, ordered_gpu_counts = self._shard_p2p_ordered_engines()
                    launcher = self._make_shard_p2p_rpc_launcher(ordered_engines, ordered_gpu_counts, timeout_s=15.0)
                retire_rollout_engines(
                    ordered_engines,
                    launcher,
                    ray.get,
                    rank=training_rank,
                    group=group,
                    expected_gpu_counts=ordered_gpu_counts,
                    timeout_s=15.0,
                )
            self._use_shard_p2p = False
            self._close_shard_p2p()
            if training_rank == 0:
                logger.warning("Shard P2P disabled in DeviceDirectBackend: %s; falling back to native sync", reject[0])

    @staticmethod
    def _make_shard_p2p_rpc_launcher(
        engines: Sequence[Any],
        gpu_counts: Sequence[int],
        *,
        timeout_s: float | None = 300.0,
    ) -> Callable[[Any, list[tuple[str, torch.Tensor]]], Any]:
        from relax.distributed.checkpoint_service.backends.shard_p2p.common import SHARD_P2P_LOADER

        count_by_engine = {id(eng): cnt for eng, cnt in zip(engines, gpu_counts, strict=True)}

        def _launch(engine: Any, payload: list[tuple[str, torch.Tensor]]) -> Any:
            serialized = _serialize_shard_p2p_payload(payload)
            req_payload = {
                "serialized_named_tensors": [serialized] * count_by_engine[id(engine)],
                "load_format": SHARD_P2P_LOADER,
                "flush_cache": False,
                "selector": "target",
                "disable_draft_model": True,
            }
            if timeout_s is not None:
                return engine.make_request.remote("/update_weights_from_tensor", req_payload, timeout=timeout_s)
            return engine.make_request.remote("/update_weights_from_tensor", req_payload)

        return _launch

    def _shard_p2p_ordered_engines(self) -> tuple[list[Any], list[int]]:
        """Return `(engines, gpu_counts)` ordered deterministically by integer
        engine rank."""
        ordered_ranks = sorted(self.rollout_engines.keys())
        engines = [self.rollout_engines[r] for r in ordered_ranks]
        default_gpus = self.args.rollout_num_gpus_per_engine
        gpu_counts: list[int] = []
        topology = getattr(self, "rollout_topology", {}) or {}
        for r in ordered_ranks:
            info = topology.get(r, topology.get(str(r), {}))
            meta = (info.get("metadata") or {}) if isinstance(info, dict) else {}
            gpu_counts.append(int(meta.get("num_gpus_per_engine", default_gpus)))
        return engines, gpu_counts

    def _iter_shard_p2p_local_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield `(global_name, tensor)` owned by this rank without moving CPU
        snapshots to GPU or applying dynamic `param_filter.should_skip()`."""
        if self._weights_getter is not None:
            vanilla_to_global = getattr(self, "_vanilla_to_global_name", None)
            tp_attrs_map = getattr(self, "_live_param_tp_attrs", None) or {}
            for name, tensor in self._weights_getter().items():
                g_name = vanilla_to_global.get(name, name) if vanilla_to_global is not None else name
                if not self._should_sync_tensor(g_name, tensor):
                    continue
                if g_name in tp_attrs_map:
                    t = tensor.detach()
                    for attr, val in tp_attrs_map[g_name].items():
                        setattr(t, attr, val)
                    yield g_name, t
                else:
                    yield g_name, tensor
            return
        for name, tensor in self._megatron.named_params_and_buffers(
            self.args, self.model, include_persistent_buffers=self._use_bridge
        ):
            if not self._should_sync_tensor(name, tensor):
                continue
            yield name, tensor

    def _rebuild_rollout_process_group(self) -> None:
        """Rebuild one PP source's transport after shared health agreement."""
        self._native_group_topology_signature = None
        master_address = ray._private.services.get_node_ip_address()
        if self._model_update_groups is not None:
            try:
                logger.info("Destroying old process group...")
                destroy_payload = {"group_name": self._group_name}
                futures = self._batch_request("/destroy_weights_update_group", destroy_payload)
                dist.destroy_process_group(self._model_update_groups)
                _await_rollout_futures(futures)
                self._model_update_groups = None
                # Wait for NCCL socket ports to be released by the OS
                time.sleep(2.0)
            except Exception as e:
                logger.warning(f"Error destroying old process group: {e}")
                self._model_update_groups = None

        default_gpus = self.args.rollout_num_gpus_per_engine
        cumulative_offset = 1
        rank_offsets: dict[int, int] = {}
        for rank, role_info in sorted(self.rollout_topology.items(), key=lambda kv: int(kv[0])):
            metadata = role_info.get("metadata") if isinstance(role_info, dict) else {}
            gpus_for_node = (metadata or {}).get("num_gpus_per_engine", default_gpus)
            rank_offsets[int(rank)] = cumulative_offset
            cumulative_offset += gpus_for_node
        world_size = cumulative_offset

        max_retries = 3
        last_error = None
        for attempt in range(1, max_retries + 1):
            master_port = self._find_free_port_in_range(self._MASTER_PORT_MIN, self._MASTER_PORT_MAX)

            init_payloads = {}
            for rank, role_info in self.rollout_topology.items():
                init_payloads[int(rank)] = {
                    "master_address": master_address,
                    "master_port": master_port,
                    "rank_offset": rank_offsets[int(rank)],
                    "world_size": world_size,
                    "group_name": self._group_name,
                    "backend": self.backend_type,
                }

            logger.info(
                f"Sending init_weights_update_group to {len(self.rollout_topology)} rollout nodes "
                f"(attempt {attempt}/{max_retries}, port={master_port})..."
            )
            futures = self._batch_request("/init_weights_update_group", init_payloads, get_rank=True)

            try:
                self._model_update_groups = init_process_group(
                    backend=self.backend_type,
                    init_method=f"tcp://{_wrap_ipv6(master_address)}:{master_port}",
                    world_size=world_size,
                    rank=0,
                    group_name=self._group_name,
                    timeout=timedelta(seconds=180),
                )
                _await_rollout_futures(futures)
                last_error = None
                break
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Failed to init process group for rollout (attempt {attempt}/{max_retries}, "
                    f"port={master_port}): {e}",
                    exc_info=(attempt == max_retries),
                )
                self._model_update_groups = None
                try:
                    _await_rollout_futures(futures, timeout=5)
                except Exception:
                    pass
                if attempt < max_retries:
                    time.sleep(5.0 * attempt)

        if last_error is not None:
            raise RuntimeError(
                f"Failed to init process group for rollout after {max_retries} attempts"
            ) from last_error

        self._rollout_topology_signature = self._rollout_topology_signature_of(self.rollout_topology)
        self._native_group_topology_signature = self._rollout_topology_signature

    def init_process_groups_for_actor_fwd_ref(self, topology_data) -> None:
        """Initialize process groups used for actor -> actor_fwd weight sync.

        This sets up deterministic groups so actor (source) ranks broadcast
        updated weights and actor_fwd ranks receive them.
        """
        if self.role_info is None:
            raise RuntimeError("Role info not set. Cannot initialize process group.")

        # Determine if this rank is the PP source rank (for weight gathering)
        self._is_pp_src_rank = (
            self._megatron.mpu.get_data_parallel_rank(with_context_parallel=True) == 0
            and self._megatron.mpu.get_tensor_model_parallel_rank() == 0
        )
        pp_rank = self._megatron.mpu.get_pipeline_model_parallel_rank()
        global_rank = topology_data.get("global_rank")
        pp_groups = topology_data.get("pp_groups")
        world_size = topology_data.get("world_size", 1)

        if self.role_info.role_name == "actor":
            # A source-only topology has no actor_fwd/reference recipients.
            self._skip_empty_actor_fwd_ref_sync = topology_data.get("world_size") == 1
            self._raw_target_world_size = world_size
            # Reference ranks may join later according to ref_update_interval.
            if world_size > self._raw_sync_world_size:
                self.param_filter.reset("raw")
            if self._skip_empty_actor_fwd_ref_sync:
                return
            # Actor side: PP source rank (rank 0) manages connection for this PP stage

            if self._is_pp_src_rank:
                if self._model_update_groups_for_actor_fwd_ref is not None:
                    # TODO: This case should not happen in current design since we only init once, but if we want to support dynamic re-init in the future we need to destroy old groups before creating new ones
                    return

                    # dist.destroy_process_group(self._model_update_groups_for_actor_fwd_ref)
                    # time.sleep(1)  # Ensure all ranks have destroyed before creating new group
                # This actor's PP rank 0 establishes the master address/port for this PP group
                group_name = f"update_actor_pp_{pp_rank}"
                init_method = pp_groups.get(group_name)
                # Create the process group for this actor PP stage
                # Rank 0 is always the actor PP source rank
                self._model_update_groups_for_actor_fwd_ref = init_process_group(
                    backend=self.backend_type,
                    init_method=init_method,
                    world_size=world_size,
                    rank=0,
                    group_name=group_name,
                    timeout=timedelta(seconds=180),
                )
                logger.info(
                    f"Actor PP{pp_rank} initialized process group {group_name} "
                    f"(world_size={world_size}) at {init_method}"
                )

        else:  # actor_fwd side
            # Actor_fwd side: Each rank joins all groups corresponding to actor PP stages
            # to receive weights for inference reference model updates
            if self._model_update_groups_for_actor_fwd_ref is not None:
                return
                # for group_name, group in self._model_update_groups_for_actor_fwd_ref.items():
                #     dist.destroy_process_group(group)
                # time.sleep(1)  # Ensure all ranks have destroyed before creating new group

            self._model_update_groups_for_actor_fwd_ref = {}

            # Calculate this actor_fwd rank's position in the cluster

            # For each actor PP stage, join the corresponding group in deterministic order
            # This ensures all ranks call init_process_group in the same order
            for group_name, init_method in pp_groups.items():
                # Actor_fwd ranks join with rank = actor_fwd_rank + 1 (rank 0 is actor)
                group = init_process_group(
                    backend=self.backend_type,
                    init_method=init_method,
                    world_size=world_size,
                    rank=global_rank,
                    group_name=group_name,
                    timeout=timedelta(seconds=180),
                )
                self._model_update_groups_for_actor_fwd_ref[group_name] = group
                logger.info(
                    f"Actor_fwd PP{pp_rank} joined group {group_name} as rank {global_rank} (world_size={world_size})"
                )

    @torch.no_grad()
    @tracing.traced(tracing.stages.actor_publish_weights)
    def update_weights_for_rollout(self, rollout_only=False, actor_fwd_only=False) -> None:
        """Update weights used by rollout nodes.

        Sequence: pause rollout generation, flush caches, gather and broadcast
        model parameters (non-expert then expert), then resume generation.

        ``weight_version`` is the published ordinal generation reports back in
        ``meta_info``, so it advances only when this call pushes weights to the
        rollout engines. An ``actor_fwd_only`` call still moves tensors, but
        only to the reference model — generation keeps serving the previous
        ordinal, and counting the call would label the next generation one
        version newer than the weights it used and inflate every later
        consumption age by one. The flag is rank-uniform (it comes from the
        service-health check), so the counter stays in step on every rank. In
        adapter mode after the base sync the adapter push is the only rollout
        transport (a call that also serves actor_fwd skips the rollout base
        broadcast), so the adapter-mode publish advances the counter after its
        own confirmed push — once per publish, whether the call reaches the
        dual receivers or rollout only.

        Managed LoRA publication labels generation from its own version
        sequence (``session.lora_binding.version_id``), so this counter is only
        the ordinal of the traditional weight-sync paths.
        """
        if self._skip_empty_actor_fwd_ref_sync:
            # All TP ranks know the receiver topology. Avoid gathering full
            # raw weights (especially PLE) when only rollout consumes them.
            if actor_fwd_only:
                return
            rollout_only = True
        consumers = tuple(
            role for role, selected in (("rollout", not actor_fwd_only), ("raw", not rollout_only)) if selected
        )
        self.param_filter.begin(consumers, get_gloo_group())
        # The ordinal advances with the base-weight push below. In adapter mode
        # after the base sync the adapter push is the only rollout transport
        # (the base is no longer broadcast to rollout, even when this call also
        # serves actor_fwd), so the publish site below advances after its own
        # confirmed push instead. The managed path uses the publisher's own
        # confirmed sequence.
        if not actor_fwd_only and not (self._lora_adapter_mode and self._lora_sync.base_sync_done):
            self.weight_version += 1
        managed = self.managed_lora_publication_enabled
        if managed:
            from relax.engine.lora_versions.training import run_on_training_rank_zero

        if managed and self._lora_sync.base_sync_done and rollout_only and not actor_fwd_only:
            self._publish_managed_lora()
            return

        if self._use_bridge:
            # Bridge task construction and config exchange contain PP
            # collectives, so every rank must enter them before filtering.
            self._bridge_converter.init_tasks()
            self._bridge_converter.broadcast_and_apply_configs()

        # LoRA: in merge mode, pre-gather every adapter to a full tensor so each base weight can
        # be folded before conversion (reuses the existing NCCL broadcast). In adapter mode, the
        # base is broadcast to rollout only on the first sync; afterwards only the adapter is
        # refreshed via /update_lora_from_distributed (see the adapter push below).
        if self._lora_merge_mode:
            self._assert_moe_etp_supported()
            self._lora_adapter_full = self._collect_full_adapter_tensors()
            # Grouped-expert (MoE) merge folds the adapter into each expert base weight. That
            # single merged base then serves BOTH consumers: the rollout (SGLang) path converts
            # it to HF, and the actor_fwd/reference path receives it raw via the EP-gathered
            # bucket. The reference model's own grouped-expert adapters are zeroed at init in
            # merge mode (see actor _init), so folding delta into the base does not double-count.
            if dist.get_rank() == 0:
                n_expert = sum(1 for prefix in self._lora_adapter_full if ".experts." in prefix)
                n_other = len(self._lora_adapter_full) - n_expert
                logger.info(
                    "[lora-merge] fully-async sync v=%d: folding %d non-expert + %d expert adapters "
                    "into base weights (rank0-local); reference gets merged base, rollout gets HF-converted",
                    self.weight_version,
                    n_other,
                    n_expert,
                )
        elif self._lora_adapter_mode and getattr(self.args, "num_experts", 0) and not rollout_only:
            # Adapter mode + MoE, off-policy (actor_fwd present): the rollout gets expert deltas as
            # a pure adapter via /update_lora_from_distributed, but actor_fwd has no adapter transport
            # of its own, so its grouped-expert delta is folded into the base (reuse the merge math;
            # ETP=1 / tp_size=1). Its own expert adapters are zeroed at init, so no double-count.
            self._assert_moe_etp_supported()
            self._lora_adapter_full = self._collect_full_adapter_tensors()
            if dist.get_rank() == 0:
                n_expert = sum(1 for prefix in self._lora_adapter_full if ".experts." in prefix)
                logger.info(
                    "[lora-adapter] fully-async sync v=%d: folding %d expert adapters into base for "
                    "actor_fwd (rollout gets the pure adapter via /update_lora_from_distributed)",
                    self.weight_version,
                    n_expert,
                )
        self._lora_skip_rollout_base = self._lora_adapter_mode and self._lora_sync.base_sync_done
        reload_quantized_base = (
            not self._lora_skip_rollout_base
            and (self.quantization_config or {}).get("quant_method") == "compressed-tensors"
        )

        pause_rollout = not actor_fwd_only and (not managed or not self._lora_sync.base_sync_done)
        # An adapter delta publish (base already synced) advances the ordinal
        # only after its confirmed push, but the pause/flush below runs first.
        # Prepare the versioned HiCache namespace for the ordinal this call
        # will actually publish; otherwise the namespace is set up one version
        # behind the weights the engines are stamped with, and generation
        # resumes against a namespace that does not match. The peek repeats
        # the same collective delta decision the push makes; a skipped
        # publish keeps the current version on both sides.
        flush_version = self.weight_version
        if (
            pause_rollout
            and not managed
            and self._lora_adapter_mode
            and self._lora_sync.base_sync_done
            and self._lora_sync.adapter_loaded
            and hasattr(self, "_megatron")
        ):
            peek_params = dict(
                self._megatron.named_params_and_buffers(self.args, self.model, convert_to_global_name=False)
            )
            unchanged, _peek_state = self._lora_sync.should_skip(peek_params)
            if not unchanged:
                flush_version = self.weight_version + 1
        if pause_rollout:

            def pause_and_flush() -> None:
                # Pause generation on all rollout nodes
                logger.info("Pausing generation on all rollout nodes...")
                _await_rollout_futures(self._batch_request("/pause_generation"))

                # Flush cache concurrently on all rollout nodes
                logger.info("Flushing cache on all rollout nodes...")
                topology = getattr(self, "rollout_topology", {})
                flush_refs = []
                for rank, engine in self.rollout_engines.items():
                    info = topology.get(rank, topology.get(str(rank), {}))
                    kwargs = {}
                    if (info.get("metadata") or {}).get("weight_versioned_hicache"):
                        kwargs["weight_version"] = str(flush_version)
                    flush_refs.append(engine.flush_cache.remote(**kwargs))
                if flush_refs:
                    _await_rollout_futures(flush_refs)

            if managed:
                run_on_training_rank_zero(pause_and_flush, phase="initial LoRA base pause")
            else:
                error = [None]
                if dist.get_rank(group=get_gloo_group()) == 0:
                    try:
                        pause_and_flush()
                    except Exception as exc:
                        error[0] = f"{type(exc).__name__}: {exc}"
                dist.broadcast_object_list(error, src=0, group=get_gloo_group())
                if error[0] is not None:
                    raise RuntimeError(f"Rollout cache preparation failed: {error[0]}")
            dist.barrier(group=get_gloo_group())
            if reload_quantized_base:
                self._rollout_control_request(
                    "/post_process_weights",
                    {"restore_weights_before_load": True, "post_process_quantization": False},
                )

        delta_synced = False
        delta_captured_native = False
        delta_native_probe = False
        delta_endpoints: list[Any] = []
        delta = getattr(self, "delta_exporter", None)

        def _delta_weights_getter() -> Mapping[str, torch.Tensor]:
            if self._weights_getter is not None:
                return self._weights_getter()
            return dict(
                self._megatron.named_params_and_buffers(
                    self.args, self.model, convert_to_global_name=False, include_persistent_buffers=True
                )
            )

        if not actor_fwd_only and not managed and delta is not None:
            from relax.distributed.delta_weight_sync.driver import NativeFullFallback

            delta_native_probe = delta.auto_select.should_record_native_catalog()

            gloo_group = get_gloo_group()
            delta_endpoints: list[Any] = []
            ep_error: list[str | None] = [None]
            if dist.get_rank(group=gloo_group) == 0:
                try:
                    delta_endpoints = self._build_delta_endpoints()
                except Exception as exc:
                    ep_error[0] = f"{type(exc).__name__}: {exc}"
            dist.broadcast_object_list(ep_error, src=dist.get_process_group_ranks(gloo_group)[0], group=gloo_group)
            if ep_error[0] is not None:
                raise RuntimeError(f"Delta endpoint setup failed: {ep_error[0]}")

            def _retire_and_fallback_delta(stage: str, exc: NativeFullFallback, group) -> None:
                nonlocal delta
                assert delta is not None
                if dist.get_rank(group=group) == 0:
                    logger.warning("%s falling back permanently to native FULL: %s", stage, exc)
                delta.retire_in_pause_window(delta_endpoints, group=group)
                delta.mark_permanent_fallback()
                if not delta.auto_select.pending_retire:
                    self.delta_exporter = None
                delta = None

            if delta.auto_select.pending_retire:
                delta.retire_in_pause_window(delta_endpoints, group=gloo_group)
                if not delta.auto_select.pending_retire:
                    self.delta_exporter = None
                delta = None
            elif not delta.auto_select.should_run_native_full():
                try:
                    delta.synchronize(
                        _delta_weights_getter,
                        endpoints=delta_endpoints,
                        version=str(self.weight_version),
                        group=gloo_group,
                    )
                    delta_synced = True
                except NativeFullFallback as exc:
                    _retire_and_fallback_delta("Delta weight sync", exc, gloo_group)
                    self._rebuild_native_rollout_groups_for_fallback()
            elif delta_native_probe:
                try:
                    delta.enable_native_observation(delta_endpoints, group=gloo_group)
                except NativeFullFallback as exc:
                    _retire_and_fallback_delta("Delta native observation", exc, gloo_group)
                    delta_native_probe = False

        use_shard_p2p_step = (
            getattr(self, "_use_shard_p2p", False)
            and not delta_synced
            and not actor_fwd_only
            and not self._lora_enabled
            and not managed
        )
        if not (delta_synced and rollout_only):
            pbar = tqdm(desc=f"[{self._group_name}] Update weights") if self._is_pp_src_rank else None
            native_actor_fwd_only = actor_fwd_only or delta_synced
            if use_shard_p2p_step:
                self._rollout_version_updated_by_bucket = False
                self._update_weights_via_shard_p2p(rollout_only=rollout_only, pbar=pbar)
            else:
                self._run_distributed_weight_passes(
                    rollout_only=rollout_only, actor_fwd_only=native_actor_fwd_only, pbar=pbar
                )
            if not rollout_only and not self._skip_empty_actor_fwd_ref_sync:
                self._finish_actor_fwd_ref_sync(managed=managed)

        # Adapter mode: (re)register the trained LoRA adapter on every rollout engine. The base
        # was already broadcast above on the first sync; the adapter itself is broadcast over the
        # same NCCL group (no disk). Must run on ALL ranks (the export/gather inside are
        # collective); only rank 0 issues the HTTP fan-out and drives the broadcast.
        #
        # The failure is captured rather than propagated on the spot: generation is currently
        # PAUSED (see /pause_generation above) and only rank 0 can fail here, so an immediate
        # raise would leave every other rank blocked in the collective below. Share the
        # verdict first, then fail on every rank while keeping generation paused: the
        # Controller/entrypoint tears down engines whose weights may be partially updated.
        push_error: Exception | None = None
        if managed and not actor_fwd_only:
            if pause_rollout:
                if reload_quantized_base:
                    self._rollout_control_request(
                        "/post_process_weights",
                        {"restore_weights_before_load": False, "post_process_quantization": True},
                    )
                # Publication probes use /generate, so admission must reopen
                # after base synchronization, before the first publication.
                run_on_training_rank_zero(
                    lambda: _await_rollout_futures(self._batch_request("/continue_generation")),
                    phase="initial LoRA base resume",
                )
                self._lora_sync.base_sync_done = True
            self._publish_managed_lora()
        elif self._lora_adapter_mode and not actor_fwd_only:
            try:
                # Advance the ordinal only after a confirmed publish: the
                # collective delta-skip returns False on every rank (the skip
                # decision is collective), and a push failure raises into the
                # shared push_error path before generation resumes, so the
                # advance below never runs on a failed or skipped call.
                if self._push_lora_adapter_distributed(first_sync=not self._lora_sync.adapter_loaded):
                    self.weight_version += 1
            except Exception as e:  # shared with the other ranks below
                logger.exception("LoRA adapter push failed; keeping generation paused for shutdown")
                push_error = e

        if not actor_fwd_only and not managed:
            # MAX over gloo: rank 0 is the only rank that can observe the push failure, so
            # without this the other ranks would take the success path and desync. Gated on
            # the (rank-uniform) adapter-mode flag so no other path pays for the collective.
            if self._lora_adapter_mode:
                flag = torch.tensor([1 if push_error is not None else 0], dtype=torch.int32)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=get_gloo_group())
                if bool(flag.item()):
                    raise RuntimeError(
                        "LoRA adapter push to the rollout engines failed; generation remains paused "
                        "until the failed weight update is shut down."
                    ) from push_error
                self._lora_sync.adapter_loaded = True
                self._lora_sync.base_sync_done = True
            if reload_quantized_base:
                self._rollout_control_request(
                    "/post_process_weights",
                    {"restore_weights_before_load": False, "post_process_quantization": True},
                )
            if not delta_synced and delta is not None and delta.auto_select.should_capture_baseline():
                from relax.distributed.delta_weight_sync.driver import NativeFullFallback

                try:
                    delta.capture_native_baseline(
                        _delta_weights_getter,
                        version=str(self.weight_version),
                        group=get_gloo_group(),
                    )
                    delta_captured_native = True
                except NativeFullFallback as exc:
                    _retire_and_fallback_delta("Delta baseline capture", exc, get_gloo_group())
            # Adapter mode stamps the served ordinal inside _broadcast_adapter
            # (one confirmed stamp per publish, and none on a delta-skip), and
            # delta sync stamps the version inside its own apply path.
            needs_explicit_version = self.param_filter.active and not self._lora_adapter_mode and not delta_synced
            if use_shard_p2p_step and not needs_explicit_version:
                updated_local = int(getattr(self, "_rollout_version_updated_by_bucket", False))
                if dist.is_initialized():
                    flag_ver = torch.tensor([updated_local], dtype=torch.int32)
                    dist.all_reduce(flag_ver, op=dist.ReduceOp.MAX, group=get_gloo_group())
                    updated_any = bool(flag_ver.item())
                else:
                    updated_any = bool(updated_local)
                needs_explicit_version = not updated_any
            if needs_explicit_version:
                self._rollout_control_request(
                    "/update_weight_version", {"new_version": str(self.weight_version), "abort_all_requests": False}
                )
            self._rollout_control_request(
                "/continue_generation",
                {"wait_for_completion": True}
                if (delta_synced or delta_captured_native or delta_native_probe)
                else None,
            )
            delta_after = getattr(self, "delta_exporter", None)
            if (delta_synced or delta_captured_native) and delta_after is not None:
                delta_after.finish_delivery()
            # NOTE: _rollout_control_request already completes a full Gloo broadcast across
            # all ranks; rollout proxy actors are intentionally kept alive across weight
            # updates so init_process_group_for_rollout can reuse them (and the NCCL
            # group) when the topology is unchanged. They are torn down only when the
            # topology actually changes (inside init_process_group_for_rollout's
            # rebuild path).

        # Free the per-call merge-mode adapter cache (full tensors) before reclaiming CUDA memory.
        self._lora_adapter_full = None
        # Release fragmented CUDA reserved memory left behind by the
        # all_gather + HF-convert buffers that were allocated and freed
        # during the weight update loop.  Without this, the caching
        # allocator keeps large reserved blocks that are internally
        # fragmented, which can cause OOM when the optimizer later tries
        # to allocate contiguous Adam state buffers.
        device_module.empty_cache()
        self.param_filter.complete(consumers)
        if not rollout_only:
            self._raw_sync_world_size = max(self._raw_sync_world_size, self._raw_target_world_size)

    def _finish_actor_fwd_ref_sync(self, *, managed: bool = True) -> None:
        def finish_actor_fwd_sync() -> None:
            payload = {
                "names": ["weight_updated_stop"],
                "dtypes": [],
                "shapes": [],
                "group_name": "end",
            }
            logger.info("start post end send_weight_meta to actor fwd nodes...")
            response = self.http_client.post(f"{self.coordinator_url}/send_weight_meta", json=payload)
            response.raise_for_status()

        if managed:
            from relax.engine.lora_versions.training import run_on_training_rank_zero

            run_on_training_rank_zero(finish_actor_fwd_sync, phase="actor_fwd weight completion")
        elif dist.get_rank() == 0:
            finish_actor_fwd_sync()
        dist.barrier(group=get_gloo_group())

    def _rollout_control_request(self, endpoint: str, payload: dict | None = None) -> None:
        """Await receiver lifecycle operations and share failures with every
        trainer."""
        group = get_gloo_group()
        status = [None]
        if dist.get_rank(group=group) == 0:
            try:
                _await_rollout_futures(self._batch_request(endpoint, payload))
            except Exception as exc:
                status[0] = str(exc)
        dist.broadcast_object_list(status, src=0, group=group)
        if status[0] is not None:
            raise RuntimeError(f"Rollout {endpoint} failed: {status[0]}")

    def _should_sync_tensor(self, name: str, tensor: torch.Tensor) -> bool:
        # Preserve live Parameter eligibility for detached snapshots.
        live_param_names = getattr(self, "_live_param_global_names", None)
        return (
            not self._use_bridge
            or isinstance(tensor, torch.nn.Parameter)
            or (live_param_names is not None and name in live_param_names)
            or self._bridge_converter.can_convert(name)
        )

    def _sync_pp_src_action(self, action: Callable[[], Any], *, context: str) -> Any:
        """Run `action` on `_is_pp_src_rank` and broadcast `(error_str,
        result)` across all ranks in this PP stage so TP/DP/CP/EP peers fail
        together instead of entering the next collective and deadlocking."""
        mpu = getattr(getattr(self, "_megatron", None), "mpu", None)
        if (
            mpu is None
            or not callable(getattr(mpu, "get_tensor_and_data_parallel_group", None))
            or not hasattr(dist, "is_initialized")
            or not dist.is_initialized()
            or (
                callable(getattr(mpu, "model_parallel_is_initialized", None))
                and not mpu.model_parallel_is_initialized()
            )
        ):
            return action() if self._is_pp_src_rank else None
        control_group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
        if control_group is None or dist.get_world_size(control_group) <= 1:
            return action() if self._is_pp_src_rank else None
        source_rank = dist.get_global_rank(control_group, 0)
        error: Exception | None = None
        status: list[Any] = [None, None]
        if self._is_pp_src_rank:
            try:
                status[1] = action()
            except Exception as exc:
                error = exc
                status[0] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(status, src=source_rank, group=control_group)
        if status[0] is not None:
            if error is not None:
                raise error
            raise RuntimeError(f"{context} failed on PP source rank {source_rank}: {status[0]}")
        return status[1]

    def _run_distributed_weight_passes(
        self,
        *,
        rollout_only: bool,
        actor_fwd_only: bool,
        pbar: tqdm | None,
        skip_rollout_names: frozenset[str] = frozenset(),
        run_non_experts: bool = True,
        run_experts: bool = True,
    ) -> None:
        """Run native non-expert and expert broadcast loops with optional per-
        parameter rollout skip (used for Shard P2P `<1%` fallback and decoupled
        `actor_fwd`/`reference` sync)."""

        def _sync_pass_error(pass_err: str | None, context: str) -> None:
            gloo_group = get_gloo_group()
            if (
                gloo_group is not None
                and hasattr(dist, "is_initialized")
                and dist.is_initialized()
                and hasattr(dist, "all_reduce")
                and hasattr(dist, "all_gather_object")
            ):
                from relax.backends.megatron.weight_update.utils import raise_if_any_rank_failed

                raise_if_any_rank_failed(pass_err, gloo_group, context)
                return
            if pass_err is not None:
                raise RuntimeError(f"{context}: {pass_err}")
            dist.barrier(group=gloo_group)

        non_exp_err: str | None = None
        if run_non_experts:
            try:
                buffer_size = 0
                src_err_box: list[Exception | None] = [None]
                converted_named_tensors: list[tuple[str, torch.Tensor]] = []
                origin_named_tensors: list[tuple[str, torch.Tensor]] = []
                non_exp_filter = (
                    (lambda n: ".experts." not in n and n not in skip_rollout_names)
                    if (rollout_only and skip_rollout_names)
                    else (lambda n: ".experts." not in n)
                )
                for name, param in self._named_params_and_buffers(name_filter=non_exp_filter):
                    if not self._should_sync_tensor(name, param):
                        continue
                    skip_rollout = name in skip_rollout_names
                    if rollout_only and skip_rollout:
                        continue
                    buffer_size = self._update_weight_from_distributed(
                        name,
                        param,
                        converted_named_tensors,
                        origin_named_tensors,
                        buffer_size,
                        rollout_only,
                        actor_fwd_only,
                        pbar=pbar,
                        skip_rollout=skip_rollout,
                        src_err_box=src_err_box,
                    )

                def _flush_final_non_experts() -> None:
                    if src_err_box[0] is not None:
                        raise src_err_box[0]
                    if not (converted_named_tensors or origin_named_tensors):
                        return
                    if not rollout_only:
                        self._update_bucket_weights_from_distributed_for_actor_fwd_ref(origin_named_tensors)
                    if converted_named_tensors and not actor_fwd_only:
                        if self._rollout_bucket_splitter is not None:
                            self._rollout_bucket_splitter(converted_named_tensors, require_complete=True)
                        self._update_bucket_weights_from_distributed(converted_named_tensors, pbar=pbar)
                        converted_named_tensors.clear()
                    origin_named_tensors.clear()

                self._sync_pp_src_action(_flush_final_non_experts, context="non-expert final weight flush")
            except Exception as exc:
                non_exp_err = f"{type(exc).__name__}: {exc}"
        _sync_pass_error(non_exp_err, "native non-expert weight pass failed")

        exp_err: str | None = None
        if run_experts:
            try:
                if self._lora_adapter_mode and getattr(self.args, "num_experts", 0):
                    # Adapter mode + MoE: the expert delta reaches the rollout as a pure adapter via the
                    # /update_lora_from_distributed push, so the expert base is converted for rollout only on
                    # the first sync (base is frozen in LoRA training). actor_fwd/reference has no adapter
                    # transport of its own, so every sync it receives the current expert adapter folded
                    # into the base weight{N} (its own expert adapters are zeroed at init). Two passes,
                    # each with the specialized rollout_only/actor_fwd_only flag, express the pure-vs-folded
                    # divergence without changing the expert-bucket arity (merge/dense stay single-pass).
                    if not actor_fwd_only and not self._lora_skip_rollout_base:
                        self._run_expert_pass(
                            rollout_only=True, actor_fwd_only=False, pbar=pbar, skip_rollout_names=skip_rollout_names
                        )
                    if not rollout_only:
                        self._run_expert_pass(
                            rollout_only=False, actor_fwd_only=True, pbar=pbar, skip_rollout_names=skip_rollout_names
                        )
                else:
                    self._run_expert_pass(
                        rollout_only=rollout_only,
                        actor_fwd_only=actor_fwd_only,
                        pbar=pbar,
                        skip_rollout_names=skip_rollout_names,
                    )
            except Exception as exc:
                exp_err = f"{type(exc).__name__}: {exc}"
        _sync_pass_error(exp_err, "native expert weight pass failed")

    def _shard_p2p_audit_zero_draft(self) -> bool | list[bool]:
        if not getattr(self.args, "enable_mtp_training", False):
            return False
        topo = getattr(self, "rollout_topology", {}) or {}
        return [
            bool((info.get("metadata") or {}).get("sync_nextn_draft"))
            if isinstance(info := topo.get(r, topo.get(str(r))), Mapping)
            else False
            for r in sorted(self.rollout_engines.keys())
        ]

    def _update_weights_via_shard_p2p(self, *, rollout_only: bool, pbar: tqdm | None) -> None:
        """Disaggregated/Hybrid Shard P2P direct weight sync (`Actor ->
        Rollout`) with native fallback and decoupled `actor_fwd`/`reference`
        raw broadcast."""
        from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
            ConsistencyAuditSession,
            ShardP2PDriver,
            _raise_if_any_rank_failed,
        )
        from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import (
            UnifiedMegatronSource,
            collect_direct_local_sources,
            compute_logical_model_bytes,
            resolve_direct_megatron_params,
        )

        t_start = time.monotonic()
        gloo_group = get_gloo_group()
        rank = dist.get_rank(group=gloo_group)
        world_size = dist.get_world_size(group=gloo_group)
        cur_device = self.device if isinstance(self.device, torch.device) else torch.device("cuda", int(self.device))

        ordered_engines: list[Any] = []
        ordered_gpu_counts: list[int] = []
        if rank == 0:
            ordered_engines, ordered_gpu_counts = self._shard_p2p_ordered_engines()

        _launch_shard_p2p_rpc = self._make_shard_p2p_rpc_launcher(ordered_engines, ordered_gpu_counts)

        def _call_shard_p2p_rpc(engine: Any, payload: list[tuple[str, torch.Tensor]]) -> Mapping[str, Any]:
            return ray.get(_launch_shard_p2p_rpc(engine, payload))

        mpu = getattr(getattr(self, "_megatron", None), "mpu", None)
        if self._shard_p2p_parallel_coords is None and mpu is not None and mpu.model_parallel_is_initialized():
            self._shard_p2p_parallel_coords = UnifiedMegatronSource._parallel_coords(global_rank=rank)

        audit: ConsistencyAuditSession | None = None
        if getattr(self.args, "check_shard_p2p_weight_consistency", False) and self.weight_version == 1:
            audit = ConsistencyAuditSession.capture_native_baseline(
                engines=ordered_engines,
                rank=rank,
                gloo_group=gloo_group,
                rpc_launcher=_launch_shard_p2p_rpc,
                rpc_waiter=ray.get,
                label="Shard P2P async",
                run_native_sync=lambda: self._run_distributed_weight_passes(
                    rollout_only=True, actor_fwd_only=False, pbar=pbar
                ),
                post_baseline=device_module.empty_cache,
                zero_draft=self._shard_p2p_audit_zero_draft() if rank == 0 else False,
            )

        need_bind = (
            self._shard_p2p_driver is None
            or self._shard_p2p_bound_signature != self._shard_p2p_active_topology_signature
        )
        if not need_bind and self._shard_p2p_driver is not None:
            need_bind = self._shard_p2p_driver.check_eplb_layout_changed(
                rollout_engines=ordered_engines,
                async_rpc_launcher=_launch_shard_p2p_rpc,
                rpc_waiter=ray.get,
            )
        if need_bind:
            # Invalidate prior bound state up-front so any failure during rebind
            # leaves bound signature cleared and forces clean rebind on retry.
            self._shard_p2p_bound_signature = None
            self._shard_p2p_quant_recipes = {}
            slot_bytes = max(1, int(getattr(self.args, "shard_p2p_staging_buffer_size", 128))) * 1024 * 1024
            try:
                prep_err: str | None = None
                local_weights: list[tuple[str, torch.Tensor]] = []
                source_regions: list[Any] = []
                m2l: dict[str, set[str]] = {}
                candidate_specs: dict[str, dict[str, Any]] = {}
                source_tensors: dict[str, torch.Tensor] = {}
                quant_recipes: dict[str, Any] = {}
                try:
                    if self._shard_p2p_driver is None or self._shard_p2p_driver.slot_bytes != slot_bytes:
                        if self._shard_p2p_driver is not None:
                            self._shard_p2p_driver.close()
                        self._shard_p2p_driver = ShardP2PDriver(
                            rank=rank,
                            local_rank=cur_device.index or 0,
                            world_size=world_size,
                            gloo_group=gloo_group,
                            slot_bytes=slot_bytes,
                            device=cur_device,
                        )
                    local_weights = list(self._iter_shard_p2p_local_weights())
                    source_regions, m2l, candidate_specs, source_tensors = collect_direct_local_sources(
                        rank,
                        local_weights,
                        bridge_converter=self._bridge_converter,
                        args=self.args,
                        parallel_coords=self._shard_p2p_parallel_coords,
                        quantization_config=self.quantization_config,
                        out_quant_recipes=quant_recipes,
                    )
                except Exception as exc:
                    prep_err = str(exc) or type(exc).__name__
                _raise_if_any_rank_failed(prep_err, gloo_group, "Shard P2P async local source preparation failed")

                local_live_gpu = int(all(t.device.type == "cuda" for t in source_tensors.values()))
                live_gpu_flag = torch.tensor([local_live_gpu], dtype=torch.int32, device="cpu")
                dist.all_reduce(live_gpu_flag, op=dist.ReduceOp.MIN, group=gloo_group)
                source_is_live_gpu = bool(live_gpu_flag.item())
                logical_total_bytes = compute_logical_model_bytes(
                    local_weights,
                    parallel_coords=self._shard_p2p_parallel_coords,
                    gloo_group=gloo_group,
                    rank=rank,
                )

                schedule = self._shard_p2p_driver.plan_and_bind(
                    rollout_engines=ordered_engines,
                    source_regions=source_regions,
                    all_logical_params=sorted(candidate_specs.keys()),
                    rpc_caller=_call_shard_p2p_rpc,
                    candidate_specs=candidate_specs,
                    async_rpc_launcher=_launch_shard_p2p_rpc,
                    rpc_waiter=ray.get,
                    engine_gpu_counts=ordered_gpu_counts,
                    source_is_live_gpu=source_is_live_gpu,
                    replica_total_bytes=None
                    if (self.quantization_config or quant_recipes)
                    else (logical_total_bytes if logical_total_bytes > 0 else None),
                )
                direct_megatron = resolve_direct_megatron_params(
                    rank=rank,
                    world_size=world_size,
                    gloo_group=gloo_group,
                    local_megatron_to_logical=m2l,
                    direct_logical_params=schedule.direct_logical_params,
                    local_weights=local_weights,
                    parallel_coords=self._shard_p2p_parallel_coords,
                )
                local_fb_non_exp = any(
                    ".experts." not in name and name not in direct_megatron for name, _ in local_weights
                )
                local_fb_exp = any(".experts." in name and name not in direct_megatron for name, _ in local_weights)
                fb_flags = torch.tensor([int(local_fb_non_exp), int(local_fb_exp)], dtype=torch.int32, device="cpu")
                dist.all_reduce(fb_flags, op=dist.ReduceOp.MAX, group=gloo_group)
            except Exception:
                self._shard_p2p_bound_signature = None
                self._shard_p2p_quant_recipes = {}
                raise

            self._shard_p2p_direct_megatron_params = direct_megatron
            self._shard_p2p_quant_recipes = quant_recipes
            self._shard_p2p_has_fallback_non_experts = bool(fb_flags[0].item())
            self._shard_p2p_has_fallback_experts = bool(fb_flags[1].item())
            self._shard_p2p_bound_signature = self._shard_p2p_active_topology_signature
            if rank == 0:
                direct_pct = (
                    100.0 * schedule.direct_replica_bytes / schedule.total_replica_bytes
                    if schedule.total_replica_bytes > 0
                    else 0.0
                )
                logger.info(
                    "[Shard P2P async] bound fp=%s direct_hf=%d direct_megatron=%d fallback_hf=%d "
                    "direct_gib=%.2f direct_pct=%.2f%% fb_non_exp=%s fb_exp=%s live_gpu=%s "
                    "local_gib=%.2f remote_gib=%.2f waves=%d",
                    schedule.topology_fingerprint[:12],
                    len(schedule.direct_logical_params),
                    len(direct_megatron),
                    len(schedule.fallback_logical_params),
                    schedule.direct_replica_bytes / 1024**3,
                    direct_pct,
                    self._shard_p2p_has_fallback_non_experts,
                    self._shard_p2p_has_fallback_experts,
                    source_is_live_gpu,
                    schedule.total_local_bytes / 1024**3,
                    schedule.total_remote_bytes / 1024**3,
                    schedule.num_waves,
                )
        else:
            assert self._shard_p2p_driver is not None and self._shard_p2p_driver.schedule is not None
            my_slots = self._shard_p2p_driver.schedule.slots_by_src.get(rank, ())
            q_recipes = self._shard_p2p_quant_recipes
            needed_params = {
                (q_recipes[pname].base_param if pname in q_recipes else pname)
                for slot in my_slots
                for pname, _, _, _ in slot.source_chunk.param_slices
            }
            source_tensors = {
                name: tensor.detach() for name, tensor in self._iter_shard_p2p_local_weights() if name in needed_params
            }

        def _reset_bound_signature() -> None:
            self._shard_p2p_bound_signature = None

        assert self._shard_p2p_driver is not None and self._shard_p2p_driver.schedule is not None
        num_waves = max(1, self._shard_p2p_driver.schedule.num_waves)
        _launch_sync_rpc = self._make_shard_p2p_rpc_launcher(
            ordered_engines,
            ordered_gpu_counts,
            timeout_s=max(360.0, 120.0 * num_waves + 120.0),
        )

        active_quant_recipes = self._shard_p2p_quant_recipes or None
        if audit is not None:
            self._shard_p2p_sync_seq += 1
            audit.run_pre_sync_verify(
                self._shard_p2p_driver,
                version=self._shard_p2p_sync_seq,
                source_tensors=source_tensors,
                sync_rpc_launcher=_launch_sync_rpc,
                on_error=_reset_bound_signature,
                quant_recipes=active_quant_recipes,
            )

        t_direct0 = time.monotonic()
        self._shard_p2p_sync_seq += 1
        try:
            self._shard_p2p_driver.sync_direct_weights(
                version=self._shard_p2p_sync_seq,
                source_tensors=source_tensors,
                rollout_engines=ordered_engines,
                async_rpc_launcher=_launch_sync_rpc,
                rpc_waiter=ray.get,
                quant_recipes=active_quant_recipes,
            )
        except Exception:
            # Force clean rebind on the next recovery step after any mid-sync failure.
            self._shard_p2p_bound_signature = None
            raise
        t_direct = time.monotonic() - t_direct0

        t_fb0 = time.monotonic()
        self._run_distributed_weight_passes(
            rollout_only=rollout_only,
            actor_fwd_only=False,
            pbar=pbar,
            skip_rollout_names=self._shard_p2p_direct_megatron_params,
            run_non_experts=(not rollout_only) or self._shard_p2p_has_fallback_non_experts,
            run_experts=(not rollout_only) or self._shard_p2p_has_fallback_experts,
        )
        t_fb = time.monotonic() - t_fb0

        if audit is not None:
            audit.verify_final()

        if rank == 0:
            logger.info(
                "[Shard P2P async] v=%d total=%.3fs direct=%.3fs fallback=%.3fs direct_megatron=%d",
                self.weight_version,
                time.monotonic() - t_start,
                t_direct,
                t_fb,
                len(self._shard_p2p_direct_megatron_params),
            )

    def _update_weight_from_distributed(
        self,
        name: str,
        param: torch.Tensor,
        converted_named_tensors: list[tuple[str, torch.Tensor]],
        origin_named_tensors: list[tuple[str, torch.Tensor]],
        buffer_size: int,
        rollout_only=False,
        actor_fwd_only=False,
        pbar: tqdm | None = None,
        skip_rollout: bool = False,
        src_err_box: list[Exception | None] | None = None,
    ) -> int:
        """Gather dense parameters or stream PLE shards into update buckets.

        Returns the synchronized updated buffer size in bytes on every rank in
        the PP stage.
        """
        from relax.backends.megatron.weight_update.qwen_ple_filter import is_bridge_ple_table

        if self._use_bridge and is_bridge_ple_table(name):
            return self._update_ple_weight_from_distributed(
                name,
                param,
                converted_named_tensors,
                origin_named_tensors,
                rollout_only,
                actor_fwd_only,
                pbar,
                skip_rollout=skip_rollout,
                src_err_box=src_err_box,
            )
        param = self._megatron.all_gather_param(self.args, name, param)
        buffer_size = 0 if buffer_size is None else buffer_size
        param_size = param.numel() * param.element_size()
        if buffer_size > 0 and buffer_size + param_size > self.args.update_weight_buffer_size:

            def _flush_bucket() -> int:
                if src_err_box is not None and src_err_box[0] is not None:
                    raise src_err_box[0]
                if not (converted_named_tensors or origin_named_tensors):
                    return 0
                ready = converted_named_tensors
                pending = []
                if self._rollout_bucket_splitter is not None and not actor_fwd_only:
                    ready, pending = self._rollout_bucket_splitter(converted_named_tensors)
                if not rollout_only:
                    self._update_bucket_weights_from_distributed_for_actor_fwd_ref(origin_named_tensors)
                if ready and not actor_fwd_only:
                    self._update_bucket_weights_from_distributed(ready, pbar=pbar)
                if not actor_fwd_only:
                    converted_named_tensors[:] = pending
                origin_named_tensors.clear()
                return sum(tensor.numel() * tensor.element_size() for _, tensor in pending)

            next_size = self._sync_pp_src_action(_flush_bucket, context=f"weight bucket flush before {name}")
            buffer_size = 0 if next_size is None else int(next_size)
        if not self._is_pp_src_rank:
            return buffer_size + param_size
        origin_named_tensors += [(name, param)]
        if not actor_fwd_only and not skip_rollout and not self._lora_skip_rollout_base:
            if self._lora_enabled and is_lora_adapter_param(name):
                # Adapter params never go to the rollout via convert: merge mode folds them into
                # the base weight below; adapter mode pushes them via /update_lora_from_distributed.
                # (They ARE still sent raw to actor_fwd via origin_named_tensors above.)
                pass
            elif src_err_box is None or src_err_box[0] is None:
                try:
                    convert_param = param
                    if self._lora_merge_mode:
                        convert_param = self._merge_full_base(name, param)
                    if self._use_bridge:
                        converted_named_tensors += self._bridge_converter.convert(name, convert_param)
                    else:
                        converted_named_tensors += self._megatron.convert_to_hf(
                            self.args, self.model_name, name, convert_param, self.quantization_config
                        )
                except Exception as exc:
                    if src_err_box is not None:
                        src_err_box[0] = exc
                    else:
                        raise
        buffer_size += param_size
        return buffer_size

    def _update_ple_weight_from_distributed(
        self,
        name: str,
        local_rows: torch.Tensor,
        converted_named_tensors: list[tuple[str, torch.Tensor]],
        origin_named_tensors: list[tuple[str, torch.Tensor]],
        rollout_only: bool,
        actor_fwd_only: bool,
        pbar: tqdm | None,
        skip_rollout: bool = False,
        src_err_box: list[Exception | None] | None = None,
    ) -> int:
        """Assemble shards on all row owners and send from the source."""

        def send_from_source(action: Callable[[], Any]) -> Any:
            return self._sync_pp_src_action(action, context=f"PLE update {name}")

        def flush_rollout_bucket() -> int:
            if not converted_named_tensors or actor_fwd_only:
                return sum(tensor.numel() * tensor.element_size() for _, tensor in converted_named_tensors)
            ready, pending = converted_named_tensors, []
            if self._rollout_bucket_splitter is not None:
                ready, pending = self._rollout_bucket_splitter(converted_named_tensors)
            if ready:
                self._update_bucket_weights_from_distributed(ready, pbar=pbar)
            converted_named_tensors[:] = pending
            return sum(tensor.numel() * tensor.element_size() for _, tensor in converted_named_tensors)

        def flush_previous_weights() -> int:
            if src_err_box is not None and src_err_box[0] is not None:
                raise src_err_box[0]
            if origin_named_tensors and not rollout_only:
                self._update_bucket_weights_from_distributed_for_actor_fwd_ref(origin_named_tensors)
            origin_named_tensors.clear()
            return flush_rollout_bucket()

        remaining_bytes = send_from_source(flush_previous_weights)

        export_hf = not actor_fwd_only and not self._lora_skip_rollout_base and not skip_rollout
        if export_hf and getattr(self.args, "use_megatron_fsdp", False):
            # Bridge streams local rows. Undo only DP sharding, once for both consumers.
            local_rows = self._megatron.fsdp_gather_local_param(local_rows, name)

        if not rollout_only and not self.param_filter.should_skip(name):
            # actor_fwd/ref still consume full Megatron weights. Do not retain
            # that separate payload while streaming the HF shards to rollout.
            gathered = self._megatron.all_gather_param(self.args, name, local_rows)
            try:
                send_from_source(
                    lambda: self._update_bucket_weights_from_distributed_for_actor_fwd_ref([(name, gathered)])
                )
            finally:
                del gathered

        def send_shard(converted: tuple[str, torch.Tensor]) -> int:
            name, shard = converted
            converted_named_tensors.append((name, shard.to(self.device)))
            return flush_rollout_bucket()

        if export_hf:
            # PLE mappings expect local rows and perform an all-reduce per
            # HF shard. Neither gather the full table nor filter non-src ranks.
            with closing(self._bridge_converter.iter_ple_shards(name, local_rows)) as shards:
                for converted in shards:
                    remaining_bytes = send_from_source(lambda converted=converted: send_shard(converted))
                    del converted

        return 0 if remaining_bytes is None else int(remaining_bytes)

    def _run_expert_pass(
        self,
        *,
        rollout_only: bool,
        actor_fwd_only: bool,
        pbar: tqdm | None,
        skip_rollout_names: frozenset[str] = frozenset(),
    ) -> None:
        """One full pass over the grouped-expert params: gather, (optionally)
        fold, bucket-flush.

        Extracted so adapter mode can run it twice (a pure-base rollout pass
        and a folded-base actor_fwd pass) while merge/dense keep a single pass.
        The ``rollout_only`` / ``actor_fwd_only`` flags thread through to the
        per-param handler and the bucket flush unchanged.
        """
        buffer_size = 0
        named_tensors: list[tuple[str, torch.Tensor]] = []
        for name, param in self._named_params_and_buffers(name_filter=lambda n: ".experts." in n):
            if not self._should_sync_tensor(name, param):
                continue
            buffer_size = self._update_expert_weight_from_distributed(
                name,
                param,
                named_tensors,
                buffer_size,
                rollout_only,
                actor_fwd_only,
                pbar=pbar,
                skip_rollout_names=skip_rollout_names,
            )
        if named_tensors:
            self._update_expert_bucket_weights_from_distributed(
                named_tensors,
                rollout_only=rollout_only,
                actor_fwd_only=actor_fwd_only,
                pbar=pbar,
                skip_rollout_names=skip_rollout_names,
            )

    def _update_expert_weight_from_distributed(
        self,
        name: str,
        param: torch.Tensor,
        named_tensors: list[tuple[str, torch.Tensor]],
        buffer_size: int,
        rollout_only: bool = False,
        actor_fwd_only: bool = False,
        pbar: tqdm | None = None,
        skip_rollout_names: frozenset[str] = frozenset(),
    ) -> int:
        """Gather expert parameter across expert-parallel group and buffer it.

        HF conversion is deferred until bucket flush.
        """
        if self._lora_enabled and is_lora_adapter_param(name):
            # Grouped-expert adapters never travel on their own:
            # - merge mode: folded into every base ``weight{N}`` below (serves rollout + actor_fwd).
            # - adapter mode: rollout gets the delta via the ``/update_lora_from_distributed`` push, and
            #   actor_fwd gets it folded into the base on its dedicated pass (see below). Either way
            #   the reference model's own expert adapters are zeroed at init (actor _init), so no
            #   double-count. Skip the raw adapter param here in both modes.
            return buffer_size
        param = self._megatron.all_gather_param(self.args, name, param)

        # Fold this expert's LoRA adapter into its base weight on the owning EP rank (ETP=1, so
        # tp_size=1 and no collective) before it enters the EP-gather + convert path, exactly as
        # the colocate HfWeightIteratorBridge does. Unpaired weights pass through.
        # - merge mode: always fold (the merged base serves both consumers).
        # - adapter mode: fold only on the actor_fwd pass (``actor_fwd_only``); the rollout pass
        #   ships the PURE base once and the delta reaches SGLang via ``/update_lora_from_distributed``.
        if self._lora_merge_mode or (self._lora_adapter_mode and actor_fwd_only):
            param = self._merge_full_base(name, param)

        param_size = param.numel() * param.element_size()
        if (
            buffer_size + param_size
        ) * self._megatron.mpu.get_expert_model_parallel_world_size() > self.args.update_weight_buffer_size:
            if named_tensors:
                self._update_expert_bucket_weights_from_distributed(
                    named_tensors,
                    rollout_only=rollout_only,
                    actor_fwd_only=actor_fwd_only,
                    pbar=pbar,
                    skip_rollout_names=skip_rollout_names,
                )
                buffer_size = 0

        named_tensors.append((name, param))
        buffer_size += param_size
        return buffer_size

    def _update_expert_bucket_weights_from_distributed(
        self,
        named_tensors: list[tuple[str, torch.Tensor]],
        rollout_only: bool = False,
        actor_fwd_only: bool = False,
        pbar: tqdm | None = None,
        skip_rollout_names: frozenset[str] = frozenset(),
    ) -> None:
        """Gather expert partitions, convert to HF format, and broadcast.

        Clears the input buffer when complete.
        """
        names = [name for name, _ in named_tensors]
        all_names = [None] * self._megatron.mpu.get_expert_model_parallel_world_size()

        dist.all_gather_object(all_names, names, group=self._megatron.mpu.get_expert_model_parallel_group())

        for names in all_names:
            assert len(named_tensors) == len(names), f"mismatch names length: {len(named_tensors)} != {len(names)}"

        all_gathered_params = [[] for _ in range(self._megatron.mpu.get_expert_model_parallel_world_size())]
        handles = []
        for i, (_name, param) in enumerate(named_tensors):
            params = [
                torch.empty_like(param.data, device=self.device)
                for _ in range(self._megatron.mpu.get_expert_model_parallel_world_size())
            ]
            handle = dist.all_gather(
                params, param.data, group=self._megatron.mpu.get_expert_model_parallel_group(), async_op=True
            )
            handles.append(handle)
            for ep_rank, names in enumerate(all_names):
                all_gathered_params[ep_rank].append((names[i], params[ep_rank]))
        for handle in handles:
            handle.wait()

        named_tensors.clear()

        def _send_expert_bucket() -> None:
            if self._use_bridge:
                from .shard_p2p.unified_source import iter_bridge_experts

                # Raw receivers also need one global tensor per stacked expert
                # parameter. Rollout exclusions never apply to ActorFwd/Ref.
                experts = iter_bridge_experts(
                    all_gathered_params, self._bridge_converter, skip_rollout_names if rollout_only else frozenset()
                )
            else:
                experts = (pair for rank_params in all_gathered_params for pair in rank_params)
            if not rollout_only:
                experts = list(experts)
                self._update_bucket_weights_from_distributed_for_actor_fwd_ref(experts)
            if not actor_fwd_only:
                converted_hf_tensors = []
                for name, param in experts:
                    if name in skip_rollout_names:
                        continue
                    if self._use_bridge:
                        converted_hf_tensors += self._bridge_converter.convert(name, param)
                    else:
                        converted_hf_tensors += self._megatron.convert_to_hf(
                            self.args, self.model_name, name, param, self.quantization_config
                        )
                if converted_hf_tensors:
                    self._update_bucket_weights_from_distributed(converted_hf_tensors, pbar)
                    converted_hf_tensors.clear()

        self._sync_pp_src_action(_send_expert_bucket, context="expert bucket weight update")
        all_gathered_params.clear()

    def _update_bucket_weights_from_distributed(
        self, converted_named_tensors: list[tuple[str, torch.Tensor]], pbar: tqdm | None = None
    ) -> None:
        """Broadcast a bucket of converted tensors to rollout nodes.

        A remote lock is acquired to avoid NCCL deadlocks during concurrent
        broadcasts. This function blocks until all broadcasts and remote
        updates complete.
        """
        lock_acquired = False
        completed = False
        try:
            while not ray.get(self.lock.acquire.remote()):
                time.sleep(0.1)
            lock_acquired = True
            # Prepare payload for weight update
            weight_payload = {
                "names": [name for name, _ in converted_named_tensors],
                "dtypes": [str(param.dtype).replace("torch.", "") for _, param in converted_named_tensors],
                "shapes": [param.shape for _, param in converted_named_tensors],
                "group_name": self._group_name,
                "weight_version": str(self.weight_version),
                "flush_cache": False,
            }
            weight_payloads = {
                int(rank): {**weight_payload, "selector": "all"}
                if (info.get("metadata") or {}).get("sync_nextn_draft")
                else weight_payload
                for rank, info in self.rollout_topology.items()
            }
            futures = self._batch_request("/update_weights_from_distributed", weight_payloads, get_rank=True)
            delta_rec = getattr(self, "delta_exporter", None)
            if delta_rec is not None and delta_rec.auto_select.should_record_native_catalog():
                delta_rec.record_native_catalog(converted_named_tensors)

            # Broadcast weights via PyTorch distributed
            handles = []
            for _, param in converted_named_tensors:
                handles.append(dist.broadcast(param.data, 0, group=self._model_update_groups, async_op=True))
            for handle in handles:
                handle.wait()
            _await_rollout_futures(futures)  # Ensure remote update completes
            self._rollout_version_updated_by_bucket = True
            completed = True
        finally:
            if lock_acquired:
                try:
                    ray.get(self.lock.release.remote())
                except Exception:
                    if completed:
                        raise
                    # Preserve the original sync error if cluster teardown also
                    # makes releasing the lock fail.
                    logger.exception("Failed to release the DCS weight-update lock after a sync error")
        if pbar is not None:
            pbar.update(1)

    def _update_bucket_weights_from_distributed_for_actor_fwd_ref(
        self, named_tensors: list[tuple[str, torch.Tensor]]
    ) -> None:
        """Broadcast weights to actor_fwd reference models using dist.

        Metadata describing names/shapes/dtypes is sent to a coordinator so
        receiving nodes can allocate buffers, then weights are broadcast using
        the process group set up for actor_fwd reception.
        """
        if self._skip_empty_actor_fwd_ref_sync:
            return
        if self._model_update_groups_for_actor_fwd_ref is None:
            raise RuntimeError("Actor_fwd/reference weight-update group is not initialized")
        # Prepare metadata for weight transfer
        pp_rank = self._megatron.mpu.get_pipeline_model_parallel_rank()
        group_name = f"update_actor_pp_{pp_rank}"
        payload = {
            "names": [name for name, _ in named_tensors],
            "dtypes": [str(param.dtype).replace("torch.", "") for _, param in named_tensors],
            "shapes": [list(param.shape) for _, param in named_tensors],
            "group_name": group_name,
        }
        response = self.http_client.post(
            f"{self.coordinator_url}/send_weight_meta",
            json=payload,
        )
        response.raise_for_status()
        handles = []
        for _, param in named_tensors:
            handles.append(
                dist.broadcast(param.data, 0, group=self._model_update_groups_for_actor_fwd_ref, async_op=True)
            )
        for handle in handles:
            handle.wait()

    def recv_weight(self):
        """Poll coordinator for weight metadata and receive broadcasts.

        This method is intended for actor_fwd processes: it queries the
        coordinator for pending weight metadata, allocates receives, and then
        performs dist.broadcast to get actual tensors into local models. The
        loop ends when a special 'weight_updated_stop' marker is seen.
        """
        index = 0
        long_poll_wait_s = float(getattr(self.args, "dcs_recv_weight_meta_wait_timeout_s", 20.0))
        # Ensure read timeout is longer than long-poll wait duration.
        recv_timeout = httpx.Timeout(connect=5.0, read=max(long_poll_wait_s + 5.0, 10.0), write=30.0, pool=30.0)
        while True:
            try:
                response = self.http_client.get(
                    f"{self.coordinator_url}/recv_weight_meta",
                    params={"index": index, "wait_timeout_s": long_poll_wait_s},
                    timeout=recv_timeout,
                )
            except httpx.ReadTimeout:
                # Long-poll timed out without new metadata; continue waiting.
                continue
            response.raise_for_status()
            data = response.json()
            if not data:
                continue
            for metadata in data:
                index += 1
                names = metadata.get("names")
                # termination marker
                if names and names[0] == "weight_updated_stop":
                    dist.barrier(get_gloo_group())
                    if dist.get_rank() == 0:
                        response = self.http_client.get(f"{self.coordinator_url}/clear_weight_meta")
                        response.raise_for_status()

                    logger.info("Received final weight update marker for actor_fwd nodes")
                    return

                dtypes = metadata.get("dtypes")
                shapes = metadata.get("shapes")
                group_name = metadata.get("group_name")
                weights: list[tuple[str, torch.Tensor]] = []
                handles = []
                for name, dtype, shape in zip(names, dtypes, shapes):
                    target_dtype = dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
                    weight = torch.empty(shape, dtype=target_dtype, device=self.device)
                    handles.append(
                        torch.distributed.broadcast(
                            weight,
                            src=0,
                            group=self._model_update_groups_for_actor_fwd_ref[group_name],
                            async_op=True,
                        )
                    )
                    weights.append((name, weight))
                for handle in handles:
                    handle.wait()

                self._megatron.load_weight(self.args, self.model, weights)

    # ------------------------------------------------------------------
    # LoRA weight sync (fully-async)
    # ------------------------------------------------------------------

    def _assert_moe_etp_supported(self) -> None:
        """Fail loud (once) if MoE LoRA expert folding is combined with expert-
        TP > 1.

        Grouped-expert folding merges each adapter into its base locally on the
        owning EP rank with tp_size=1 (no expert-TP collective). This happens
        in merge mode always, and in adapter mode on the actor_fwd fold pass.
        Expert-TP > 1 would need an ETP all-gather reached by only the single
        owning rank -> deadlock; mirror the colocate constraint
        (HfWeightIteratorBridge.__init__). EP (expert-model-parallel) may still
        be > 1; dense models are unaffected. This lives on the actor-side push
        path (not __init__), because the SAME backend class is also constructed
        on rollout/SGLang engines where the Megatron expert groups are not
        initialized (get_expert_tensor_parallel_world_size() -> None).
        """
        if self._lora_moe_etp_checked or not getattr(self.args, "num_experts", 0):
            return
        etp = self._megatron.mpu.get_expert_tensor_parallel_world_size()
        assert etp == 1, (
            f"MoE LoRA expert folding requires --expert-tensor-parallel-size 1 (got {etp}). "
            "This applies to merge mode and to adapter mode when actor_fwd/reference is present "
            "(off-policy) — the actor_fwd expert delta is folded into the base with tp_size=1. "
            "Set ETP=1 (EP may stay > 1); adapter mode with ETP > 1 is only supported fully "
            "on-policy (no actor_fwd, so no fold)."
        )
        self._lora_moe_etp_checked = True

    def _collect_full_adapter_tensors(self) -> dict[str, dict[str, torch.Tensor]]:
        """TP-gather every LoRA adapter param to a FULL tensor, keyed by base-
        weight prefix.

        Merge mode uses this so each base weight can be folded with its adapter
        (tp_size=1, no further collective) inside the PP-src-only convert step.
        Adapter mode reuses it for the actor_fwd expert fold pass (experts
        only; non-expert entries are collected but never looked up there).
        Called on ALL ranks in identical param order at the top of
        ``update_weights_for_rollout`` so the TP all-gathers stay in lockstep.
        Adapter tensors are small; gathering them here (in addition to the main
        loop's gather for actor_fwd) is cheap.
        """
        adapter_full: dict[str, dict[str, torch.Tensor]] = {}
        for name, param in self._megatron.named_params_and_buffers(self.args, self.model):
            if not is_lora_adapter_param(name):
                continue
            prefix = self._megatron.adapter_base_prefix(name)
            if ".experts." in name or not getattr(param, "tensor_model_parallel", False):
                full = param.data
            else:
                # For the merge only, gather LoRA B in the same gate/up row order as its FC1 base.
                gather_name = f"{prefix}.weight" if name.endswith(".linear_fc1.adapter.linear_out.weight") else name
                full = self._megatron.all_gather_param(self.args, gather_name, param)
            slot = adapter_full.setdefault(prefix, {})
            slot["in" if ".linear_in." in name else "out"] = full
        return adapter_full

    def _merge_full_base(self, name: str, param: torch.Tensor) -> torch.Tensor:
        """Return ``base + (alpha/dim)·(B @ A)`` as a NEW full tensor (merge mode).

        ``param`` is the already-TP-gathered full base weight; the paired adapter tensors were
        gathered to full in ``_collect_full_adapter_tensors``. Uses ``LoRAMerge`` with
        ``tp_group=None`` so no collective runs here (safe on the PP-src-only path). Never mutates
        ``param`` (which may alias the model's live weight when TP=1). Unpaired weights
        (layernorm/embed/router) pass through unchanged.

        For grouped MoE experts, ``name`` is a per-expert base ``...experts.<proj>.to_wrap.weight{N}``
        (global index N) while its adapter is a single grouped tensor on the owning EP rank. When
        that adapter is per-expert (3D) the local expert slice is
        selected before merging; a 2D shared adapter is used as-is by every local expert. Mirrors
        the colocate ``HfWeightIteratorBridge._merge_base_with_adapter`` (with tp_size=1 since
        MoE merge requires ETP=1).
        """
        slot = self._lora_adapter_full.get(self._megatron.base_param_prefix(name)) if self._lora_adapter_full else None
        if not slot or "in" not in slot or "out" not in slot:
            return param

        try:
            # Megatron-Bridge >= 0.6.0 moved LoRAMerge into its own module.
            from megatron.bridge.peft.lora_merge import LoRAMerge
        except ImportError:  # bridge <= 0.5.x
            from megatron.bridge.peft.lora import LoRAMerge

        linear_in = slot["in"].float()
        linear_out = slot["out"].float()
        if ".experts." in name and linear_in.ndim > 2:
            ep_size = self._megatron.mpu.get_expert_model_parallel_world_size()
            ep_rank = self._megatron.mpu.get_expert_model_parallel_rank()
            global_idx = int(re.search(r"weight(\d+)$", name).group(1))
            local_idx = global_idx - ep_rank * self.args.num_experts // ep_size
            linear_in = linear_in[local_idx]
            linear_out = linear_out[local_idx]

        return (
            LoRAMerge()
            .merge(
                param.float(),
                linear_out,
                linear_in,
                self.args.lora_alpha,
                self.args.lora_rank,
                tp_group=None,
            )
            .to(param.dtype)
        )

    def _push_lora_adapter_distributed(self, *, first_sync: bool) -> bool:
        """Export the HF adapter and broadcast it to every rollout SGLang
        engine over the existing NCCL weight-update group — no disk IO.

        Returns whether this call published a NEW ordinal (``True`` only after
        the first base sync: the caller advances ``weight_version`` to it). The
        first-sync adapter push rides the base publication the entry site
        already counted, and the collective delta-skip publishes nothing — in
        both cases ``False``, so the caller must not advance again.

        Every push broadcasts the same exported HF-format adapter (bridge TP-
        gathers each tensor, then a PP gather to rank 0); the first-sync push
        differs only in which ordinal it stamps.

        Mirrors the base-weight NCCL path (``_update_bucket_weights_from_distributed``):
        rank 0 fans out metadata via ``_batch_request("/update_lora_from_distributed")``
        then broadcasts the adapter tensors ``src=0`` on ``self._model_update_groups``,
        which each engine receives and hands to its ``LoRAManager``. This removes the
        network-FS write (rank 0) + per-engine read (``/load_lora_adapter``) round-trip
        of the previous disk path. Same-name replacement is handled server-side.

        After the engines confirm the load, rank 0 stamps the ordinal generation will
        serve on them via ``/update_weight_version``: unlike the base-weight payload,
        the adapter payload carries no version, so on a post-first-sync publish this
        call is what lets generation labels follow each adapter publish instead of
        staying at the first base sync forever.

        The broadcast is bucketed by ``--update-weight-buffer-size`` so peak device memory
        is one bucket rather than the whole (multi-GB, per-expert) adapter, on this rank and
        on every engine. The bucket boundaries travel in the payload as ``bucket_sizes``.

        Collective contract: every rank runs the export and the PP gather in lockstep;
        only rank 0 (== group src) issues the HTTP fan-out and the broadcast.
        """
        # Delta-skip: skip the whole push when no adapter param changed beyond threshold. MUST be
        # a collective decision (each rank owns different adapter shards) or the gather would hang.
        all_params = dict(self._megatron.named_params_and_buffers(self.args, self.model, convert_to_global_name=False))
        unchanged, new_state = self._lora_sync.should_skip(all_params)
        if not first_sync and unchanged:
            logger.debug("LoRA adapter unchanged on all ranks, skipping adapter push")
            self._lora_sync.prev_state = new_state
            # Nothing reaches the rollout engines, so they keep serving the
            # adapter — and the ordinal — from the previous sync. Returning
            # False is what keeps the caller from advancing ``weight_version``:
            # advancing would label generation's tokens one version newer than
            # the adapter it actually sampled from and read every consumption
            # age one too high.
            return False
        # Every push — first or later — sends the exported HF-format adapter: the
        # bridge TP-gathers each tensor, so broadcasting raw ``all_params`` instead
        # would ship only this rank's TP shard under Megatron names the engine's
        # adapter loader cannot match (vp_stages.*.self_attention.linear_qkv.*),
        # and the first generation batch would fail to fill the LoRA buffers.
        local_adapter = self._lora_sync.export_local_adapter(all_params)
        merged = self._lora_sync.gather_full_adapter(local_adapter, all_gather=False)
        # A first-sync push rides the base publication: the entry site already
        # advanced ``weight_version`` for it and the base payload carried that
        # ordinal, so this stamps the current value and returns False — the caller
        # advances only for a post-first-sync adapter publication below.
        if first_sync:
            self._broadcast_adapter(merged, new_state, stamp_ordinal=self.weight_version)
            return False
        self._broadcast_adapter(merged, new_state, stamp_ordinal=self.weight_version + 1)
        return True

    def _broadcast_adapter(
        self, merged: dict[str, torch.Tensor], new_state: dict[str, torch.Tensor], *, stamp_ordinal: int
    ) -> None:
        """Broadcast one gathered adapter to every rollout engine and stamp the
        served ordinal.

        Shared by the first-sync push (rides the base publication's already-
        advanced ordinal) and the post-first-sync publication (stamps the
        caller's next advance). ``new_state`` is stored as ``prev_state`` only
        after the engines confirm the load, so a failed push leaves the delta
        comparison intact.
        """
        # Only rank 0 holds the full adapter and is src (rank 0) of self._model_update_groups
        # (== "slime-pp_0"); it drives the NCCL broadcast. Other ranks do not participate.
        if dist.get_rank() == 0:
            names = list(merged.keys())
            # Bucket like the base-weight path (_update_bucket_weights_from_distributed): a MoE
            # adapter is multi-GB (e.g. 40 layers x 256 experts x rank 32 ~= 3.4 GiB in BF16), so
            # staging the whole thing on the accelerator would spike this rank AND every receiving
            # engine by the full adapter size — on the engine side that lands on top of the KV
            # cache and OOMs mid-broadcast, which wedges every other participant until the NCCL
            # timeout. The engine buckets by the same explicit counts, so both ends stay in step.
            bucket_sizes = bucket_tensor_counts(
                [merged[name].numel() * merged[name].element_size() for name in names],
                self.args.update_weight_buffer_size,
            )

            # Serialize with the base-weight broadcast lock to avoid NCCL deadlocks.
            while not ray.get(self.lock.acquire.remote()):
                time.sleep(0.1)
            try:
                payload = {
                    "lora_name": LORA_ADAPTER_NAME,
                    "config_dict": self._lora_sync.config_dict(),
                    "names": names,
                    "dtypes": [str(merged[name].dtype).replace("torch.", "") for name in names],
                    "shapes": [list(merged[name].shape) for name in names],
                    "bucket_sizes": bucket_sizes,
                    "group_name": self._group_name,
                    "pinned": False,
                }
                # Fan out metadata (non-blocking) so every engine enters the broadcast recv,
                # then broadcast bucket by bucket, then confirm the remote loads completed.
                futures = self._batch_request("/update_lora_from_distributed", payload)
                offset = 0
                for count in bucket_sizes:
                    # NCCL needs contiguous device tensors; the bridge exports to CPU. Make
                    # contiguous BEFORE the transfer so a non-contiguous tensor costs a host
                    # copy rather than a second device allocation.
                    bucket = [
                        merged[name].contiguous().to(device=self.device) for name in names[offset : offset + count]
                    ]
                    handles = [dist.broadcast(t, 0, group=self._model_update_groups, async_op=True) for t in bucket]
                    for handle in handles:
                        handle.wait()
                    # Release this bucket's device memory before staging the next one.
                    handles.clear()
                    bucket.clear()
                    offset += count
                ray.get(futures)
                # The adapter payload carries no version, so without this the engines keep
                # labeling generation with the first base ordinal — every consumption age
                # would read one too high. The stamp is the ordinal generation will serve
                # after this push: on a first-sync push the entry site already advanced
                # ``weight_version`` and the base payload carried it, so the stamp restates
                # the current value; a later publication stamps the caller's next advance
                # (the caller moves ``weight_version`` to it only after this returns True).
                # The stamp lands before generation resumes; failure flows into the
                # caller's push_error path (fail on every rank, stay paused).
                # ``abort_all_requests=False`` mirrors the ``sglang_engine`` wrapper:
                # generation is already paused here, so no in-flight request needs aborting.
                ray.get(
                    self._batch_request(
                        "/update_weight_version",
                        {"new_version": str(stamp_ordinal), "abort_all_requests": False},
                    )
                )
                logger.info(
                    "[lora-adapter] broadcast %d tensors in %d bucket(s) over %s",
                    len(names),
                    len(bucket_sizes),
                    self._group_name,
                )
            finally:
                ray.get(self.lock.release.remote())
        self._lora_sync.prev_state = new_state


class _RolloutHTTPClient:
    """Shared HTTP client logic for Ray ``RolloutEngine`` and in-process
    ``_LocalRolloutEngine``."""

    def __init__(
        self,
        rank: int,
        node_info: dict[str, Any],
        admin_headers: dict[str, str] | None = None,
        *,
        api_key: str | None = None,
        session: requests.Session | None = None,
        default_request_timeout: float | None = None,
    ):
        self.rank = rank
        self.node_info = node_info
        self.base_url = f"http://{_wrap_ipv6(node_info['ip'])}:{node_info['port']}"
        self._session = session
        self._default_request_timeout = default_request_timeout
        self._hicache_weight_namespace = None
        self._api_request_kwargs = {"headers": {"Authorization": f"Bearer {api_key}"}} if api_key else {}
        self._admin_request_kwargs: dict[str, Any] = {"headers": admin_headers} if admin_headers else {}
        if (node_info.get("metadata") or {}).get("weight_versioned_hicache"):
            from relax.backends.sglang.hicache_weight_namespace import HiCacheWeightNamespace, load_hicache_admin_key

            admin_key = load_hicache_admin_key()
            self._admin_request_kwargs = {"headers": {"Authorization": f"Bearer {admin_key}"}}
            self._hicache_weight_namespace = HiCacheWeightNamespace(self.base_url, admin_api_key=admin_key)

    def _http(self) -> Any:
        return self._session if getattr(self, "_session", None) is not None else requests

    def health(self, timeout: float = 5.0, generate: bool = True, *, check_ready: bool = False) -> bool:
        request_kwargs = getattr(self, "_api_request_kwargs", {})
        if not generate and check_ready:
            ready_response = self._http().get(f"{self.base_url}/ready", timeout=timeout, **request_kwargs)
            ready_response.raise_for_status()
        endpoint = "health_generate" if generate else "get_server_info"
        response = self._http().get(f"{self.base_url}/{endpoint}", timeout=timeout, **request_kwargs)
        response.raise_for_status()
        if not generate:
            payload = response.json()
            if not isinstance(payload, dict) or not payload.get("internal_states"):
                raise RuntimeError(
                    f"RolloutEngine #{getattr(self, 'rank', '?')} /get_server_info returned empty internal_states"
                )
        return True

    def get_server_info(self, timeout: float = 10.0) -> dict[str, Any]:
        """Fetch live SGLang server configuration for admission checks."""
        response = self._http().get(
            f"{self.base_url}/get_server_info",
            timeout=timeout,
            **getattr(self, "_api_request_kwargs", {}),
        )
        response.raise_for_status()
        return response.json()

    def make_request(self, endpoint: str, payload: dict | None = None, timeout: float | None = None) -> Any:
        """Send a synchronous HTTP POST to the rollout node and return JSON."""
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        kwargs = dict(getattr(self, "_admin_request_kwargs", {}))
        effective_timeout = getattr(self, "_default_request_timeout", None) if timeout is None else timeout
        if effective_timeout is not None:
            kwargs["timeout"] = effective_timeout
        response = self._http().post(url, json=payload or {}, **kwargs)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            e.add_note(f"{response.text=}")
            raise
        return response.json()

    def flush_cache(self, weight_version: str | None = None) -> None:
        """Poll the remote server until its cache is flushed or timeout."""
        url = f"{self.base_url}/flush_cache"
        for _ in range(60):
            try:
                kwargs = dict(getattr(self, "_admin_request_kwargs", {}))
                kwargs.setdefault("timeout", 5.0)
                response = self._http().get(url, **kwargs)
                if response.status_code == 200:
                    break
            except NewConnectionError:
                raise
            except Exception as e:
                logger.info(f"Error flushing cache: {e}")
                time.sleep(1)
                continue
        else:
            raise TimeoutError("Timeout while flushing cache.")

        namespace = getattr(self, "_hicache_weight_namespace", None)
        if namespace is not None:
            namespace.prepare(weight_version)


@ray.remote
class RolloutEngine(_RolloutHTTPClient):
    """Ray Actor for handling HTTP requests to rollout nodes."""

    def __init__(
        self,
        rank: int,
        node_info: dict[str, Any],
        admin_headers: dict[str, str] | None = None,
        *,
        api_key: str | None = None,
    ):
        super().__init__(rank, node_info, admin_headers, api_key=api_key)
        logger.info(f"RolloutEngine #{self.rank} initialized for {self.base_url}")


def _await_rollout_futures(refs: Any, *, timeout: float | None = None) -> Any:
    """Resolve either Ray ObjectRefs or local ThreadPoolExecutor Futures."""
    if isinstance(refs, Future):
        return refs.result(timeout=timeout)
    if isinstance(refs, list) and any(isinstance(r, Future) for r in refs):
        deadline = None if timeout is None else time.monotonic() + timeout
        out = []
        for r in refs:
            rem = None if deadline is None else max(0.0, deadline - time.monotonic())
            out.append(r.result(timeout=rem) if isinstance(r, Future) else ray.get(r, timeout=rem))
        return out
    return ray.get(refs) if timeout is None else ray.get(refs, timeout=timeout)


def _wait_rollout_futures(refs: list[Any], *, timeout: float) -> tuple[list[Any], list[Any]]:
    if any(isinstance(r, Future) for r in refs):
        done, pending = wait_futures(refs, timeout=timeout)
        return list(done), list(pending)
    return ray.wait(refs, timeout=timeout, num_returns=len(refs))


def _close_rollout_engine(engine: Any, *, no_restart: bool = False) -> None:
    if isinstance(engine, _LocalRolloutEngine):
        engine.close()
    elif no_restart:
        ray.kill(engine, no_restart=True)
    else:
        ray.kill(engine)


class _LocalRolloutEngine(_RolloutHTTPClient):
    """In-process pooled HTTP rollout client compatible with RolloutEngine's
    ``.remote`` interface, avoiding Ray actor cold-start latency (~36s) and
    extra RPC hops on delta weight sync."""

    def __init__(
        self,
        rank: int,
        node_info: dict[str, Any],
        pool: ThreadPoolExecutor,
        admin_headers: dict[str, str] | None = None,
        *,
        api_key: str | None = None,
    ):
        session = requests.Session()
        session.trust_env = False
        super().__init__(
            rank,
            node_info,
            admin_headers,
            api_key=api_key,
            session=session,
            default_request_timeout=300.0,
        )
        self._pool = pool
        base = super()
        self.health = SimpleNamespace(remote=lambda *a, **kw: self._pool.submit(base.health, *a, **kw))
        self.get_server_info = SimpleNamespace(
            remote=lambda *a, **kw: self._pool.submit(base.get_server_info, *a, **kw)
        )
        self.make_request = SimpleNamespace(remote=lambda *a, **kw: self._pool.submit(base.make_request, *a, **kw))
        self.flush_cache = SimpleNamespace(remote=lambda *a, **kw: self._pool.submit(base.flush_cache, *a, **kw))

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
