# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
import functools
import inspect
import ipaddress
import json
import multiprocessing
import os
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

import ray
import requests
import sglang_router
from packaging.version import parse
from requests.exceptions import ConnectTimeout
from sglang.srt.server_args import ServerArgs
from transformers import PretrainedConfig


try:
    from sglang.srt.server_args import LOAD_FORMAT_CHOICES as _SGLANG_LOAD_FORMAT_CHOICES
except ImportError:
    # Older SGLang releases do not expose the supported load formats. Keep
    # imports working, but fail closed if S3 streaming is requested.
    _SGLANG_LOAD_FORMAT_CHOICES = None

from relax.backends.sglang import model_launch_adapters, should_preload_qwen4_ple
from relax.backends.sglang.genrm_config import genrm_engine_env_vars, genrm_inherits_rollout_config
from relax.backends.sglang.server_process import run_in_session, stop_server_process
from relax.core.node_group_affinity import genrm_elastic_enabled
from relax.distributed.checkpoint_service.client.engine import create_client
from relax.distributed.ray.ray_actor import RayActor
from relax.distributed.scale_weight_sync_precheck import launch_probe, transport_fingerprint
from relax.utils import device as device_utils
from relax.utils import scale_utils
from relax.utils.async_utils import run
from relax.utils.env import Envs
from relax.utils.http_utils import get_host_info, router_worker_base_url
from relax.utils.logging_utils import get_logger
from relax.utils.megatron_peft_utils import convert_megatron_to_sglang_target_modules, is_lora_enabled
from relax.utils.model_source import ModelSource, SGLangLoadPlan
from relax.utils.s3_model_loader import (
    get_s3_model_cached_path,
    is_s3_uri,
    maybe_resolve_s3_model_to_shm,
    resolve_s3_model_metadata_to_shm,
)
from relax.utils.scale_utils import PrecheckProbeCategory, is_sync_colocate


if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.synchronize import Semaphore

    from relax.hot_tune.mode import HotTuneConfig


logger = get_logger(__name__)


@dataclasses.dataclass
class RouterWorkerCleanup:
    actor_id: str
    worker_id: str | None = None
    delete_requested: bool = False
    pd_worker_type: str | None = None
    bootstrap_port: int | None = None
    actor_confirmed_dead: bool = False


def remove_dead_router_worker(
    router_url: str, worker_url: str, cleanup: RouterWorkerCleanup, timeout: float = 10.0
) -> bool:
    """Remove one dead generation before its replacement is created.

    Router 0.3+ enqueues removal by URL even for its ID endpoint. An accepted
    or uncertain DELETE is therefore only polled, never submitted twice.
    """
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("dead Router worker cleanup timed out")
        return min(value, 3.0)

    def workers() -> list[dict]:
        response = requests.get(f"{router_url}/workers", timeout=remaining())
        response.raise_for_status()
        rows = response.json()["workers"]
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("invalid Router worker list")
        return rows

    def owns_worker(row: dict) -> bool:
        if row.get("url") != worker_url or not row.get("id"):
            return False
        if cleanup.pd_worker_type is not None:
            # The manager retained this exact static registration before the
            # actor died. Router health may lag behind confirmed actor death.
            if row.get("worker_type") != cleanup.pd_worker_type or (
                cleanup.pd_worker_type == "prefill" and row.get("bootstrap_port") != cleanup.bootstrap_port
            ):
                return False
            if cleanup.worker_id is not None:
                return str(row["id"]) == cleanup.worker_id
            return row.get("metadata", {}).get("relax_actor_id") == cleanup.actor_id
        return (cleanup.actor_confirmed_dead or row.get("is_healthy") is False) and row.get("metadata", {}).get(
            "relax_actor_id"
        ) == cleanup.actor_id

    try:
        rows = workers()
        matches = [row for row in rows if router_worker_base_url(row.get("url", "")) == worker_url]
        if cleanup.worker_id is None:
            if not matches:
                return True
            if len(matches) != 1 or matches[0].get("url") != worker_url:
                return False  # DP rank URLs or ambiguous ownership.
            candidate = matches[0]
            if not owns_worker(candidate):
                return False
            cleanup.worker_id = str(candidate["id"])
        # Never target another generation even if it now occupies the same URL.
        owned = [row for row in rows if str(row.get("id", "")) == cleanup.worker_id]
        if owned:
            if (cleanup.pd_worker_type is not None or cleanup.actor_confirmed_dead) and (
                len(matches) != 1
                or matches[0].get("url") != worker_url
                or str(matches[0].get("id", "")) != cleanup.worker_id
            ):
                return False  # Router removal is URL-based even at its ID endpoint.
            if len(owned) != 1 or not owns_worker(owned[0]):
                return False
            if not cleanup.delete_requested:
                detail = requests.get(f"{router_url}/workers/{quote(cleanup.worker_id, safe='')}", timeout=remaining())
                detail.raise_for_status()
                job_status = detail.json().get("job_status") or {}
                # A soft-failed actor may already have submitted its shutdown
                # deletion. A failed workflow waiter need not cancel that job.
                cleanup.delete_requested = job_status.get("job_type") == "RemoveWorker"
            if not cleanup.delete_requested:
                request_timeout = remaining()
                cleanup.delete_requested = True
                try:
                    response = requests.delete(
                        f"{router_url}/workers/{quote(cleanup.worker_id, safe='')}", timeout=request_timeout
                    )
                except ConnectTimeout:
                    cleanup.delete_requested = False  # Connection was never established.
                    raise
                if response.status_code not in (202, 404):
                    # Only a structured Router rejection proves no removal was
                    # queued. A proxy error or lost response remains uncertain.
                    body = response.json()
                    if (response.status_code, body.get("code")) in (
                        (400, "BAD_REQUEST"),
                        (500, "INTERNAL_SERVER_ERROR"),
                    ) and isinstance(body.get("error"), str):
                        cleanup.delete_requested = False
                    response.raise_for_status()
        while True:
            rows = workers()
            if not any(str(row.get("id", "")) == cleanup.worker_id for row in rows):
                # A different owner of the URL also prevents recreating here.
                removed = not any(router_worker_base_url(row.get("url", "")) == worker_url for row in rows)
                return removed
            time.sleep(min(0.2, remaining()))
    except Exception as error:
        logger.warning(
            "Dead Router worker cleanup deferred: url=%s actor=%s worker_id=%s delete_requested=%s error=%s",
            worker_url,
            cleanup.actor_id,
            cleanup.worker_id,
            cleanup.delete_requested,
            type(error).__name__,
        )
        return False


# GenRM colocate offload drain: bound every HTTP round-trip and the whole drain
# by a wall-clock deadline so a wedged SGLang scheduler surfaces as a
# TimeoutError instead of blocking rank-0 in ray.get() (and every other rank at
# the downstream offload barrier) indefinitely.
_GENRM_OFFLOAD_DRAIN_TIMEOUT_S = 120.0
_SGLANG_HTTP_ATTEMPT_TIMEOUT_S = 30.0
_MIN_HTTP_TIMEOUT_S = 1.0


def _preferred_s3_stream_load_format() -> str:
    if _SGLANG_LOAD_FORMAT_CHOICES is None:
        raise RuntimeError("The installed SGLang cannot report whether runai_streamer is supported")
    if "runai_streamer" in _SGLANG_LOAD_FORMAT_CHOICES:
        return "runai_streamer"
    raise RuntimeError("The installed SGLang does not support runai_streamer")


def _configure_runai_streamer_env(args) -> None:
    model_source = args.model_source
    if "RUNAI_STREAMER_S3_ENDPOINT" not in os.environ:
        endpoint = model_source.endpoint or os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")
        if endpoint:
            os.environ["RUNAI_STREAMER_S3_ENDPOINT"] = endpoint
    if "RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING" not in os.environ and model_source.addressing_style == "path":
        os.environ["RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING"] = "0"
    if model_source.credential_mode == "placeholder":
        os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
        os.environ["AWS_ACCESS_KEY_ID"] = "mock"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "mock"
        os.environ.pop("AWS_SESSION_TOKEN", None)


def build_sglang_load_plan(server_args: dict, args) -> SGLangLoadPlan:
    """Build one policy loading decision for an SGLang engine group."""
    model_source = getattr(args, "model_source", None)
    model_path = server_args["model_path"]
    load_format = server_args.get("load_format", "auto")
    if model_source is None:
        return SGLangLoadPlan(
            model_path=model_path,
            load_format=load_format,
            source=ModelSource(uri=model_path),
        )
    if model_path != model_source.uri or not is_s3_uri(model_source.uri):
        return SGLangLoadPlan(model_path=model_path, load_format=load_format, source=model_source)

    if load_format == "runai_streamer":
        _configure_runai_streamer_env(args)
        return SGLangLoadPlan(model_path=model_path, load_format=load_format, source=model_source)
    if load_format == "remote":
        raise ValueError("SGLang load_format='remote' is not an S3 model loader; use 'runai_streamer' instead")

    cached_path = get_s3_model_cached_path(model_source.uri, args)
    if load_format == "dummy":
        model_path = cached_path or resolve_s3_model_metadata_to_shm(model_source.uri, args)
        return SGLangLoadPlan(model_path=model_path, load_format=load_format, source=model_source)

    if load_format == "auto":
        # A multi-node engine group must not make node-local cache decisions
        # independently. Until group-wide readiness coordination is available,
        # all ranks use streaming. Single-node groups may reuse ready SHM.
        if server_args.get("nnodes", 1) == 1 and cached_path is not None:
            return SGLangLoadPlan(model_path=cached_path, load_format=load_format, source=model_source)
        load_format = _preferred_s3_stream_load_format()
        _configure_runai_streamer_env(args)
        return SGLangLoadPlan(model_path=model_path, load_format=load_format, source=model_source)

    model_path = maybe_resolve_s3_model_to_shm(model_source.uri, args)
    return SGLangLoadPlan(model_path=model_path, load_format=load_format, source=model_source)


def _validate_frozen_ple_load(server_args: dict, hf_checkpoint: str) -> None:
    option = "--rollout-load-frozen-ple-from-hf"
    if server_args["load_format"] != "auto" or not server_args.get("enable_weights_cpu_backup"):
        raise ValueError(f"{option} requires auto loading and SGLang weights CPU backup")
    if os.path.realpath(server_args["model_path"]) != os.path.realpath(hf_checkpoint):
        raise ValueError(f"{option} requires the policy engine to load --hf-checkpoint")


def _apply_sglang_policy_load_plan(server_args: dict, args) -> dict:
    """Apply the policy model load plan to a copied ServerArgs dictionary."""
    plan = build_sglang_load_plan(server_args, args)
    resolved = dict(server_args)
    resolved["model_path"] = plan.model_path
    resolved["load_format"] = plan.load_format
    if (
        getattr(args, "model_source", None) is not None
        and plan.model_path == plan.source.uri
        and is_s3_uri(plan.source.uri)
        and plan.load_format == "runai_streamer"
        and not resolved.get("tokenizer_path")
    ):
        resolved["tokenizer_path"] = resolve_s3_model_metadata_to_shm(plan.source.uri, args)
    return resolved


def _materialize_scaled_out_s3_model(server_args: dict, args) -> dict:
    """Materialize a policy model on a newly provisioned elastic node.

    The baseline worker may rewrite ``args.hf_checkpoint`` to its node-local
    SHM cache before a dynamic engine is created.  Scale-out preserves the
    canonical model-path override, but a fresh elastic node has no full cache
    yet.  Streaming is not sufficient for every model implementation (for
    example, Qwen3.5 still performs HuggingFace path validation), so dynamic
    engines materialize the canonical S3 source before SGLang starts.
    """
    model_source = getattr(args, "model_source", None)
    model_path = server_args.get("model_path")
    if model_source is None or model_path != model_source.uri or not is_s3_uri(model_path):
        return server_args

    resolved_path = maybe_resolve_s3_model_to_shm(model_source.uri, args)
    resolved = dict(server_args)
    resolved["model_path"] = resolved_path
    logger.info(f"scaled-out S3 model materialized: {model_source.uri} -> {resolved_path}")
    return resolved


# Consecutive connection failures that mean "the server process is gone" rather
# than "the server is briefly busy". Bail out instead of retrying until the
# drain deadline: a dead engine will never answer.
_MAX_CONSECUTIVE_CONNECT_ERRORS = 3


def get_base_gpu_id(args, rank):
    num_gpus = min(args.num_gpus_per_node, args.rollout_num_gpus_per_engine)
    start_index = rank * num_gpus
    if not args.colocate and not args.debug_rollout_only:
        start_index += args.actor_num_gpus_per_node * args.actor_num_nodes
    return start_index % args.num_gpus_per_node


def _to_local_gpu_id(physical_gpu_id: int) -> int:
    visible_env = device_utils.get_visible_devices_env_var()
    cvd = os.environ.get(visible_env)
    if not cvd:
        return physical_gpu_id  # no remapping
    # Visible devices can be like "4,5,6,7"
    visible = [int(x) for x in cvd.split(",") if x.strip() != ""]
    # In a remapped process, valid torch device indices are 0..len(visible)-1
    if physical_gpu_id in visible:
        return visible.index(physical_gpu_id)
    # If we're already getting local IDs, allow them
    if 0 <= physical_gpu_id < len(visible):
        return physical_gpu_id
    raise RuntimeError(
        f"Device id {physical_gpu_id} is not valid under {visible_env}={cvd}. "
        f"Expected one of {visible} (physical) or 0..{len(visible) - 1} (local)."
    )


def _scale_gpu_mapping(base_gpu_id: int, count: int, *, colocate: bool) -> tuple[list[int], list[str]]:
    """Return parent-local GPU indices and child visibility tokens in TP rank order."""
    devices = list(range(base_gpu_id, base_gpu_id + count))
    tokens = [str(i) for i in devices]
    visible_env = device_utils.get_visible_devices_env_var()
    visible = [item.strip() for item in os.environ.get(visible_env, "").split(",") if item.strip()]
    if not visible:
        return devices, tokens
    if all(token in visible for token in tokens):
        local_ids = [visible.index(token) for token in tokens]
        if colocate:
            # SGLang schedules TP ranks with base_gpu_id + rank in the actor's visible list.
            local_ids.sort()
            if local_ids[-1] - local_ids[0] + 1 != count:
                raise ValueError(f"PG GPUs {devices} must be contiguous under {visible_env}={visible}")
        return local_ids, [visible[i] for i in local_ids]
    if not colocate and all(0 <= i < len(visible) for i in devices):
        # The seed-based path also accepts already-local device indices.
        return devices, [visible[i] for i in devices]
    raise ValueError(f"Cannot map PG GPUs {devices} under {visible_env}={visible}")


def _local_gpu_id_to_physical_card(gpu_id: int) -> int:
    """Map ``run_scheduler_process``'s ``gpu_id`` back to the host card number.

    ``gpu_id`` indexes the scheduler's *visible* device list, not the host
    cards: with ``CUDA_VISIBLE_DEVICES=4,5`` (or the Ascend equivalent) sglang
    hands the schedulers 0/1, and with ``SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1``
    every scheduler subprocess sees a single card and receives ``gpu_id=0``.
    ``RELAX_PROFILE_RANKS`` selects host card numbers, so translate through
    the visible list when it holds plain indices; GPU-UUID lists and unset
    vars keep the id as-is (UUIDs are the only handle there and the filter
    degrades to the local index).
    """
    try:
        visible_env = device_utils.get_visible_devices_env_var()
    except Exception:
        return gpu_id
    raw = os.environ.get(visible_env, "")
    if not raw:
        return gpu_id
    try:
        visible = [int(part) for part in raw.split(",") if part.strip()]
    except ValueError:
        return gpu_id  # GPU-UUID entries: the local index is the only handle
    if 0 <= gpu_id < len(visible):
        return visible[gpu_id]
    return gpu_id


def _extract_scheduler_gpu_id(run_scheduler_process, args, kwargs) -> int | None:
    """Extract the scheduler's physical card id from the wrapped call.

    Binds the call to ``run_scheduler_process``'s own signature instead of
    guessing positional layouts: every sglang release Relax pins (v0.5.15,
    v0.5.21, v1.0.0) passes ``gpu_id`` — ``base_gpu_id + pp/tp offsets`` per
    scheduler, as an index into the process's visible device list — as a
    (positional) parameter; ``_local_gpu_id_to_physical_card`` translates it
    back to the host card ``RELAX_PROFILE_RANKS`` selects by. Older layouts
    without it fall back to ``RELAX_SGLANG_BASE_GPU_ID + tp_rank``, exact for
    single-node TP. None means unknown and the card filter fails open (records
    everything).
    """
    try:
        bound = inspect.signature(run_scheduler_process).bind(*args, **kwargs)
        gpu_id = bound.arguments.get("gpu_id")
        if isinstance(gpu_id, int):
            return _local_gpu_id_to_physical_card(gpu_id)
        tp_rank = bound.arguments.get("tp_rank")
    except (TypeError, ValueError):
        tp_rank = kwargs.get("tp_rank")
    if not isinstance(tp_rank, int):
        return None
    base = Envs.RELAX_SGLANG_BASE_GPU_ID
    return (base if base is not None else 0) + tp_rank


def _patched_run_scheduler_process(*args, **kwargs):
    """Scheduler-subprocess entry installing the routing-replay patch.

    Installed whenever ``RELAX_OPTIMIZE_ROUTING_REPLAY=1`` (see
    ``_launch_server_with_patches``). Memory-history recording is a separate
    layer (``_run_scheduler_with_memory_history``) so both hooks — and the
    reference-scheduler entry — compose freely.
    """
    if Envs.RELAX_OPTIMIZE_ROUTING_REPLAY:
        from relax.backends.sglang.routing_replay_patch import apply_patch

        apply_patch()

    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


def _run_scheduler_with_genrm_queue_time(
    *args: Any, scheduler_entrypoint: Callable | None = None, **kwargs: Any
) -> Any:
    """Preserve scheduler queue time on the out-of-band SGLang abort path."""
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    run = scheduler_entrypoint or run_scheduler_process
    send = getattr(Scheduler, "send_abort_output", None)
    if send is None:
        return run(*args, **kwargs)

    def send_with_time(scheduler: Any, abort_req: Any, req: Any) -> None:
        # SGLang sends AbortReq without the usual scheduler timing payload.
        # Its finish reason accepts integer fields and reaches the tokenizer intact.
        stats = getattr(req, "time_stats", None)
        entered = getattr(stats, "wait_queue_entry_time", 0)
        queued = getattr(stats, "queue_duration_s", None)
        last_forward = getattr(stats, "last_forward_entry_time", None)
        if entered and queued is not None and last_forward is not None and not abort_req.finished_reason:
            # Previous queue visits are already accumulated. Only an open
            # visit (including a retraction) still needs its elapsed time.
            if not last_forward:
                queued += time.perf_counter() - entered
            if 0 <= queued < 2**63 / 1_000_000:
                abort_req.finished_reason = {
                    "type": "abort",
                    "message": getattr(abort_req, "abort_message", None) or "Abort in waiting queue",
                    "relax_queue_us": round(queued * 1_000_000),
                }
        send(scheduler, abort_req, req)

    Scheduler.send_abort_output = send_with_time
    try:
        return run(*args, **kwargs)
    finally:
        Scheduler.send_abort_output = send


def _run_scheduler_with_memory_history(*args, scheduler_entrypoint=None, **kwargs):
    """Record allocator memory history around any scheduler entrypoint.

    A standalone layer (chained with ``functools.partial`` exactly like the
    model-loading-timeout and shard-p2p wrappers) so recording also wraps the
    reference-scheduler entry (``RELAX_REPLAY_REFERENCES``), which replaces
    ``run_scheduler_process_func`` outright and previously skipped recording
    silently. ``RELAX_PROFILE_RANKS`` limits recording to the schedulers on the
    listed physical cards, mirroring the training side's rank filter.
    """
    recorder = None
    if Envs.RELAX_SGLANG_RECORD_MEMORY_HISTORY:
        from sglang.srt.managers.scheduler import run_scheduler_process

        from relax.backends.sglang.memory_snapshot import (
            SGLangMemoryHistory,
            install_crash_dump_on_scheduler_class,
            scheduler_card_selected,
        )

        gpu_id = _extract_scheduler_gpu_id(run_scheduler_process, args, kwargs)
        if gpu_id is None or scheduler_card_selected(gpu_id):
            recorder = SGLangMemoryHistory.from_env()
            recorder.start()
            # sglang's run_scheduler_process swallows scheduler crashes
            # (except Exception -> SIGQUIT, no re-raise), so the outer handler
            # below would never fire on them; the class patch dumps while the
            # exception is still unwinding.
            install_crash_dump_on_scheduler_class(recorder)

    if scheduler_entrypoint is None:
        from sglang.srt.managers.scheduler import run_scheduler_process

        scheduler_entrypoint = run_scheduler_process
    try:
        return scheduler_entrypoint(*args, **kwargs)
    except BaseException:
        if recorder is not None:
            # NPU has no C-level OOM observer: land the dump while the
            # exception is still unwinding and the scheduler process is alive.
            recorder.dump_on_error()
        raise


def _run_scheduler_with_model_loading_timeout(
    *args: Any, scheduler_entrypoint: Callable[..., Any] | None = None, **kwargs: Any
) -> Any:
    """Apply the post-load barrier budget inside the scheduler subprocess."""
    from sglang.srt.model_executor import model_runner

    # SGLang 0.5.21 moved the barrier out of ModelRunner. Update the module
    # that consumes the constant, rather than creating an unused attribute.
    if hasattr(model_runner, "UNBALANCED_MODEL_LOADING_TIMEOUT_S"):
        loading_module = model_runner
    else:
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        loading_module = load_model_utils
    previous = loading_module.UNBALANCED_MODEL_LOADING_TIMEOUT_S
    loading_module.UNBALANCED_MODEL_LOADING_TIMEOUT_S = Envs.RELAX_MODEL_LOADING_TIMEOUT_S
    logger.info(
        "Model loading barrier timeout: %s -> %ss",
        previous,
        loading_module.UNBALANCED_MODEL_LOADING_TIMEOUT_S,
    )

    if scheduler_entrypoint is None:
        from sglang.srt.managers.scheduler import run_scheduler_process

        scheduler_entrypoint = run_scheduler_process
    return scheduler_entrypoint(*args, **kwargs)


def _delta_sync_requested(
    args: Any,
    is_policy_engine: bool,
    sglang_overrides: dict[str, Any] | None = None,
) -> bool:
    if not is_policy_engine:
        return False
    from relax.distributed.delta_weight_sync.config import delta_sync_static_eligible

    attn_dp = (sglang_overrides or {}).get("attn_dp_size", getattr(args, "sglang_attn_dp_size", 1))
    return delta_sync_static_eligible(args) and int(attn_dp or 1) == 1


def _run_scheduler_with_reply_forwarder(
    *args: Any,
    forwarder_module: str,
    scheduler_entrypoint: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Install a lightweight control-reply forwarder inside the scheduler
    subprocess."""
    import importlib

    importlib.import_module(forwarder_module).install_reply_forwarder()
    if scheduler_entrypoint is None:
        from sglang.srt.managers.scheduler import run_scheduler_process

        scheduler_entrypoint = run_scheduler_process
    return scheduler_entrypoint(*args, **kwargs)


def _launch_server_with_patches(
    server_args: ServerArgs,
    parent_pid: int | None,
    reference_publication: bool = False,
    launch_gate: Semaphore | None = None,
    genrm_queue_metrics: bool = False,
    scheduler_entrypoint: Callable | None = None,
    running_limit: int | None = None,
    hot_tune: HotTuneConfig | None = None,
):
    """Launch the server with the capture hooks configured by its engine.

    Each hook is gated by its own env flag so any combination is valid:

    - scheduler subprocess: routing-replay (``RELAX_OPTIMIZE_ROUTING_REPLAY=1``)
      hooks ``run_scheduler_process`` via ``_patched_run_scheduler_process``,
      and memory history (``RELAX_SGLANG_RECORD_MEMORY_HISTORY=1``) wraps
      whatever scheduler entry is active — the plain one, the routing-replay
      one, or the reference-scheduler one — via
      ``_run_scheduler_with_memory_history``;
    - this HTTP server process: memory history exposes a dump route
      (``POST /relax_dump_memory_snapshot``).
    """
    # Some NPU stacks set a forkserver context while importing torch_npu.
    # SGLang's scheduler children rely on spawn semantics; pin the method in
    # this launcher process before SGLang starts them.
    multiprocessing.set_start_method("spawn", force=True)
    from sglang.srt.utils import kill_itself_when_parent_died

    # A wedged actor cannot run shutdown(). Keep its server tied to its lifetime,
    # including when the actor exits before the child installs this guard.
    # Isolated sessions use their own watcher to terminate the whole group.
    if parent_pid is not None:
        kill_itself_when_parent_died()
        if os.getppid() != parent_pid:
            return
        if launch_gate is not None:
            os.setsid()
    if launch_gate is not None:
        launch_gate.acquire()

    # SGLang uses this address for its inter-node message queues. In containers,
    # HOST_IP can refer to an interface in the host network namespace.
    if server_args.nnodes > 1 and os.environ.get("HOST_IP") and not os.environ.get("SGLANG_HOST_IP"):
        os.environ["SGLANG_HOST_IP"] = get_host_info()[1]

    from sglang.srt.entrypoints.http_server import launch_server

    if launch_gate is not None and getattr(server_args, "tokenizer_worker_num", 1) == 1:
        from relax.backends.sglang.genrm_fence import install_genrm_fence

        install_genrm_fence()

    if Envs.RELAX_SGLANG_RECORD_MEMORY_HISTORY:
        from relax.backends.sglang.memory_snapshot import install_dump_memory_snapshot_route

        install_dump_memory_snapshot_route()

    launch_kwargs = {}
    if scheduler_entrypoint is not None and (reference_publication or Envs.RELAX_OPTIMIZE_ROUTING_REPLAY):
        raise ValueError("custom scheduler conflicts with reference publication or routing replay")
    if reference_publication:
        from relax.distributed.replay_manager.backend.sglang import run_reference_detokenizer, run_reference_scheduler

        launch_kwargs = {
            "run_scheduler_process_func": run_reference_scheduler,
            "run_detokenizer_process_func": run_reference_detokenizer,
        }
    elif scheduler_entrypoint is not None:
        launch_kwargs["run_scheduler_process_func"] = scheduler_entrypoint
    elif Envs.RELAX_OPTIMIZE_ROUTING_REPLAY:
        launch_kwargs["run_scheduler_process_func"] = _patched_run_scheduler_process
    if hot_tune is not None:
        from relax.hot_tune.rollout import tuning_scheduler

        launch_kwargs["run_scheduler_process_func"] = tuning_scheduler(
            hot_tune, running_limit, launch_kwargs.get("run_scheduler_process_func")
        )
    if genrm_queue_metrics:
        launch_kwargs["run_scheduler_process_func"] = functools.partial(
            _run_scheduler_with_genrm_queue_time,
            scheduler_entrypoint=launch_kwargs.get("run_scheduler_process_func"),
        )
    # Memory history is its own layer so it also wraps the reference-scheduler
    # entry above — which replaces run_scheduler_process_func outright and
    # previously skipped recording silently — as well as the plain entry.
    if Envs.RELAX_SGLANG_RECORD_MEMORY_HISTORY:
        launch_kwargs["run_scheduler_process_func"] = functools.partial(
            _run_scheduler_with_memory_history,
            scheduler_entrypoint=launch_kwargs.get("run_scheduler_process_func"),
        )
    if Envs.RELAX_MODEL_LOADING_TIMEOUT_S > 0:
        launch_kwargs["run_scheduler_process_func"] = functools.partial(
            _run_scheduler_with_model_loading_timeout,
            scheduler_entrypoint=launch_kwargs.get("run_scheduler_process_func"),
        )
    custom_loaders = getattr(server_args, "custom_weight_loader", None) or ()
    for suffix, mod_name, loader_attr in (
        ("shard_p2p_loader.control", "relax.backends.sglang.shard_p2p_loader", "SHARD_P2P_LOADER"),
        ("delta_loader.control", "relax.backends.sglang.delta_weight_sync.delta_loader", "DELTA_LOADER"),
    ):
        if any(isinstance(loader, str) and loader.endswith(suffix) for loader in custom_loaders):
            import importlib

            if getattr(importlib.import_module(mod_name), loader_attr) in custom_loaders:
                launch_kwargs["run_scheduler_process_func"] = functools.partial(
                    _run_scheduler_with_reply_forwarder,
                    forwarder_module=mod_name,
                    scheduler_entrypoint=launch_kwargs.get("run_scheduler_process_func"),
                )
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if endpoint and getattr(server_args, "enable_trace", False):
        server_args.otlp_traces_endpoint = endpoint
        if protocol := os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL"):
            os.environ.setdefault("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", protocol)
    launch_server(server_args, **launch_kwargs)


def _resolve_external_model_arch(package_name):
    """Scan an external model package for EntryClass and return architecture
    name.

    Mirrors SGLang's own import_model_classes() discovery logic: iterates over
    all non-package modules in the given package and looks for an
    ``EntryClass`` attribute.  Returns the ``__name__`` of the first discovered
    class, or ``None`` if nothing is found.
    """
    import importlib
    import pkgutil

    package = importlib.import_module(package_name)
    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            try:
                module = importlib.import_module(name)
            except Exception:
                continue
            if hasattr(module, "EntryClass"):
                entry = module.EntryClass
                if isinstance(entry, list):
                    if entry:
                        return entry[0].__name__
                    continue
                return entry.__name__
    return None


def launch_server_process(
    server_args: ServerArgs,
    *,
    reference_publication: bool = False,
    startup_timeout: float | None = None,
    shutdown_timeout: float = 30.0,
    cancel_event: threading.Event | None = None,
    on_started: Callable[[multiprocessing.Process], None] | None = None,
    isolate_process_group: bool = False,
    scheduler_entrypoint: Callable | None = None,
    launch_gate: Semaphore | None = None,
    genrm_queue_metrics: bool = False,
    running_limit: int | None = None,
    hot_tune: HotTuneConfig | None = None,
    process_lock: AbstractContextManager | None = None,
) -> multiprocessing.Process:
    multiprocessing.set_start_method("spawn", force=True)

    # Each SGLang patch is controlled by its own env flag and applied
    # independently (see ``_launch_server_with_patches`` and
    # ``_patched_run_scheduler_process``); any combination is valid:
    #   - RELAX_OPTIMIZE_ROUTING_REPLAY        : async D→H routing-replay patch (runtime)
    #   - RELAX_OPD_PER_POS_TOKEN_IDS          : OPD per-position token_ids logprob;
    #   - RELAX_SGLANG_RECORD_MEMORY_HISTORY   : inference-side allocator history recording;
    optimize = Envs.RELAX_OPTIMIZE_ROUTING_REPLAY
    per_pos = Envs.RELAX_OPD_PER_POS_TOKEN_IDS
    memory_history = Envs.RELAX_SGLANG_RECORD_MEMORY_HISTORY
    logger.info(
        "Launching SGLang server with independently-gated patches: "
        f"routing_replay={optimize}, per_pos_token_ids={per_pos}, memory_history={memory_history}"
    )

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("SGLang startup cancelled")
    # A killed child can leave multiprocessing.Event's Condition locked. This
    # single-writer flag has no lock for shutdown to acquire after SIGKILL.
    session_ready = multiprocessing.RawValue("b", False) if isolate_process_group else None
    target = _launch_server_with_patches
    if hot_tune is not None:
        target = functools.partial(target, running_limit=running_limit, hot_tune=hot_tune)
    target_args = (
        server_args,
        None if isolate_process_group else os.getpid(),
        reference_publication,
        launch_gate,
        genrm_queue_metrics,
        scheduler_entrypoint,
    )
    if isolate_process_group:
        target_args = (session_ready, os.getpid(), target, *target_args)
        target = run_in_session
    p = multiprocessing.Process(target=target, args=target_args)
    p._relax_session_ready = session_ready
    try:
        # Shutdown must see the child as soon as it starts, before the health wait.
        with process_lock or nullcontext():
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("SGLang startup cancelled")
            p.start()
            if on_started is not None:
                on_started(p)
        if launch_gate is None:
            _wait_local_server_healthy(server_args, p, timeout=startup_timeout, cancel_event=cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("SGLang startup cancelled")
        return p
    except BaseException:
        try:
            stop_server_process(p, timeout=shutdown_timeout)
        except Exception:
            logger.exception("Failed to clean up SGLang after startup failure")
        raise


def _wait_local_server_healthy(
    server_args: ServerArgs,
    process: multiprocessing.Process,
    *,
    timeout: float | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    if server_args.node_rank == 0:
        _wait_server_healthy(
            base_url=server_args.url(),
            api_key=server_args.api_key,
            admin_api_key=getattr(server_args, "admin_api_key", None) or os.getenv("SGLANG_ADMIN_API_KEY"),
            is_process_alive=process.is_alive,
            timeout=timeout,
            cancel_event=cancel_event,
        )


def _wait_server_healthy(
    base_url, api_key, is_process_alive, timeout=None, cancel_event=None, *, admin_api_key=None, external=False
):
    """Wait until the server at *base_url* is healthy.

    Args:
        base_url: Base URL of the engine (e.g. ``http://host:port``).
        api_key: Bearer token for the engine API (may be ``None``).
        admin_api_key: Optional token for the administrative flush request.
        cancel_event: Stop waiting when the owner cancels startup.
        external: Allow gateway routing and skip local authentication probes.
        is_process_alive: Callable returning ``False`` when the server
            process has exited.
        timeout: Maximum wall-clock seconds to wait.  ``None`` means no
            limit (backward-compatible default).  A ``TimeoutError`` is
            raised when the deadline is exceeded.
    """
    # Per-request timeout for individual HTTP calls so that a single
    # ``requests.get`` does not block indefinitely on a black-holed host.
    _REQUEST_TIMEOUT = 10  # seconds (connect + read)

    deadline = (time.monotonic() + timeout) if timeout is not None else None

    def _check_deadline(phase: str):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("SGLang startup cancelled")
        if not is_process_alive():
            raise RuntimeError("Server process terminated unexpectedly.")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for server to become healthy at {base_url} (phase={phase}, timeout={timeout}s)"
            )

    def request_timeout() -> float:
        if deadline is None:
            return _REQUEST_TIMEOUT
        return max(0.001, min(_REQUEST_TIMEOUT, deadline - time.monotonic()))

    with requests.Session() as session:
        # Only owned listeners have a local authentication contract. External
        # gateways may use a proxy or deny anonymous requests differently.
        if not external:
            session.trust_env = False
        phases = ["health_generate", "flush_cache"]
        if api_key and not external:
            phases.insert(0, "get_model_info")
        for phase in phases:
            token = (admin_api_key or api_key) if phase == "flush_cache" else api_key
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            while True:
                _check_deadline(phase)
                try:
                    url = f"{base_url}/{phase}"
                    response = session.get(url, headers=headers, timeout=request_timeout())
                    _check_deadline(phase)
                    if phase == "get_model_info" and response.status_code in (401, 403):
                        raise RuntimeError(f"Server at {base_url} rejected the configured API key")
                    if response.status_code == 200:
                        if phase == "get_model_info":
                            anonymous = session.get(url, timeout=request_timeout())
                            _check_deadline(phase)
                            if anonymous.status_code != 401:
                                raise RuntimeError(f"Server at {base_url} does not enforce the configured API key")
                        break
                except requests.RequestException:
                    pass
                _check_deadline(phase)
                interval = min(2, max(0, deadline - time.monotonic())) if deadline is not None else 2
                if cancel_event is None:
                    time.sleep(interval)
                else:
                    cancel_event.wait(interval)


class SGLangEngine(RayActor):
    def __init__(
        self,
        args,
        rank: int,
        worker_type: str = "regular",
        base_gpu_id: int | None = None,
        sglang_overrides: dict | None = None,
        num_gpus_per_engine: int | None = None,
        register_sigterm_handler: bool = False,
        startup_timeout: float | None = None,
        shutdown_timeout: float = 30.0,
        isolate_process_group: bool = False,
        scheduler_entrypoint: Callable | None = None,
    ):
        self.args = args
        self.is_policy_engine = getattr(args, "_fsdp_turbo_policy_engine", True)
        self.rank = rank
        self.worker_type = worker_type
        self.base_gpu_id = base_gpu_id
        self.sglang_overrides = sglang_overrides or {}
        self.num_gpus_per_engine = num_gpus_per_engine
        self.startup_timeout = startup_timeout
        self.shutdown_timeout = shutdown_timeout
        self.isolate_process_group = isolate_process_group
        self.scheduler_entrypoint = scheduler_entrypoint
        self._startup_cancel = threading.Event()
        self._process_lock = threading.Lock()
        self.process = None
        self._is_scaled_out = register_sigterm_handler
        self._evicted = threading.Event()
        self._router_worker_id: str | None = None
        self._router_unregister_submitted = False
        self._sync_nextn_draft = False
        if register_sigterm_handler:
            self._register_sigterm_handler()

    def _register_sigterm_handler(self):
        """Register SIGTERM handler for platform-initiated pod eviction.

        The signal handler only publishes an intent. RolloutManager owns the
        weight-update fence and the live-actor removal sequence; doing I/O or
        waiting here could block the actor RPC that releases an active update.
        """
        self._original_sigterm_handler = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(_signum, _frame):
            if not self._evicted.is_set():
                self._evicted_at = time.monotonic()
            self._evicted.set()

        signal.signal(signal.SIGTERM, _handle_sigterm)

    def is_evicted(self) -> bool:
        """Check whether this engine has received a SIGTERM eviction signal."""
        return self._evicted.is_set()

    def eviction_age(self) -> float | None:
        """Report elapsed time without comparing clocks across Ray nodes."""
        return time.monotonic() - self._evicted_at if self.is_evicted() else None

    def _configure_admin_auth(self, server_args: dict[str, Any], *, external: bool) -> None:
        """Keep management credentials separate from ordinary metadata
        requests."""
        from relax.backends.sglang.admin_auth import (
            admin_request_headers,
            get_engine_admin_key,
            prepare_rollout_admin_key,
        )

        api_key = server_args.get("api_key")
        self._api_request_kwargs = {"headers": {"Authorization": f"Bearer {api_key}"}} if api_key else {}
        admin_key = server_args.get("admin_api_key")
        if getattr(self, "_weight_versioned_hicache", False):
            from relax.backends.sglang.hicache_weight_namespace import load_hicache_admin_key

            hicache_key = load_hicache_admin_key()
            if admin_key not in (None, hicache_key):
                raise ValueError("Versioned HiCache requires a shared admin API key")
            admin_key = hicache_key
        elif external and getattr(self.args, "_sglang_admin_key_generated", False):
            raise ValueError("External engines require a shared SGLang admin key configured before training")
        elif not admin_key:
            if not external:
                prepare_rollout_admin_key(self.args)
            admin_key = get_engine_admin_key(self.args)
        if admin_key:
            server_args["admin_api_key"] = admin_key
            self._admin_request_kwargs = {"headers": admin_request_headers(admin_key)}
        else:
            self._admin_request_kwargs = {}

    def init(
        self,
        dist_init_addr,
        port,
        nccl_port,
        host=None,
        disaggregation_bootstrap_port=None,
        router_ip=None,
        router_port=None,
        init_external_kwargs: dict | None = None,
        skip_dcs_registration: bool = False,
        skip_router_registration: bool = False,
        require_router_registration: bool = False,
    ) -> dict[str, str | int | None]:
        """Initialize the SGLang engine.

        Args:
            dist_init_addr: Host and port used for distributed rendezvous across engine nodes.
            port: HTTP port for the engine server.
            nccl_port: Port for initializing the engine's NCCL process group.
            host: Server bind address. Defaults to the local host IP.
            disaggregation_bootstrap_port: Bootstrap port required by prefill workers for KV cache transfer.
            router_ip: Override for the configured SGLang router address.
            router_port: Override for the configured SGLang router port.
            init_external_kwargs: A nonempty mapping selects an external engine and supplies
                keyword arguments to ``_init_external``.
            skip_dcs_registration: Skip registration with the distributed checkpoint coordinator
                when the engine receives weights directly from a seed engine.
            skip_router_registration: If True, do not register to router during init.
                This is used during scale-out to ensure the engine receives weights
                before accepting requests. The caller must call register_to_router()
                after weight sync completes.
            require_router_registration: Require the router to confirm worker readiness
                when node rank zero registers the engine.
        """
        self.router_ip = router_ip if router_ip is not None else self.args.sglang_router_ip
        self.router_port = router_port if router_port is not None else self.args.sglang_router_port
        self._skip_router_registration = skip_router_registration
        self._require_router_registration = require_router_registration

        host = host or get_host_info()[1]

        def _format_v6_uri(addr):
            if not addr or addr.startswith("["):
                return addr
            try:
                if ipaddress.ip_address(addr).version == 6:
                    return f"[{addr}]"
            except ValueError:
                pass
            return addr

        host = _format_v6_uri(host)
        ip_part, port_part = dist_init_addr.rsplit(":", 1)
        dist_init_addr = f"{_format_v6_uri(ip_part)}:{port_part}"

        if not self.is_policy_engine:
            # Extra models in --sglang-config have their own checkpoint and never receive policy weights.
            model_path = self.sglang_overrides.get("model_path", self.args.hf_checkpoint)
            engine_adapters = model_launch_adapters(model_path)
            self.args = copy.copy(self.args)
            for adapter in model_launch_adapters(self.args.hf_checkpoint, hook="clear_policy_settings"):
                adapter.clear_policy_settings(self.args, os.environ, keep_model_package=adapter in engine_adapters)
        overrides = self.sglang_overrides
        if is_sync_colocate(self.args) and self._is_scaled_out:
            count = min(self.num_gpus_per_engine, self.args.num_gpus_per_node)
            local_ids, _ = _scale_gpu_mapping(self.base_gpu_id, count, colocate=True)
            overrides = overrides | {"base_gpu_id": local_ids[0]}
        server_args_dict, external_engine_need_check_fields = _compute_server_args(
            self.args,
            self.rank,
            dist_init_addr,
            nccl_port,
            host,
            port,
            self.worker_type,
            disaggregation_bootstrap_port,
            base_gpu_id=self.base_gpu_id,
            sglang_overrides=overrides,
            num_gpus_per_engine=self.num_gpus_per_engine,
            is_policy_engine=self.is_policy_engine,
        )
        external = bool(init_external_kwargs or self.args.rollout_external)
        # Streaming keeps the weight URI. Only adapter discovery needs a local config.
        config_path = resolve_s3_model_metadata_to_shm(server_args_dict.get("model_path"), self.args)
        for adapter in model_launch_adapters(config_path, hook="configure_weight_reload"):
            adapter.configure_weight_reload(
                self.args, server_args_dict, is_policy_engine=self.is_policy_engine, external=external
            )
        extra_cache_config = server_args_dict.get("hicache_storage_backend_extra_config")
        extra_cache_file = isinstance(extra_cache_config, str) and extra_cache_config.startswith("@")
        if isinstance(extra_cache_config, str):
            if extra_cache_config.startswith("@"):
                filename = extra_cache_config[1:]
                suffix = os.path.splitext(filename)[1].lower()
                with open(filename, "rb" if suffix == ".toml" else "r") as config_file:
                    if suffix == ".json":
                        extra_cache_config = json.load(config_file)
                    elif suffix in (".yaml", ".yml"):
                        import yaml

                        extra_cache_config = yaml.safe_load(config_file)
                    elif suffix == ".toml":
                        import tomllib

                        extra_cache_config = tomllib.load(config_file)
                    else:
                        raise ValueError(f"Unsupported HiCache config format: {suffix}")
                # Inspect the same file as native SGLang without narrowing its
                # YAML/TOML value types (for example, unquoted date tags).
            elif extra_cache_config.lstrip().startswith("{"):
                extra_cache_config = json.loads(extra_cache_config)
        self._weight_versioned_hicache = (
            isinstance(extra_cache_config, dict) and extra_cache_config.get("relax_weight_versioned_cache") is True
        )
        if self._weight_versioned_hicache and (
            server_args_dict.get("hicache_storage_backend") != "mooncake"
            or self.worker_type != "prefill"
            or not self.args.fully_async
        ):
            raise ValueError("Versioned Mooncake HiCache requires a fully-async prefill engine")
        if self._weight_versioned_hicache and extra_cache_file:
            normalized_cache_config = dict(extra_cache_config)
            if "extra_backend_tag" in normalized_cache_config:
                # Mooncake converts this field with str(), including YAML/TOML dates.
                normalized_cache_config["extra_backend_tag"] = str(normalized_cache_config["extra_backend_tag"])
            server_args_dict["hicache_storage_backend_extra_config"] = json.dumps(normalized_cache_config)
        self._configure_admin_auth(server_args_dict, external=external)
        reference_publication = False
        if Envs.RELAX_REPLAY_REFERENCES:
            from relax.distributed.replay_manager.backend.sglang import configure_engine_publication

            reference_publication = configure_engine_publication(
                self.args,
                server_args_dict,
                self.rank,
                external=external,
            )

        self.node_rank = server_args_dict["node_rank"]
        self.server_host = server_args_dict["host"]  # with [] if ipv6
        self.server_port = server_args_dict["port"]

        # Start the engine first so the server is healthy before we create the
        # DCS client.  Creating the client before the server is ready can cause
        # Actor's weight-update path to reach a DCS endpoint that does not yet
        # exist, especially for scaled-out engines whose init() runs concurrently
        # with the training loop.
        self.checkpoint_engine_client = None
        if external:
            if not init_external_kwargs:
                init_external_kwargs = {"external_engine_need_check_fields": external_engine_need_check_fields}
            self._init_external(server_args_dict, **init_external_kwargs)
        else:
            self._sync_nextn_draft = _should_sync_speculative_draft(getattr(self, "args", None), server_args_dict)
            self._init_normal(server_args_dict, reference_publication=reference_publication)

        # Register to DCS coordinator only if not skipped (e.g., for scaled-out engines)
        # Scaled-out engines use direct weight sync from seed engine instead of DCS.
        # Done after engine startup so the coordinator can immediately reach the server.
        if not skip_dcs_registration:
            self.register_dcs()
        return {"url": self.get_url(), **self.get_pid_and_node_id()}

    def register_dcs(self):
        if self.node_rank == 0 and self.args.fully_async:
            # Resolve effective num_gpus_per_engine for this engine
            effective_num_gpus = self.num_gpus_per_engine or self.args.rollout_num_gpus_per_engine
            self.checkpoint_engine_client = run(
                create_client(
                    args=self.args,
                    coordinator_url=self.args.coordinator_url,
                    role="rollout",
                    ip=self.server_host,
                    port=self.server_port,
                    rank=self.rank,
                    metadata={
                        "num_gpus_per_engine": effective_num_gpus,
                        "actor_id": ray.get_runtime_context().get_actor_id(),
                        "sync_nextn_draft": self._sync_nextn_draft,
                        "weight_versioned_hicache": getattr(self, "_weight_versioned_hicache", False),
                    },
                )
            )

    def _get_engine_info(self, endpoint: str, *, timeout: float = 10) -> dict[str, Any]:
        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/{endpoint}",
            timeout=timeout,
            **getattr(self, "_api_request_kwargs", {}),
        )
        response.raise_for_status()
        return response.json()

    def _init_external(self, expect_server_args, external_engine_need_check_fields, timeout: float = 300):
        logger.info(f"Use external SGLang engine (rank={self.rank})")

        def _sanity_check_server_args(actual_server_args, expect_server_args):
            for adapter in model_launch_adapters(hook="check_external_server_args"):
                adapter.check_external_server_args(expect_server_args, actual_server_args)
            for name in external_engine_need_check_fields:
                expect_value = expect_server_args.get(name)
                actual_value = actual_server_args.get(name)
                assert actual_value == expect_value, f"External SGLang engine argument differs: {name}"

        _wait_server_healthy(
            base_url=f"http://{self.server_host}:{self.server_port}",
            api_key=expect_server_args.get("api_key"),
            admin_api_key=expect_server_args.get("admin_api_key"),
            is_process_alive=lambda: True,
            timeout=timeout,
            external=True,
        )
        actual_server_args = self._get_engine_info("get_server_info")
        _sanity_check_server_args(actual_server_args, expect_server_args)
        # SGLang may report NEXTN as EAGLE after resolving the server args.
        self._sync_nextn_draft = _should_sync_speculative_draft(
            getattr(self, "args", None), expect_server_args, actual_server_args
        )

        if not self._skip_router_registration:
            self.register_to_router()

    def _set_memory_history_env(self):
        """Propagate ``--record-memory-history`` to the spawned SGLang
        subprocesses.

        Must be set before launch_server_process() spawns the child process
        (multiprocessing start_method='spawn'), because the child inherits the
        parent's os.environ at spawn time. The scheduler subprocesses — where
        the model and KV cache live — start the allocator history recording
        themselves (``_run_scheduler_with_memory_history``), and the tag scopes
        the dump-request trigger file so co-located teacher/GenRM engines never
        cross-trigger. Engines that never join the rollout router (GenRM,
        teachers) clear ``record_memory_history`` instead: no dump request can
        ever reach them, so they would only carry the recording overhead.
        """
        if not getattr(self.args, "record_memory_history", False):
            return
        # Imported lazily (and only when enabled): profile_utils pulls in
        # http_utils/torch, which the sglang_engine_module test fixture
        # replaces with lightweight fakes.
        from relax.utils.profile_utils import resolve_memory_snapshot_dir

        host = (self.server_host or "").strip("[]").replace(":", "-").replace(".", "-")
        # RELAX_PROFILE_RANKS filters by the scheduler's physical card id,
        # taken from run_scheduler_process's gpu_id parameter (base_gpu_id +
        # pp/tp offsets) on every pinned sglang release; the base kept here is
        # only the fallback for older layouts without a gpu_id parameter.
        base_gpu_id = self.base_gpu_id if self.base_gpu_id is not None else get_base_gpu_id(self.args, self.rank)
        os.environ["RELAX_SGLANG_RECORD_MEMORY_HISTORY"] = "1"
        os.environ["RELAX_SGLANG_MEMORY_SNAPSHOT_DIR"] = resolve_memory_snapshot_dir(self.args)
        os.environ["RELAX_SGLANG_MEMORY_SNAPSHOT_TAG"] = (
            f"{type(self).__name__}_engine{self.rank}_{host}_{self.server_port}"
        )
        os.environ["RELAX_SGLANG_BASE_GPU_ID"] = str(base_gpu_id)
        logger.info(
            "Enable SGLang memory history recording: dir=%s, tag=%s, base_gpu_id=%s",
            os.environ["RELAX_SGLANG_MEMORY_SNAPSHOT_DIR"],
            os.environ["RELAX_SGLANG_MEMORY_SNAPSHOT_TAG"],
            base_gpu_id,
        )

    def _init_normal(
        self,
        server_args_dict,
        *,
        apply_policy_load_plan: bool = True,
        reference_publication: bool = False,
        launch_gate: Semaphore | None = None,
    ) -> ServerArgs:
        if apply_policy_load_plan:
            if self._is_scaled_out:
                server_args_dict = _materialize_scaled_out_s3_model(server_args_dict, self.args)
            server_args_dict = _apply_sglang_policy_load_plan(server_args_dict, self.args)
            if self.is_policy_engine and getattr(self.args, "rollout_load_frozen_ple_from_hf", False):
                _validate_frozen_ple_load(server_args_dict, self.args.hf_checkpoint)
            # debug_rollout_only skips the turbo arg validation, so a Turbo
            # config is optional there: keep honoring the model override when
            # the rollout-only debug launch explicitly passes --turbo-config.
            if (
                self.args.train_backend == "fsdp_turbo"
                and (not self.args.debug_rollout_only or self.args.turbo_config)
                and self.is_policy_engine
            ):
                from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_sglang_model_override

                config_path = resolve_s3_model_metadata_to_shm(server_args_dict["model_path"], self.args)
                server_args_dict["json_model_override_args"] = get_turbo_sglang_model_override(
                    self.args.turbo_config,
                    config_path,
                    server_args_dict.get("json_model_override_args"),
                )

            if self.is_policy_engine and getattr(self.args, "disable_qwen_ple", False):
                config_path = resolve_s3_model_metadata_to_shm(server_args_dict["model_path"], self.args)
                config = PretrainedConfig.get_config_dict(config_path)[0]
                overrides = json.loads(server_args_dict.get("json_model_override_args") or "{}")
                # SGLang wraps flat qwen4_moe_text checkpoints before applying overrides.
                nested = "text_config" in config or config.get("model_type") == "qwen4_moe_text"
                text = overrides.setdefault("text_config", {}) if nested else overrides
                text.update(ple_layer_ids=[], number_of_conv_states=1)
                server_args_dict["json_model_override_args"] = json.dumps(overrides)
                server_args_dict["ple_offload_embedding"] = False
                if server_args_dict["load_format"] in ("auto", "safetensors"):
                    from relax.backends.sglang.qwen_ple_loader import QwenNoPLELoader

                    server_args_dict["load_format"] = QwenNoPLELoader

        logger.info(f"Launch HttpServerEngineAdapter at: {self.server_host}:{self.server_port}")
        if self.args.optimize_routing_replay:
            os.environ["RELAX_OPTIMIZE_ROUTING_REPLAY"] = "1"

        if apply_policy_load_plan and self.is_policy_engine and should_preload_qwen4_ple(self.args):
            if server_args_dict["load_format"] != "dummy":
                raise ValueError("Qwen4 PLE preloading requires dummy initialization on all policy engines")
            if os.path.normpath(server_args_dict["model_path"]) != os.path.normpath(self.args.hf_checkpoint):
                raise ValueError("Qwen4 PLE preloading requires policy model_path to match --hf-checkpoint")
            server_args_dict["qwen4_preload_ple"] = True
        else:
            server_args_dict.pop("qwen4_preload_ple", None)

        self._set_memory_history_env()

        if Envs.RELAX_OPD_PER_POS_TOKEN_IDS:
            os.environ["RELAX_FORCE_LOGPROBS_BASE64"] = "1"
            logger.info(
                "Set RELAX_FORCE_LOGPROBS_BASE64=1 (opd_log_prob_top_k=%s; query K is sent per request)",
                self.args.opd_log_prob_top_k,
            )

        # Set SGLang external model/processor package env vars so the spawned
        # SGLang subprocess discovers and registers custom model implementations.
        # Must be set before launch_server_process() spawns child process
        # (multiprocessing start_method='spawn'), because the child inherits
        # the parent's os.environ at spawn time.
        external_pkg = self.args.sglang_external_model_package
        if external_pkg:
            os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = external_pkg
            os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] = external_pkg
            arch = _resolve_external_model_arch(external_pkg)
            if arch:
                os.environ["SGLANG_EXTERNAL_MM_MODEL_ARCH"] = arch
            logger.info(f"Set SGLANG_EXTERNAL_MODEL_PACKAGE={external_pkg}, SGLANG_EXTERNAL_MM_MODEL_ARCH={arch}")

        # Warm the OS page cache for this engine's HF checkpoint before the SGLang
        # subprocess mmaps the safetensors. Applies uniformly to rollout / genrm /
        # teacher because they all take this path; the shared marker keyed by
        # abs_path collapses repeated calls on the same node to a single read.
        if self.args.warm_hf_checkpoint_page_cache:
            from relax.utils.hf_page_cache import warm_hf_checkpoint_page_cache

            warm_hf_checkpoint_page_cache(server_args_dict.get("model_path"))

        if _delta_sync_requested(
            self.args, getattr(self, "is_policy_engine", True), getattr(self, "sglang_overrides", None)
        ):
            # Align NCCL_CUMEM_ENABLE with Actor training workers before spawning SGLang.
            os.environ.setdefault(
                "NCCL_CUMEM_ENABLE",
                str(getattr(self.args, "train_env_vars", {}).get("NCCL_CUMEM_ENABLE", Envs.NCCL_CUMEM_ENABLE)),
            )

        server_args_dict = {**server_args_dict, "host": server_args_dict["host"].strip("[]")}
        from relax.hot_tune.rollout import scheduler_options

        options = scheduler_options(self.args, server_args_dict)
        server_args = ServerArgs(**server_args_dict)
        self._router_bootstrap_port = (
            server_args.disaggregation_bootstrap_port if self.worker_type == "prefill" else None
        )
        self._router_dp_size = server_args.dp_size
        colocate_replica = apply_policy_load_plan and self._is_scaled_out and is_sync_colocate(self.args)
        if colocate_replica:
            # SGLang sets this inside the server process. The colocate probe
            # runs from this wrapper and must use the same cuMem mode.
            cumem = os.getenv("NCCL_CUMEM_ENABLE")
            if server_args.enable_symm_mem:
                cumem = "1"
            elif cumem is None and server_args.nnodes > 1:
                from sglang.srt import utils

                if getattr(utils, "is_mnnvl_fabric_device", lambda: False)():
                    cumem = "1"
            self._colocate_probe_cumem = "0" if cumem is None else cumem
        launch_server_process(
            server_args,
            reference_publication=reference_publication,
            launch_gate=launch_gate,
            genrm_queue_metrics=(
                isinstance(self, GenRMEngine)
                and getattr(self.args, "sglang_enable_metrics", False)
                and genrm_elastic_enabled(self.args)
            ),
            startup_timeout=self.startup_timeout,
            shutdown_timeout=self.shutdown_timeout,
            cancel_event=self._startup_cancel,
            on_started=self._set_server_process,
            process_lock=self._process_lock,
            # A retry must find workers even after the original server process exited.
            isolate_process_group=self.isolate_process_group or colocate_replica,
            scheduler_entrypoint=self.scheduler_entrypoint,
            **options,
        )

        bootstrap_port = self._router_bootstrap_port
        # Only register to router if skip_router_registration=False
        if not self._skip_router_registration:
            registered = self.register_to_router(bootstrap_port=bootstrap_port)
            if getattr(self, "_require_router_registration", False) and self.node_rank == 0 and not registered:
                raise RuntimeError("Required PD router registration failed")
        return server_args

    def _make_request(self, endpoint: str, payload: dict | None = None, timeout: float | None = None):
        """Make a POST request to the specified endpoint with the given
        payload.

        Args:
            endpoint: The API endpoint to call
            payload: The JSON payload to send (default: empty dict)
            timeout: Optional per-request timeout in seconds. Defaults to None
                (no timeout) to preserve behaviour for existing callers; pass a
                bound on paths that must not hang (e.g. colocate offload).

        Returns:
            The JSON response from the server
        """
        if self.node_rank != 0:
            return
        url = f"http://{self.server_host}:{self.server_port}/{endpoint}"
        response = requests.post(
            url, json=payload or {}, timeout=timeout, **getattr(self, "_admin_request_kwargs", {})
        )
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            e.add_note(f"{response.text=}")
            raise
        return response.json()

    def health_generate(self, timeout: float = 5.0) -> bool:
        """Run /health_generate on the underlying SGLang HTTP server.

        Args:
            timeout: Timeout for the health request in seconds.

        Returns:
            True if the server responds with HTTP 200.

        Raises:
            requests.RequestException: If the request fails for any reason, including timeout.
        """
        if self.node_rank != 0:
            return True

        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/health_generate",
            timeout=timeout,
        )
        response.raise_for_status()
        return True

    def begin_weight_update(self):
        """Open the scheduler's tensor weight-update session."""
        if not _sglang_has_weight_update_session():
            return
        return self._make_request("begin_weight_update", {"selector": "all"}, timeout=120)

    def end_weight_update(self):
        """Finalize weights before resuming generation."""
        if not _sglang_has_weight_update_session():
            return
        return self._make_request("end_weight_update", {}, timeout=120)

    def update_weights_from_tensor(
        self,
        serialized_named_tensors: list[str],
        load_format: str | None = None,
        flush_cache: bool = False,
        weight_version: str | None = None,
        selector: str | None = None,
        disable_draft_model: bool | None = None,
    ):
        """Update model weights from tensor data. The HTTP server will only
        post meta data, and the real weights will be copied directly from GPUs.

        Note: The model should be on GPUs rather than CPU for this functionality to work properly.
        If you encounter issues, ensure your model is loaded on GPU devices rather than CPU.
        """
        payload = {
            "serialized_named_tensors": serialized_named_tensors,
            "load_format": load_format,
            "flush_cache": flush_cache,
        }
        if weight_version is not None:
            payload["weight_version"] = weight_version
        if selector is not None:
            payload["selector"] = selector
        if disable_draft_model is not None:
            payload["disable_draft_model"] = disable_draft_model
        return self._make_request(
            "update_weights_from_tensor",
            payload,
        )

    def update_weight_version(self, weight_version: str) -> dict:
        """Publish a completed routed update while generation is still
        paused."""
        return self._make_request(
            "update_weight_version", {"new_version": weight_version, "abort_all_requests": False}
        )

    def get_server_info_layout(self) -> tuple[dict, dict]:
        """Merge ``/server_info`` with scheduler-side overrides into the
        resolved parallelism and placement fields.

        The first return value is the merged layout; the second is the raw
        server info for callers that need its extra fields. Only the engine
        group's node-0 worker serves HTTP, so other nodes cannot answer.
        Unlike ``get_expert_weight_sync_layout`` this carries no worker-type
        restriction: P/D disaggregated groups report the same layout fields,
        and colocated trainers need them for coverage negotiation regardless
        of their prefill/decode role.
        """
        if self.node_rank != 0:
            raise ValueError("Engine layout reporting requires a node-0 rollout engine")
        for _ in range(2):
            info = self._get_engine_info("server_info", timeout=30)
            # /server_info can time out fetching scheduler state while still
            # returning HTTP 200. Retry once before rejecting an unknown auto layout.
            if info.get("internal_states") or info.get("moe_runner_backend") != "auto":
                break
        keys = (
            "model_path",
            "revision",
            "device",
            "tp_size",
            "ep_size",
            "pp_size",
            "moe_dp_size",
            "dwdp_size",
            "enable_eplb",
            "ep_num_redundant_experts",
            "init_expert_location",
            "ep_join_mode",
            "elastic_ep_backend",
            "speculative_algorithm",
            "speculative_draft_model_path",
            "speculative_draft_model_revision",
            "moe_runner_backend",
            "moe_a2a_backend",
            "json_model_override_args",
            "dtype",
            "quantization",
            "enable_lora",
            "enable_dp_attention",
            "disable_shared_experts_fusion",
            "enforce_shared_experts_fusion",
            "kt_weight_path",
            "custom_weight_loader",
        )
        layout = {key: info[key] for key in keys if key in info}
        # Scheduler-side load-time overrides may differ from the HTTP process's
        # startup config. Never infer the native layout from a stale "auto".
        states = info.get("internal_states") or []
        if states:
            layouts = [{**layout, **{key: state[key] for key in keys if key in state}} for state in states]
            if any(candidate != layouts[0] for candidate in layouts[1:]):
                raise ValueError("Rollout schedulers disagree on the expert weight layout")
            layout = layouts[0]
        return layout, info

    def get_expert_weight_sync_layout(self) -> dict:
        """Return resolved layout settings for opt-in colocated expert routing
        and direct BF16 loading."""
        from relax.utils.misc import get_hf_config

        if self.worker_type != "regular":
            raise ValueError("Expert routing requires a regular rollout engine")
        layout, info = self.get_server_info_layout()
        states = info.get("internal_states") or []
        # ROCm also reports device="cuda". The local platform probe only describes
        # receivers spawned here, not an externally managed HTTP engine.
        layout["is_cuda"] = (
            getattr(self, "process", None) is not None
            and layout.get("device") == "cuda"
            and device_utils.get_accelerator_type() == device_utils.AcceleratorType.CUDA
        )
        model_overrides = json.loads(layout.get("json_model_override_args") or "{}")
        revision = info.get("revision")
        config = None
        if not (model_overrides or revision):
            try:
                config = get_hf_config(layout["model_path"])
            except ValueError:
                # SGLang supports native configs that are absent from Transformers' registry.
                pass
        if config is None:
            # The ROCm image still uses SGLang 0.5.21, which predates the v1 module move.
            try:
                from sglang.srt.hf_transformers.config import get_config as get_sglang_config
            except ModuleNotFoundError as exc:
                if exc.name not in {"sglang.srt.hf_transformers", "sglang.srt.hf_transformers.config"}:
                    raise
                from sglang.srt.utils.hf_transformers_utils import get_config as get_sglang_config

            config = get_sglang_config(
                layout["model_path"],
                trust_remote_code=info.get("trust_remote_code", True),
                revision=revision,
                model_override_args=model_overrides,
            )
        text_config = (
            getattr(config, "text_config", None)
            or getattr(getattr(config, "thinker_config", None), "text_config", None)
            or config
        )
        if "dtype" in layout:
            from sglang.srt.configs.model_config import _get_and_verify_dtype

            layout["dtype"] = str(_get_and_verify_dtype(text_config, layout["dtype"])).removeprefix("torch.")
        if (
            states
            and all("moe_runner_backend" in state for state in states)
            and layout.get("moe_runner_backend") == "auto"
            and not layout.get("quantization")
            and layout["is_cuda"]
        ):
            # Unquantized CUDA FusedMoE uses the standard Triton layout for auto.
            # Quantization, remapping and fused shared experts are still checked
            # by DirectExpertLayout; this does not change the engine's settings.
            layout["moe_runner_backend"] = "triton"
        layout["num_experts"] = getattr(text_config, "num_experts", None) or getattr(
            text_config, "n_routed_experts", None
        )
        layout["num_shared_experts"] = (
            getattr(text_config, "n_shared_experts", None)
            or getattr(text_config, "num_shared_experts", None)
            or int(bool(getattr(text_config, "shared_expert_intermediate_size", 0)))
        )
        for key in ("hidden_size", "moe_intermediate_size"):
            layout[key] = getattr(text_config, key, None)
        # Match SGLang's checkpoint metadata precedence, including multimodal wrappers.
        quantization = getattr(config, "quantization_config", None)
        if quantization is None:
            quantization = getattr(text_config, "quantization_config", None)
        if quantization is None:
            quantization = getattr(config, "compression_config", None)
        layout["quantization_config"] = (
            quantization.to_dict() if quantization is not None and not isinstance(quantization, dict) else quantization
        )
        return layout

    def load_lora_adapter_from_tensors(
        self,
        lora_name: str,
        serialized_tensors: list[str],
        config_dict: dict,
        load_format: str | None = None,
        pinned: bool = False,
    ) -> dict | None:
        """Load one complete CPU adapter payload per TP rank; SGLang slices the
        weights.

        Each payload must be serialized separately so every consumer owns a
        shared-storage reference. The server must have LoRA enabled and DP=1.
        """
        return self._make_request(
            "load_lora_adapter_from_tensors",
            {
                "lora_name": lora_name,
                "config_dict": config_dict,
                "serialized_named_tensors": serialized_tensors,
                "load_format": load_format,
                "pinned": pinned,
            },
        )

    def update_lora_from_distributed(
        self,
        lora_name: str,
        names: list[str],
        dtypes: list,
        shapes: list,
        config_dict: dict,
        group_name: str,
        pinned: bool = False,
    ) -> dict | None:
        """Load/refresh a LoRA adapter whose tensors arrive over an NCCL group.

        — no disk IO.

        NCCL counterpart to :meth:`load_lora_adapter_from_tensors`. The HTTP call
        only carries metadata (``names``/``dtypes``/``shapes``/``config_dict``); the
        actual adapter tensors are broadcast ``src=0`` on ``group_name`` (the same
        weight-update group base weights use) and received on the SGLang side by
        ``/update_lora_from_distributed``. Fully-async uses this instead of a shared-
        directory handoff, so no adapter ever touches the network FS.

        Same-name replacement is handled server-side, so no separate
        ``/unload_lora_adapter`` call is needed. Requires ``--enable-lora`` and
        ``dp_size == 1``.

        Args:
            lora_name: Adapter name; rollout requests pass ``lora_path=lora_name``.
            names: Adapter tensor names (HF-PEFT layout), defining the broadcast order.
            dtypes: Per-tensor dtypes (``torch.dtype`` or str), serialized as bare names.
            shapes: Per-tensor shapes.
            config_dict: HF-PEFT config dict (see ``build_hf_peft_config_dict``).
            group_name: NCCL group to receive the tensors on.
            pinned: Pin the adapter against LRU eviction (kept False; one self-managed adapter).

        Returns:
            Response dict from the server (``{"success": bool, ...}``), or None on non-lead node.
        """
        return self._make_request(
            "update_lora_from_distributed",
            {
                "lora_name": lora_name,
                "config_dict": config_dict,
                "names": names,
                "dtypes": [str(dtype).replace("torch.", "") for dtype in dtypes],
                "shapes": shapes,
                "group_name": group_name,
                "pinned": pinned,
            },
        )

    def unload_lora_adapter(self, lora_name: str) -> dict | None:
        """Unload a previously registered LoRA adapter by name.

        Used in adapter mode to drop the prior adapter version before registering a refreshed
        one under the same name, so adapters do not accumulate / collide in the engine's LoRA
        registry.

        Args:
            lora_name: Adapter name to unload.

        Returns:
            Response dict from the server (``{"success": bool, ...}``), or None on non-lead node.
        """
        return self._make_request("unload_lora_adapter", {"lora_name": lora_name})

    def abort_requests(self, timeout: float = _SGLANG_HTTP_ATTEMPT_TIMEOUT_S):
        """Best-effort abort of all in-flight requests on the engine.

        Called while draining before offload (``release_memory_occupation``) so
        lingering requests do not block ``flush_cache``: SGLang returns HTTP
        400 from ``/flush_cache`` while the scheduler still has pending/running
        requests. A GenRM judge/summary ``/generate`` left over from a partial
        rollout can keep decoding for minutes, which otherwise times out the
        offload and kills the job. Aborting drains the scheduler so the
        subsequent flush + memory release proceed. Never raises — abort failure
        must not block the offload path.
        """
        if self.node_rank != 0:
            return
        try:
            requests.post(
                f"http://{self.server_host}:{self.server_port}/abort_request",
                json={"abort_all": True},
                timeout=timeout,
                **getattr(self, "_admin_request_kwargs", {}),
            ).raise_for_status()
        except Exception as e:  # best-effort, keep offloading
            logger.info(f"abort_requests failed (continuing to flush): {e}")

    def flush_cache(
        self,
        timeout_s: float = 120.0,
        max_connect_errors: int = _MAX_CONSECUTIVE_CONNECT_ERRORS,
        *,
        stop_event: threading.Event | None = None,
    ):
        """Flush the cache of the server."""
        if self.node_rank != 0:
            return
        deadline = time.monotonic() + timeout_s
        connect_errors = 0
        # flush cache will not return status_code 200 when there are pending requests
        while (budget := deadline - time.monotonic()) > 0:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("GenRM drain superseded")
            try:
                response = requests.get(
                    f"http://{self.server_host}:{self.server_port}/flush_cache",
                    timeout=min(_SGLANG_HTTP_ATTEMPT_TIMEOUT_S, budget),
                    **getattr(self, "_admin_request_kwargs", {}),
                )
                if response.status_code == 200:
                    # A transport timeout does not bound total wall time.
                    if time.monotonic() >= deadline:
                        break
                    return
                # 400 = running/waiting requests present; wait and retry below.
                connect_errors = 0
            except requests.exceptions.ConnectionError as e:
                connect_errors += 1
                logger.warning(
                    f"Cannot reach {self.server_host}:{self.server_port}/flush_cache "
                    f"({connect_errors}/{max_connect_errors}): {e}"
                )
                if connect_errors >= max_connect_errors:
                    raise ConnectionError(
                        f"Engine {self.server_host}:{self.server_port} unreachable while "
                        f"flushing cache ({connect_errors} consecutive connection errors) "
                        f"— the server process is most likely dead."
                    ) from e
            except Exception as e:
                connect_errors = 0
                logger.info(f"Error flushing cache: {e}")
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(1.0, remaining))
        raise TimeoutError("Timeout while flushing cache.")

    def _set_server_process(self, process: multiprocessing.Process) -> None:
        self.process = process
        if self._startup_cancel.is_set():
            raise RuntimeError("SGLang startup cancelled")

    def is_server_alive(self) -> bool:
        """Check local process liveness on both head and follower actors."""
        process = getattr(self, "process", None)
        return process is not None and process.is_alive()

    def shutdown(self, *, wait_for_exit: float | None = None, unregister: bool = True) -> None:
        self._startup_cancel.set()
        if self.args.rollout_external:
            return
        try:
            if unregister and hasattr(self, "node_rank"):
                deferred_colocate = (
                    getattr(self, "_skip_router_registration", False)
                    and getattr(self, "_is_scaled_out", False)
                    and is_sync_colocate(self.args)
                )
                if not deferred_colocate:
                    self.unregister_from_router(timeout=5.0)
                elif getattr(self, "_router_registration_pending", False) or self._router_worker_id is not None:
                    self.unregister_from_router(timeout=5.0, allow_already_absent=True)
        finally:
            with self._process_lock:
                if self.process is not None:
                    timeout = self.shutdown_timeout if wait_for_exit is None else wait_for_exit
                    stop_server_process(self.process, timeout=timeout)
                    self.process = None

    def shutdown_for_recovery(self, timeout: float = 15.0, *, unregister: bool = True) -> None:
        """Confirm the still-observable local server tree exits after
        shutdown."""
        import psutil

        process = getattr(self, "process", None)
        if self.args.rollout_external or process is None or not process.is_alive():
            raise RuntimeError("Local recovery requires a live, owned SGLang server process")
        root = psutil.Process(process.pid)
        processes = [root, *root.children(recursive=True)]
        self.shutdown()

        def still_running(child: psutil.Process) -> bool:
            try:
                return child.is_running() and child.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False

        # Orphaned zombies cannot execute or retain GPU resources, but only
        # their new parent can reap them. Do not wait for that unrelated parent.
        _, alive = psutil.wait_procs([child for child in processes if still_running(child)], timeout=timeout)
        alive = [child for child in alive if still_running(child)]
        if alive:
            raise RuntimeError(f"SGLang server processes did not exit: {[child.pid for child in alive]}")
        if unregister and (client := getattr(self, "checkpoint_engine_client", None)) is not None:
            run(client.unregister_for_recovery(replaced_role="rollout"))

    def shutdown_for_rollout_update(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.is_alive():
            # The parallelism switch already removed the slot from DCS.
            self.shutdown_for_recovery(unregister=False)

    def __del__(self):
        """Safety net: kill SGLang child processes when the actor is garbage-
        collected.

        This prevents orphaned sglang::scheduler / sglang::detokenizer
        processes from lingering after training completes, in case shutdown()
        was not called explicitly (e.g. Ray actor GC without explicit cleanup).
        """
        process = getattr(self, "process", None)
        if process is not None:
            try:
                stop_server_process(process, timeout=getattr(self, "shutdown_timeout", 30.0))
            except Exception:
                pass

    def get_url(self) -> str | None:
        """Return the HTTP URL of this engine, or None for non-node-0
        engines."""
        if self.node_rank != 0:
            return None
        return f"http://{self.server_host}:{self.server_port}"

    def get_pd_router_worker_spec(self) -> dict | None:
        """Describe a healthy node-0 engine for managed static PD startup."""
        if self.node_rank != 0:
            return None
        if self.worker_type not in {"prefill", "decode"} or getattr(self, "_router_dp_size", None) != 1:
            raise ValueError("Managed static PD startup requires a P/D engine with dp_size=1")
        bootstrap_port = getattr(self, "_router_bootstrap_port", None)
        if self.worker_type == "prefill" and (type(bootstrap_port) is not int or not 1 <= bootstrap_port <= 65535):
            raise ValueError("Prefill bootstrap port is unavailable")
        return {"url": self.get_url(), "worker_type": self.worker_type, "bootstrap_port": bootstrap_port}

    def bind_registered_pd_worker(self, router_ip: str, router_port: int, worker: dict) -> bool:
        """Adopt an existing static worker without issuing a second POST."""
        if not router_ip or type(router_port) is not int or not 1 <= router_port <= 65535:
            raise ValueError("A reachable router endpoint is required")
        expected = self.get_pd_router_worker_spec()
        if expected is None:
            raise ValueError("Only node-0 engines may adopt a router worker")
        worker_id = worker.get("id")
        if (
            worker.get("url", "").rstrip("/") != expected["url"].rstrip("/")
            or worker.get("worker_type") != expected["worker_type"]
            or worker.get("is_healthy") is not True
            or not isinstance(worker_id, str)
            or not worker_id
            or "@" in worker_id
            or (self.worker_type == "prefill" and worker.get("bootstrap_port") != expected["bootstrap_port"])
        ):
            raise ValueError("Router worker does not match the initialized PD engine")
        self.router_ip, self.router_port = router_ip, router_port
        self._router_worker_id = worker_id
        self._router_unregister_submitted = False
        self._skip_router_registration = False
        return True

    def _wait_for_registered_worker(self, timeout: float = 60.0, *, healthy: bool = True) -> None:
        """Wait for the Router to apply its asynchronous registration."""
        deadline = time.monotonic() + timeout
        url = self.get_url()
        if url is None:
            return
        pd = self.worker_type in ("prefill", "decode")
        if pd:
            self.get_pd_router_worker_spec()
        last_error = None
        while time.monotonic() < deadline:
            try:
                response = requests.get(
                    f"http://{self.router_ip}:{self.router_port}/workers",
                    timeout=min(5.0, max(0.1, deadline - time.monotonic())),
                )
                response.raise_for_status()
                matches = [
                    worker
                    for worker in response.json().get("workers", [])
                    if worker.get("url", "").rstrip("/") == url.rstrip("/")
                ]
                if len(matches) > 1:
                    raise ValueError(f"Duplicate {'PD ' if pd else ''}worker URL in router registry")
                if len(matches) == 1 and (not healthy or matches[0].get("is_healthy") is True):
                    registered_id = self._router_worker_id
                    if registered_id is not None and matches[0].get("id") != registered_id:
                        raise ValueError(f"{'PD' if pd else 'Router'} worker registration ID changed before readiness")
                    if pd:
                        self.bind_registered_pd_worker(self.router_ip, self.router_port, matches[0])
                    else:
                        worker = matches[0]
                        actor_id = ray.get_runtime_context().get_actor_id()
                        if worker.get("metadata", {}).get("relax_actor_id") != actor_id or not worker.get("id"):
                            raise ValueError("Router worker does not match the registering engine")
                        self._router_worker_id = str(worker["id"])
                        self._router_unregister_submitted = False
                        self._skip_router_registration = False
                    return
            except requests.RequestException as error:
                last_error = type(error).__name__
            time.sleep(0.25)
        if pd:
            raise TimeoutError(f"PD worker did not become ready in the router: {last_error}")
        raise TimeoutError(f"Worker registration was not confirmed by the router: {last_error}")

    def get_pid_and_node_id(self) -> dict:
        """Return the PID and Ray node ID of this engine.

        Returns:
            dict with 'pid' (int) and 'node_id' (str) keys.
        """
        node_id = ""
        try:
            node_id = ray.get_runtime_context().get_node_id()
        except Exception:
            pass
        return {"pid": os.getpid(), "node_id": node_id}

    def register_to_router(
        self, bootstrap_port: int | None = None, strict: bool = True, *, confirm: bool = False
    ) -> bool:
        required = getattr(self, "_require_router_registration", False)
        if self.node_rank != 0:
            return True
        if not self.router_ip or not self.router_port:
            return not (required or confirm)
        if self.is_evicted():
            return False

        worker_url = f"http://{self.server_host}:{self.server_port}"
        tracked = required or (confirm and parse(sglang_router.__version__) >= parse("0.3.0"))
        confirm_timeout = 15.0 if confirm else 60.0
        try:
            if tracked and (
                getattr(self, "_router_registration_pending", False)
                or (self._router_worker_id is not None and not self._router_unregister_submitted)
            ):
                # A POST may be accepted before health registration completes.
                # Retry its readiness check, not the mutation that creates a worker.
                self._wait_for_registered_worker(timeout=confirm_timeout)
                self._router_registration_pending = False
                return True
            if required and self.worker_type == "prefill" and bootstrap_port is None:
                bootstrap_port = self._router_bootstrap_port
            payload = {
                "url": worker_url,
                "worker_type": self.worker_type,
            }
            if (required or getattr(self, "_is_scaled_out", False)) and parse(sglang_router.__version__) >= parse(
                "0.3.0"
            ):
                payload["labels"] = {"relax_actor_id": ray.get_runtime_context().get_actor_id()}
            if self.worker_type == "prefill" and bootstrap_port is not None:
                payload["bootstrap_port"] = bootstrap_port
            if tracked:
                # The router may accept the worker before its HTTP response
                # is lost. Reconcile that mutation instead of posting twice.
                self._router_registration_pending = True
                self._router_worker_id = None
            try:
                response = requests.post(
                    f"http://{self.router_ip}:{self.router_port}/workers",
                    json=payload,
                    timeout=10 if confirm else 30,
                )
            except ConnectTimeout:
                if tracked:
                    self._router_registration_pending = False
                raise
            if tracked and response.status_code >= 400:
                # Client rejections and the router's queue errors prove
                # that no registration was submitted. A gateway timeout
                # or an unrecognized server error can still hide acceptance.
                rejected = 400 <= response.status_code < 500 and response.status_code != 408
                if response.status_code == 500:
                    try:
                        body = response.json()
                    except ValueError:
                        body = None
                    rejected = (
                        isinstance(body, dict)
                        and body.get("code") == "INTERNAL_SERVER_ERROR"
                        and isinstance(body.get("error"), str)
                    )
                if rejected:
                    self._router_registration_pending = False
            response.raise_for_status()
            self._router_worker_id = None
            try:
                response_payload = response.json()
            except ValueError:
                response_payload = {}
            if isinstance(response_payload, dict):
                worker_id = response_payload.get("worker_id")
                if worker_id is not None and str(worker_id):
                    self._router_worker_id = str(worker_id)
            if self._router_worker_id is None:
                location = response.headers.get("Location")
                if not location and isinstance(response_payload, dict):
                    location = response_payload.get("location")
                try:
                    location_path = urlsplit(location).path.rstrip("/")
                except (TypeError, ValueError):
                    location_path = ""
                parent_path, separator, worker_id = location_path.rpartition("/")
                if separator and parent_path.endswith("/workers") and worker_id:
                    self._router_worker_id = worker_id
            if self._router_worker_id is None:
                logger.warning(f"Router did not return a worker_id while registering engine {worker_url}.")
            self._router_unregister_submitted = False
            if tracked:
                self._router_registration_pending = True
                self._wait_for_registered_worker(timeout=confirm_timeout)
                self._router_registration_pending = False
            if confirm:
                self._skip_router_registration = False
            logger.info(f"Registered engine {worker_url} to router {self.router_ip}:{self.router_port}")
            return True
        except Exception as e:
            logger.warning(f"Failed to register engine to router: {e}")
            return False

    def _wait_for_router_removal(self, worker_url: str, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        last_error = None
        while True:
            try:
                response = requests.get(
                    f"http://{self.router_ip}:{self.router_port}/workers",
                    timeout=min(5.0, max(1.0, deadline - time.monotonic())),
                )
                response.raise_for_status()
                workers = response.json().get("workers", [])
                if not any(
                    isinstance(worker, dict) and router_worker_base_url(worker.get("url", "")) == worker_url
                    for worker in workers
                ):
                    return True
                last_error = None
            except Exception as e:
                last_error = e

            if time.monotonic() >= deadline:
                error_suffix = f": {last_error}" if last_error is not None else ""
                logger.warning(f"Timed out waiting for worker {worker_url} to leave the router{error_suffix}")
                return False
            time.sleep(0.5)

    def unregister_from_router(
        self, wait_for_removal: bool = False, timeout: float = 30.0, *, allow_already_absent: bool = False
    ) -> bool:
        if self.node_rank != 0 or not self.router_ip or not self.router_port:
            return True
        worker_url = f"http://{self.server_host}:{self.server_port}"
        router_version = parse(sglang_router.__version__)
        if self._router_unregister_submitted:
            if not wait_for_removal or router_version < parse("0.3.0"):
                return True
            removed = self._wait_for_router_removal(worker_url, timeout)
            if not removed:
                self._router_unregister_submitted = False
            return removed

        try:
            if allow_already_absent and getattr(self, "_router_registration_pending", False):
                # An accepted or uncertain POST may still be queued. Resolve this
                # generation before allowing absence to count as removal.
                self._wait_for_registered_worker(timeout=timeout, healthy=False)
                self._router_registration_pending = False
            if router_version < parse("0.3.0"):
                response = requests.delete(
                    f"http://{self.router_ip}:{self.router_port}/workers/{quote(worker_url, safe='')}",
                    timeout=timeout,
                )
            elif self._router_worker_id is not None:
                response = requests.delete(
                    f"http://{self.router_ip}:{self.router_port}/workers/{quote(self._router_worker_id, safe='')}",
                    timeout=timeout,
                )
            elif allow_already_absent:
                # No confirmed worker ID or unresolved registration remains.
                return True
            else:
                workers_response = requests.get(
                    f"http://{self.router_ip}:{self.router_port}/workers",
                    timeout=timeout,
                )
                workers_response.raise_for_status()
                all_workers = workers_response.json().get("workers", [])
                exact_worker = None
                dp_worker_found = False
                for worker in all_workers:
                    if not isinstance(worker, dict):
                        continue
                    listed_worker_url = worker.get("url")
                    if listed_worker_url == worker_url:
                        exact_worker = worker
                    elif (
                        isinstance(listed_worker_url, str) and router_worker_base_url(listed_worker_url) == worker_url
                    ):
                        dp_worker_found = True

                if dp_worker_found:
                    logger.warning(
                        f"Cannot unregister DP-aware engine {worker_url} without its registration worker ID."
                    )
                    return False
                if exact_worker is None:
                    logger.warning(f"Worker {worker_url} not found in router during unregister.")
                    return False

                worker_id = exact_worker.get("id")
                if worker_id is None or str(worker_id) == "":
                    logger.warning(f"Router worker {worker_url} did not have a worker ID during unregister.")
                    return False
                response = requests.delete(
                    f"http://{self.router_ip}:{self.router_port}/workers/{quote(str(worker_id), safe='')}",
                    timeout=timeout,
                )
            if response.status_code != 404:
                response.raise_for_status()
            self._router_unregister_submitted = True
            if wait_for_removal and router_version >= parse("0.3.0"):
                removed = self._wait_for_router_removal(worker_url, timeout)
                if not removed:
                    self._router_unregister_submitted = False
                    return False
            logger.info(f"Unregistered engine {worker_url} from router {self.router_ip}:{self.router_port}")
            return True
        except Exception as e:
            logger.warning(f"Failed to unregister engine from router: {e}")
            return False

    def get_rank(self) -> int:
        """Return the engine rank assigned during __init__."""
        return self.rank

    def get_weight_version(self) -> str | None:
        if self.node_rank != 0:
            return
        return self._get_engine_info("model_info")["weight_version"]

    def release_memory_occupation(self):
        self.flush_cache()
        return self._make_request("release_memory_occupation")

    def resume_memory_occupation(self, tags: list[str] | None = None):
        """Available tags for multi-stage resume: weights, kv_cache."""
        return self._make_request(
            "resume_memory_occupation",
            {"tags": tags},
        )

    def check_weights(self, action: str):
        return self._make_request("weights_checker", {"action": action})

    def init_weights_update_group(
        self,
        master_address,
        master_port,
        rank_offset,
        world_size,
        group_name,
        backend,
        *,
        timeout: float | None = None,
    ):
        return self._make_request(
            "init_weights_update_group",
            {
                "master_address": master_address,
                "master_port": master_port,
                "rank_offset": rank_offset,
                "world_size": world_size,
                "group_name": group_name,
                "backend": backend,
            },
            timeout=timeout,
        )

    def destroy_weights_update_group(self, group_name, *, strict: bool = False):
        try:
            return self._make_request(
                "destroy_weights_update_group",
                {
                    "group_name": group_name,
                },
                timeout=30 if strict else None,
            )
        except requests.exceptions.RequestException:
            if strict:
                raise
            # catch the case there the engine is just created and does not have the group.
            pass

    def update_weights_from_distributed(
        self,
        names,
        dtypes,
        shapes,
        group_name,
        flush_cache=False,
        weight_version: str | None = None,
        *,
        timeout: float | None = None,
    ):
        payload = {
            "names": names,
            "dtypes": [str(dtype).replace("torch.", "") for dtype in dtypes],
            "shapes": shapes,
            "group_name": group_name,
            "flush_cache": flush_cache,
        }
        if weight_version is not None:
            payload["weight_version"] = weight_version
        if self._sync_nextn_draft:
            payload["selector"] = "all"
        return self._make_request(
            "update_weights_from_distributed",
            payload,
            timeout=timeout,
        )

    def init_weights_send_group_for_remote_instance(
        self, master_address, ports, group_rank, world_size, group_name="weight_send_group", backend="nccl"
    ):
        return self._make_request(
            "init_weights_send_group_for_remote_instance",
            {
                "master_address": master_address,
                "ports": ports,
                "group_rank": group_rank,
                "world_size": world_size,
                "group_name": group_name,
                "backend": backend,
            },
        )

    def send_weights_to_remote_instance(self, master_address, ports, group_name="weight_send_group"):
        return self._make_request(
            "send_weights_to_remote_instance",
            {
                "master_address": master_address,
                "ports": ports,
                "group_name": group_name,
            },
        )

    def get_scale_weight_sync_transport_fingerprint(self) -> dict:
        """The engine's NCCL transport env — a cheap fingerprint (no NCCL, no
        subprocess) for the Stage-1 seed-vs-new compatibility gate before the
        real probe."""
        return transport_fingerprint()

    def run_scale_weight_sync_precheck(
        self,
        master_address: str,
        ports: str,
        group_rank: int,
        run_token: str,
        tp_size: int,
        timeout_secs: float,
        *,
        world_size: int | None = None,
        expires_at: float | None = None,
    ) -> dict:
        """Run an independent NCCL probe without touching ModelRunner groups.

        The probe reuses this actor's node, GPU mapping, Python environment,
        and NCCL environment. It launches local subprocesses only; no new Ray
        actor or GPU allocation is created. Transport variables are inherited
        verbatim, so socket-only mode is accepted only when both engine actors
        already received the same job-start environment.
        """
        if self.node_rank != 0 and world_size is None:
            return {"success": False, "category": PrecheckProbeCategory.UNSUPPORTED_NODE_RANK.value, "results": []}
        local_gpu_count = min(self.num_gpus_per_engine, self.args.num_gpus_per_node)
        if tp_size != local_gpu_count:
            return {
                "success": False,
                "category": PrecheckProbeCategory.UNSUPPORTED_TOPOLOGY.value,
                "message": f"precheck requires one local process per TP rank: {tp_size=} {local_gpu_count=}",
                "results": [],
            }

        if expires_at is not None:
            timeout_secs = min(timeout_secs, expires_at - time.time())
            if timeout_secs <= 0:
                return {"success": False, "category": PrecheckProbeCategory.TIMEOUT.value, "results": []}
        port_list = ports.split(",")
        if len(port_list) != tp_size:
            return {
                "success": False,
                "category": PrecheckProbeCategory.INVALID_PORTS.value,
                "message": f"expected {tp_size} ports, got {len(port_list)}",
                "results": [],
            }

        env = os.environ.copy()
        visible_env = device_utils.get_visible_devices_env_var()
        try:
            parent_device_ids, selected_visible = _scale_gpu_mapping(
                self.base_gpu_id, tp_size, colocate=world_size is not None
            )
        except ValueError as exc:
            return {
                "success": False,
                "category": PrecheckProbeCategory.GPU_MAPPING_MISMATCH.value,
                "message": str(exc),
                "results": [],
            }
        # Ray intentionally does not isolate this actor's CVD. Restrict each
        # probe process tree to exactly the GPUs already assigned to the engine.
        env[visible_env] = ",".join(selected_visible)
        # Diagnostic verbosity is local to the probe subprocess and does not
        # alter the seed ModelRunner environment or transport selection.
        env["NCCL_DEBUG"] = "INFO"
        env["NCCL_DEBUG_SUBSYS"] = "INIT,NET"
        env.pop("NCCL_DEBUG_FILE", None)
        if world_size is not None:
            env["NCCL_CUMEM_ENABLE"] = self._colocate_probe_cumem

        # Each probe creates a CUDA context next to the live ModelRunner. Check
        # every assigned device before launching any child so low headroom
        # fails closed without partially starting a probe. SGLang reserves
        # ~85-90% VRAM via mem-fraction-static, so a healthy engine often has
        # <2 GiB free even though a probe only needs a CUDA context + tiny NCCL
        # buffers (~few hundred MB); default to a realistic 512 MiB floor.
        min_free_bytes = Envs.RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MIN_FREE_BYTES
        memory_results = []
        try:
            import torch

            physical_ids = range(self.base_gpu_id, self.base_gpu_id + tp_size)
            if world_size is not None:
                physical_ids = map(int, selected_visible)
            for local_rank, (physical_id, parent_device_id) in enumerate(zip(physical_ids, parent_device_ids)):
                free_bytes, total_bytes = torch.cuda.mem_get_info(parent_device_id)
                memory_results.append(
                    {
                        "local_rank": local_rank,
                        "physical_gpu_id": physical_id,
                        "parent_device_id": parent_device_id,
                        "free_bytes": free_bytes,
                        "total_bytes": total_bytes,
                        "required_free_bytes": min_free_bytes,
                    }
                )
        except Exception as exc:
            return {
                "success": False,
                "category": PrecheckProbeCategory.MEMORY_CHECK_FAILED.value,
                "message": f"failed to query GPU memory: {type(exc).__name__}: {exc}",
                "memory": memory_results,
                "results": [],
            }
        if any(item["free_bytes"] < min_free_bytes for item in memory_results):
            return {
                "success": False,
                "category": PrecheckProbeCategory.INSUFFICIENT_GPU_MEMORY.value,
                "memory": memory_results,
                "results": [],
            }

        if expires_at is not None:
            timeout_secs = min(timeout_secs, expires_at - time.time())
            if timeout_secs <= 0:
                return {"success": False, "category": PrecheckProbeCategory.TIMEOUT.value, "results": []}
        deadline = time.monotonic() + timeout_secs
        terminate = scale_utils._terminate_probe_process
        if world_size is not None:
            terminate = functools.partial(terminate, grace_secs=0.1)
        processes = []
        try:
            log_directory = tempfile.TemporaryDirectory(prefix=f"relax-nccl-precheck-{run_token}-")
        except OSError:
            logger.exception("Could not create the NCCL probe log directory")
            return {"success": False, "stopped": True, "category": PrecheckProbeCategory.LAUNCH_TRANSIENT.value}

        def cleanup_probe_logs() -> None:
            try:
                log_directory.cleanup()
            except OSError:
                logger.exception("Could not remove the NCCL probe log directory %s", log_directory.name)

        for local_rank, port in enumerate(port_list):
            try:
                log_path = os.path.join(log_directory.name, f"rank-{local_rank}.log")
                log_file = open(log_path, "w", encoding="utf-8")
                process = launch_probe(
                    master_address,
                    port,
                    group_rank if world_size is None else group_rank + local_rank,
                    world_size or 2,
                    local_rank,
                    timeout_secs,
                    f"{run_token}-{local_rank}",
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
                processes.append((local_rank, process, log_file, log_path))
            except Exception as exc:
                if "log_file" in locals() and not log_file.closed:
                    log_file.close()
                for _, process, process_log, _ in processes:
                    terminate(process)
                    process_log.close()
                cleanup_probe_logs()
                return {
                    "success": False,
                    "category": PrecheckProbeCategory.LAUNCH_TRANSIENT.value,
                    "message": f"failed to launch rank {local_rank}: {type(exc).__name__}: {exc}",
                    "stopped": all(process.poll() is not None for _, process, _, _ in processes),
                    "results": [],
                }

        # Wrap the entire post-launch body so an unexpected exception (e.g.
        # ``open`` failing during result collection) cannot leak running child
        # processes (CUDA context + NCCL group on the LIVE gpu) or the tempdir.
        # The finally is idempotent: terminating an already-dead process is a
        # no-op (poll() guards it) and closing a closed file is harmless.
        try:
            while any(process.poll() is None for _, process, _, _ in processes) and time.monotonic() < deadline:
                time.sleep(0.05)

            timed_out = {local_rank for local_rank, process, _, _ in processes if process.poll() is None}
            for local_rank, process, _, _ in processes:
                if local_rank in timed_out:
                    terminate(process)

            results = []
            for local_rank, process, log_file, log_path in processes:
                # A probe wedged in an uninterruptible (D) state can survive SIGKILL,
                # so bound the join instead of blocking this actor thread forever.
                try:
                    process.wait(timeout=0 if world_size is not None else 10)
                except subprocess.TimeoutExpired:
                    logger.error(
                        f"NCCL precheck rank {local_rank} (pid {process.pid}) unresponsive after "
                        "SIGKILL; abandoning join to avoid blocking the actor"
                    )
                log_file.close()
                with open(log_path, encoding="utf-8", errors="replace") as probe_log:
                    combined_output = probe_log.read()
                parsed = None
                for line in reversed(combined_output.splitlines()):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (
                        isinstance(record, dict)
                        and record.get("run_token") == f"{run_token}-{local_rank}"
                        and isinstance(record.get("success"), bool)
                    ):
                        parsed = record
                        break
                # Category is derived from structured signals only: the manager
                # deadline, the subprocess exit code, and its JSON — never by
                # scanning the NCCL log text.
                if local_rank in timed_out:
                    category, success = PrecheckProbeCategory.TIMEOUT.value, False
                elif process.returncode == 0 and bool(parsed and parsed.get("success")):
                    category, success = None, True
                elif parsed is None:
                    # No structured output → the subprocess never really ran.
                    category, success = PrecheckProbeCategory.LAUNCH_TRANSIENT.value, False
                else:
                    # Ran but NCCL init/collective raised; carry the raw exception.
                    category, success = PrecheckProbeCategory.PROBE_FAILED.value, False
                parsed = parsed or {}
                results.append(
                    {
                        "local_rank": local_rank,
                        "success": success,
                        "category": category,
                        "returncode": process.returncode,
                        "error_type": parsed.get("error_type"),
                        "error": parsed.get("error"),
                        "result": parsed or None,
                        "log_tail": combined_output[-4000:],  # surfaced in the coordinator's failure log
                    }
                )

            failed = [result for result in results if not result["success"]]
            verdict = {
                "success": not failed,
                "category": failed[0]["category"] if failed else None,
                "error_type": failed[0].get("error_type") if failed else None,
                "error": failed[0].get("error") if failed else None,
                "run_token": run_token,
                "memory": memory_results,
                "fingerprint": {**transport_fingerprint(), "visible_devices": selected_visible},
                "results": results,
            }
        finally:
            for _, process, log_file, _ in processes:
                terminate(process)
                try:
                    log_file.close()
                except Exception:
                    pass
            cleanup_probe_logs()
        verdict["stopped"] = all(process.poll() is not None for _, process, _, _ in processes)
        return verdict

    def pause_generation(self, timeout: float | None = None):
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/pause_generation",
            json={},
            timeout=timeout,
            **getattr(self, "_admin_request_kwargs", {}),
        )
        response.raise_for_status()
        return response

    def continue_generation(self, timeout: float | None = None):
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/continue_generation",
            json={},
            timeout=timeout,
            **getattr(self, "_admin_request_kwargs", {}),
        )
        response.raise_for_status()
        return response

    def post_process_weights(
        self,
        restore_weights_before_load: bool = False,
        post_process_quantization: bool = False,
    ):
        """Update model weights from tensor data.

        The HTTP server will only post meta data, and the real weights will be copied directly from GPUs.
        Note: The model should be on GPUs rather than CPU for this functionality to work properly.
        If you encounter issues, ensure your model is loaded on GPU devices rather than CPU.
        """
        return self._make_request(
            "post_process_weights",
            {
                "restore_weights_before_load": restore_weights_before_load,
                "post_process_quantization": post_process_quantization,
            },
        )

    def simulate_crash(self):
        if self.args.rollout_external or not getattr(self, "process", None):
            logger.info(
                "simulate_crash called but no local engine process exists (rollout_external=%s); skip kill",
                self.args.rollout_external,
            )
            return

        logger.info(f"Simulating crash on engine {self.server_host}:{self.server_port}...")
        self.shutdown()

    def unregister_dcs(self):
        if self.node_rank == 0 and self.checkpoint_engine_client is not None:
            logger.info(f"Unregistering checkpoint engine client for engine {self.server_host}:{self.server_port}...")
            run(self.checkpoint_engine_client.unregister())


@dataclasses.dataclass
class _ElasticDrain:
    owner: str
    fence: bool
    stop: threading.Event
    future: concurrent.futures.Future[bool]


class GenRMEngine(SGLangEngine):
    """GenRM Engine for Generative Reward Model.

    Inherits from SGLangEngine and overrides initialization to use genrm-
    specific arguments (model path, GPU count, sampling parameters, etc.).
    """

    _genrm_relay = None
    _relay_key: str | None = None

    def init(self, dist_init_addr, port, nccl_port, host=None, disaggregation_bootstrap_port=None):
        """Initialize the genRM engine with genrm-specific arguments."""
        self._isolate_policy_config()
        self.router_ip = ""
        self.router_port = 0
        self._skip_router_registration = True
        # Memory-history dumps fan out through the rollout router, which the
        # judge never joins (it has its own GenRM router), so
        # recording would carry the stacks="all" overhead to the end of the
        # job without any dump ever landing. Teachers get the same treatment
        # in build_teacher_engine_args().
        if getattr(self.args, "record_memory_history", False):
            self.args = copy.copy(self.args)
            self.args.record_memory_history = False
            logger.info("GenRM engine skips memory history recording: dump requests only reach rollout-router engines")

        host = host or get_host_info()[1]

        def _format_v6_uri(addr):
            if not addr or addr.startswith("["):
                return addr
            try:
                if ipaddress.ip_address(addr).version == 6:
                    return f"[{addr}]"
            except ValueError:
                pass
            return addr

        host = _format_v6_uri(host)
        ip_part, port_part = dist_init_addr.rsplit(":", 1)
        dist_init_addr = f"{_format_v6_uri(ip_part)}:{port_part}"

        server_args_dict, external_engine_need_check_fields = _compute_genrm_server_args(
            self.args,
            self.rank,
            dist_init_addr,
            nccl_port,
            host,
            port,
            self.worker_type,
            disaggregation_bootstrap_port,
            base_gpu_id=self.base_gpu_id,
        )

        self._configure_admin_auth(server_args_dict, external=self.args.rollout_external)

        self.node_rank = server_args_dict["node_rank"]
        self.server_host = server_args_dict["host"]  # with [] if ipv6
        self.server_port = server_args_dict["port"]
        self._judge_model = server_args_dict.get("served_model_name") or server_args_dict.get("model_path")
        self._judge_dp = server_args_dict.get("attn_dp_size", 1)
        self._judge_api_key = server_args_dict.get("api_key")

        if self.args.rollout_external:
            self._init_external(server_args_dict, external_engine_need_check_fields=external_engine_need_check_fields)
        else:
            self._elastic_launch_gate = None
            if getattr(self.args, "_genrm_elastic_replica", False):
                self._elastic_launch_gate = multiprocessing.get_context("spawn").Semaphore(0)
            self._genrm_server_args = self._init_normal(
                server_args_dict, apply_policy_load_plan=False, launch_gate=self._elastic_launch_gate
            )

    def start_elastic_server(self, *, timeout: float) -> None:
        if self.is_evicted():
            raise RuntimeError("GenRM replica was evicted before model startup")
        self._elastic_launch_gate.release()
        if self.node_rank == 0:
            # Keep the single-threaded actor available for shutdown during model load.
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="genrm-health")
            self._elastic_ready = executor.submit(
                _wait_local_server_healthy, self._genrm_server_args, self.process, timeout=timeout
            )
            executor.shutdown(wait=False)

    def wait_elastic_server(self) -> bool:
        if not concurrent.futures.wait([self._elastic_ready], timeout=1).done:
            return False
        self._elastic_ready.result()  # Propagate initialization failures to the scale operation.
        return True

    def elastic_server_alive(self) -> bool:
        process = getattr(self, "process", None)
        return process is not None and process.is_alive()

    def requires_elastic_retirement(self) -> bool:
        return self.is_evicted() or not self.elastic_server_alive()

    def recover_elastic(self, request_ids: list[str], *, timeout: float) -> bool:
        """Seal late arrivals, drain both HTTP and scheduler work, then
        probe."""
        deadline = time.monotonic() + timeout

        def remaining() -> float:
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise TimeoutError("GenRM recovery deadline exceeded")
            return budget

        if self.requires_elastic_retirement():
            return False
        payload = {"rids": request_ids}
        # An abort acknowledgement alone doesn't exclude a delayed POST. Seal
        # those IDs for this process's lifetime before pausing the scheduler.
        result = self._make_request("relax_genrm_fence", payload, timeout=remaining())
        if result.get("sealed") is not True:
            return False
        self.drain_elastic(fence=True, timeout=remaining())
        if self.requires_elastic_retirement():
            return False
        # An already admitted request may still be in the tokenizer waiting
        # for resume, even though the scheduler reports an idle cache.
        result = self._make_request("relax_genrm_fence", payload, timeout=remaining())
        if result.get("sealed") is not True or result.get("idle") is not True:
            return False
        self.continue_generation(timeout=remaining())
        return self.health_generate(timeout=remaining()) and not self.requires_elastic_retirement()

    def drain_elastic(self, *, fence: bool, timeout: float, drain_id: str | None = None) -> bool:
        # A single drain owns the pause, deadline and connection-error count.
        # Retirement polls share an ID. Recovery and graceful close wait inline.
        deadline = time.monotonic() + timeout
        pending = getattr(self, "_elastic_drain", None)
        if pending is None:
            if drain_id is None:
                return self._drain_elastic(fence, deadline)
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="genrm-drain")
            stop = threading.Event()
            future = executor.submit(self._drain_elastic, fence, deadline, stop)
            pending = self._elastic_drain = _ElasticDrain(drain_id, fence, stop, future)
            executor.shutdown(wait=False)

        if (pending.owner, pending.fence) != (drain_id, fence):
            # A busy scheduler may never become idle until the new owner pauses it.
            pending.stop.set()
        wait = min(1.0, timeout) if drain_id is not None else timeout
        if not concurrent.futures.wait([pending.future], timeout=wait).done:
            if drain_id is None:
                raise TimeoutError("GenRM drain still in progress")
            return False
        del self._elastic_drain
        if not pending.stop.is_set():
            return pending.future.result()
        # Serialize with abandoned work, but never inherit its result. A new
        # poll starts fresh on the next RPC. Close uses its remaining budget.
        if drain_id is not None:
            return False
        return self._drain_elastic(fence, deadline)

    def _drain_elastic(self, fence: bool, deadline: float, stop: threading.Event | None = None) -> bool:
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("GenRM drain deadline exceeded")
        if not self.elastic_server_alive():
            return True
        if fence:
            try:
                self.pause_generation(timeout=timeout)
            except requests.exceptions.ConnectionError:
                if not self.elastic_server_alive():
                    return True
                raise
        self.flush_cache(timeout_s=max(0, deadline - time.monotonic()), stop_event=stop)
        return True

    def get_elastic_server_info(self, *, timeout: float = 5.0) -> dict[str, int | str]:
        process = self.process
        deadline = time.monotonic() + timeout
        while os.getsid(process.pid) != process.pid:
            budget = deadline - time.monotonic()
            if not process.is_alive() or budget <= 0:
                raise RuntimeError("GenRM server session did not start")
            time.sleep(min(0.05, budget))
        return {
            "node_id": ray.get_runtime_context().get_node_id(),
            "session_id": process.pid,
            "pid_namespace": os.stat("/proc/self/ns/pid").st_ino,
        }

    def shutdown_elastic(self, *, timeout: float) -> None:
        import psutil

        from relax.utils.process_utils import process_is_live, server_session_exited

        if pending := getattr(self, "_elastic_drain", None):
            pending.stop.set()  # Forced shutdown bypasses graceful drain handoff.
        deadline = time.monotonic() + timeout
        process = getattr(self, "process", None)
        if process is None or getattr(self, "_elastic_exit_confirmed", False):
            return
        processes = getattr(self, "_elastic_shutdown_processes", None)
        if processes is None:
            processes = self._elastic_shutdown_processes = []
            if process.exitcode is None:
                try:
                    processes.append(psutil.Process(process.pid))
                except psutil.NoSuchProcess:
                    pass

        # Freeze ancestors before discovering children, then keep the process
        # identities across retries so a reassigned PID is never killed.
        pending = list(processes)
        seen = set()
        while pending:
            current = pending.pop()
            if current in seen or not process_is_live(current):
                continue
            seen.add(current)
            if current not in processes:
                processes.append(current)
            try:
                current.suspend()
                pending.extend(current.children())
            except psutil.NoSuchProcess:
                continue
        for current in reversed(processes):
            try:
                current.kill()
            except psutil.NoSuchProcess:
                pass
        # CUDA process teardown can take longer than the control-plane poll
        # interval. Keep ownership until exit is verified or the operation expires.
        while (remaining := deadline - time.monotonic()) > 0:
            process.join(timeout=0)
            if not any(process_is_live(child) for child in processes):
                if server_session_exited(process.pid, timeout=remaining):
                    self._elastic_exit_confirmed = True
                    return
                break
            time.sleep(min(0.2, remaining))
        raise TimeoutError("Cannot confirm the GenRM server session exited before the scale deadline")

    def get_genrm_worker(self, router_key: str) -> tuple[str, str, str, int]:
        """Start one authenticated relay per HTTP head, never on TP followers."""
        from relax.backends.sglang.genrm_router import start_managed_relay

        engine_url = self.get_url()
        if engine_url is None:
            raise RuntimeError("A GenRM follower cannot serve HTTP")
        if not self._judge_model:
            raise RuntimeError("GenRM routing requires a served model name or model path")
        if self._genrm_relay is not None and self._relay_key != router_key:
            run(self._genrm_relay.cleanup())
            self._genrm_relay = None
        if self._genrm_relay is None:
            self._genrm_relay, self._relay_url = run(
                start_managed_relay(
                    self.server_host,
                    engine_url,
                    dp_size=self._judge_dp,
                    api_key=router_key,
                    engine_key=self._judge_api_key,
                    model=self._judge_model,
                )
            )
            self._relay_key = router_key
        return self._relay_url, engine_url, self._judge_model, self._judge_dp

    def shutdown(self) -> None:
        try:
            if self._genrm_relay is not None:
                run(self._genrm_relay.cleanup())
                self._genrm_relay = None
                self._relay_key = None
        finally:
            super().shutdown()

    def _isolate_policy_config(self) -> None:
        """Keep policy launch hooks and model settings out of an independently
        configured judge."""
        engine_config = self.args.genrm_engine_config or {}
        if genrm_inherits_rollout_config(engine_config):
            return
        self.args = copy.copy(self.args)
        self.args.sglang_external_model_package = None
        self.args.optimize_routing_replay = False
        self.args.rollout_external = False
        # The Ray worker already received the judge's explicit env_vars at creation.
        explicit_env = genrm_engine_env_vars(engine_config)
        for name in (
            "SGLANG_EXTERNAL_MODEL_PACKAGE",
            "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE",
            "SGLANG_EXTERNAL_MM_MODEL_ARCH",
            "RELAX_OPTIMIZE_ROUTING_REPLAY",
            "RELAX_OPD_PER_POS_TOKEN_IDS",
            "RELAX_FORCE_LOGPROBS_BASE64",
            "SGLANG_MAMBA_CONV_DTYPE",
            *(name for adapter in model_launch_adapters() for name in adapter.POLICY_ENV_VARS),
        ):
            if name not in explicit_env:
                os.environ.pop(name, None)

    def release_memory_occupation(self):
        # GenRM is colocated on the training GPUs, so it must offload at the
        # rollout->train transition. Two failure modes are defended against here:
        #
        # 1. Admission race. SGLang's release_memory_occupation asserts the
        #    scheduler is idle (``_is_no_request``); a straggler agentic
        #    /generate admitted between our flush and the release crashes the
        #    scheduler. relax has no hard barrier guaranteeing all agentic
        #    sessions are quiesced before offload, so /pause_generation
        #    (mode="abort", the default) is issued first: it stops the scheduler
        #    from admitting new requests for the whole offloaded window AND
        #    aborts everything in flight. Admission is re-opened by
        #    continue_generation in resume_memory_occupation, after weights + KV
        #    cache are back. We still abort on each retry as a fallback in case
        #    the pause did not take (best-effort). Safe because the batch's
        #    reward/judge is already computed by offload time — no in-flight
        #    GenRM request needs to survive.
        #
        # 2. Unbounded hang. Every HTTP call must have a timeout and the whole
        #    drain must be bounded by a wall-clock deadline. Otherwise a wedged
        #    scheduler blocks rank-0 in ray.get() forever and every other rank
        #    stalls at the downstream offload barrier — a silent training hang.
        if self.node_rank == 0:
            deadline = time.monotonic() + _GENRM_OFFLOAD_DRAIN_TIMEOUT_S
            self._pause_generation_for_offload(deadline)
            connect_errors = 0
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timeout while draining GenRM before release.")
                self.abort_requests(timeout=max(_MIN_HTTP_TIMEOUT_S, deadline - time.monotonic()))
                try:
                    resp = requests.get(
                        f"http://{self.server_host}:{self.server_port}/flush_cache",
                        timeout=max(_MIN_HTTP_TIMEOUT_S, deadline - time.monotonic()),
                        **getattr(self, "_admin_request_kwargs", {}),
                    )
                    if resp.status_code == 200:
                        break
                    connect_errors = 0
                except requests.exceptions.ConnectionError as e:
                    # requests wraps urllib3's NewConnectionError, so catching the
                    # latter here would never fire and a dead engine would be
                    # retried until the drain deadline.
                    connect_errors += 1
                    logger.warning(
                        f"Cannot reach {self.server_host}:{self.server_port}/flush_cache while "
                        f"draining GenRM ({connect_errors}/{_MAX_CONSECUTIVE_CONNECT_ERRORS}): {e}"
                    )
                    if connect_errors >= _MAX_CONSECUTIVE_CONNECT_ERRORS:
                        raise ConnectionError(
                            f"GenRM engine {self.server_host}:{self.server_port} unreachable while "
                            f"draining before release ({connect_errors} consecutive connection "
                            f"errors) — the server process is most likely dead."
                        ) from e
                except Exception as e:
                    connect_errors = 0
                    logger.info(f"Error flushing GenRM cache: {e}")
                time.sleep(1)
        return self._make_request("release_memory_occupation", timeout=Envs.GENRM_OFFLOAD_RELEASE_TIMEOUT_S)

    def resume_memory_occupation(self, tags: list[str] | None = None):
        result = super().resume_memory_occupation(tags=tags)
        # Re-open admission that release_memory_occupation closed via
        # /pause_generation. Only after a full resume (weights + KV cache back):
        # GenRM always full-resumes, but the ``not tags`` guard prevents
        # re-enabling generation before KV cache exists if a partial
        # (weights-only) resume is ever introduced. Not swallowed — if the
        # engine stays paused, GenRM silently stops serving, so fail loudly.
        if self.node_rank == 0 and not tags:
            self.continue_generation(timeout=_SGLANG_HTTP_ATTEMPT_TIMEOUT_S)
        return result

    def _pause_generation_for_offload(self, deadline: float) -> None:
        """Best-effort /pause_generation (abort mode) before draining for
        offload.

        Never raises: if the pause does not take, the per-retry abort in
        release_memory_occupation still drains the engine — the pause only
        additionally closes the flush->release admission window.
        """
        try:
            self.pause_generation(timeout=max(_MIN_HTTP_TIMEOUT_S, deadline - time.monotonic()))
        except Exception as e:
            logger.warning(f"GenRM pause_generation before offload failed (continuing to drain): {e}")


def _uses_target_checkpoint_for_draft(server_args: dict) -> bool:
    model_path = server_args.get("model_path")
    if not isinstance(model_path, str) or not model_path:
        return False
    draft_path = server_args.get("speculative_draft_model_path")
    draft_revision = server_args.get("speculative_draft_model_revision") or "main"
    target_revision = server_args.get("revision") or "main"
    if draft_path is None:
        return not server_args.get("speculative_draft_model_revision") or draft_revision == target_revision
    if not isinstance(draft_path, str) or not draft_path:
        return False
    norm_model = model_path.rstrip("/") if "://" in model_path else os.path.normpath(model_path)
    norm_draft = draft_path.rstrip("/") if "://" in draft_path else os.path.normpath(draft_path)
    return norm_draft == norm_model and draft_revision == target_revision


def _should_sync_speculative_draft(
    args: Any,
    expect_server_args: dict,
    actual_server_args: dict | None = None,
) -> bool:
    """Return True when distributed weight updates should pass `selector="all"`
    so same-checkpoint NEXTN or MTP-trained EAGLE draft weights stay in sync."""
    allowed = ("NEXTN", "EAGLE") if getattr(args, "enable_mtp_training", False) else ("NEXTN",)
    if expect_server_args.get("speculative_algorithm") not in allowed:
        return False
    if actual_server_args is None:
        return _uses_target_checkpoint_for_draft(expect_server_args)
    return (
        actual_server_args.get("speculative_algorithm") in ("NEXTN", "EAGLE")
        and "model_path" in actual_server_args
        and "speculative_draft_model_path" in actual_server_args
        and _uses_target_checkpoint_for_draft(actual_server_args)
    )


def _enable_draft_weights_cpu_backup(args, sglang_overrides: dict | None = None) -> bool:
    if args.enable_mtp_training:
        return False

    speculative_algorithm = getattr(args, "sglang_speculative_algorithm", None)
    if sglang_overrides and "speculative_algorithm" in sglang_overrides:
        speculative_algorithm = sglang_overrides["speculative_algorithm"]
    return speculative_algorithm is not None


@functools.cache
def _sglang_has_weight_update_session() -> bool:
    """Probe lazily: this module is imported by every process that parses args,
    and importing ``io_struct`` there can pull torch_npu's torchair
    ``all_reduce`` patch into train actors on Ascend, which rejects float64."""
    try:
        from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput  # noqa: F401
    except ImportError:
        # SGLang < 0.5.21 accepts weight loads without an explicit update session.
        # Weight-update sessions were added in 0.5.21 (sgl-project/sglang#40777).
        return False
    return True


def _server_arg_field_names() -> tuple[str, ...]:
    """Return ServerArgs field names; newer SGLang defines it as a msgspec
    Struct instead of a dataclass."""
    # SGLang < 0.5.20 defines ServerArgs as a dataclass; 0.5.20 switched it to
    # a msgspec.Struct (sgl-project/sglang#38753).
    if dataclasses.is_dataclass(ServerArgs):
        return tuple(field.name for field in dataclasses.fields(ServerArgs))

    import msgspec

    return tuple(field.name for field in msgspec.structs.fields(ServerArgs))


def _server_parallel_args(args, gpus_per_engine, overrides, *, genrm=False):
    # The judge owns its topology. Policy groups may override the CLI per group.
    def size(name):
        return overrides.get(name, 1 if genrm else getattr(args, f"sglang_{name}", 1))

    pp = size("pp_size")
    if pp < 1 or gpus_per_engine % pp:
        raise ValueError(f"GPUs per engine ({gpus_per_engine}) must be divisible by pp_size ({pp})")
    parallel = dict(tp_size=gpus_per_engine // pp, pp_size=pp, dp_size=size("dp_size"), ep_size=size("ep_size"))
    if "tp_size" in overrides and overrides["tp_size"] != parallel["tp_size"]:
        raise ValueError(
            f"tp_size ({overrides['tp_size']}) must match GPUs per engine ({gpus_per_engine}) / pp_size ({pp})"
        )
    if parallel["dp_size"] != 1:
        raise ValueError("Relax manages independent replicas. Use dp_size=1 and attn_dp_size for attention DP.")
    attn_dp = size("attn_dp_size")
    if attn_dp < 1 or parallel["tp_size"] % attn_dp:
        raise ValueError(f"tp_size ({parallel['tp_size']}) must be divisible by attn_dp_size ({attn_dp})")
    # Relax syncs one unpinned adapter. SGLang attention DP requires pinned adapters.
    if not genrm and is_lora_enabled(args) and args.lora_adapter_mode and (pp != 1 or attn_dp != 1):
        raise ValueError("LoRA adapter tensor sync requires inference pp_size=1 and attn_dp_size=1.")
    parallel["attn_dp_size"] = attn_dp
    return parallel


def validate_genrm_elastic_topology(args, name: str, config: dict) -> None:
    """Check the resolved judge topology before acquiring elastic GPUs."""
    width = config["num_gpus_per_engine"]
    engine = config["engine_config"]
    parallel = _server_parallel_args(args, width, engine, genrm=True)
    # EP and attention DP belong to the judge. Only the remaining dimensions
    # inherit rollout defaults in _compute_genrm_server_args.
    inherit = genrm_inherits_rollout_config(engine)
    attn_cp = engine.get("attn_cp_size", getattr(args, "sglang_attn_cp_size", 1) if inherit else 1)
    moe_dp = engine.get("moe_dp_size", getattr(args, "sglang_moe_dp_size", 1) if inherit else 1)
    ep = parallel["ep_size"]
    for key, size in (("ep_size", ep), ("attn_cp_size", attn_cp), ("moe_dp_size", moe_dp)):
        if type(size) is not int or size <= 0 or width % size:
            raise ValueError(f"Elastic GenRM {name}: {key} must be a positive divisor of TP size {width}.")
    if width % (parallel["attn_dp_size"] * attn_cp):
        raise ValueError(f"Elastic GenRM {name}: attn_dp_size * attn_cp_size must divide TP size {width}.")
    if moe_dp > 1:
        if ep > 1 and ep * moe_dp != width:
            raise ValueError(
                f"Elastic GenRM {name}: ep_size * moe_dp_size must equal TP size {width} when both exceed 1."
            )
        if attn_cp != moe_dp:
            raise ValueError(f"Elastic GenRM {name}: moe_dp_size must match attn_cp_size when moe_dp_size exceeds 1.")


def _compute_genrm_server_args(
    args,
    rank,
    dist_init_addr,
    nccl_port,
    host,
    port,
    worker_type: str = "regular",
    disaggregation_bootstrap_port: int | None = None,
    base_gpu_id: int | None = None,
):
    """Compute server arguments for genRM engine.

    This is similar to _compute_server_args but uses genrm-specific arguments:
    - model_path from genrm_model_path
    - tp_size from genrm_num_gpus_per_engine
    - max_total_tokens from genrm_max_context_len
    - max_decode_steps from genrm_max_response_len
    - sampling parameters from genrm_temperature, genrm_top_p, genrm_top_k
    """
    engine_config = args.genrm_engine_config or {}
    inherit_rollout_config = genrm_inherits_rollout_config(engine_config)
    nnodes = max(1, args.genrm_num_gpus_per_engine // args.num_gpus_per_node)
    node_rank = rank % nnodes
    base = base_gpu_id if base_gpu_id is not None else get_base_gpu_id(args, rank)
    base = _to_local_gpu_id(base)

    hf_model_path = args.genrm_model_path
    server_arg_fields = set(_server_arg_field_names())
    kwargs = {
        "model_path": hf_model_path if is_s3_uri(hf_model_path) else os.path.normpath(hf_model_path),
        "trust_remote_code": True,
        "random_seed": args.seed + rank,
        # The manager offloads the judge whenever offload_rollout is enabled.
        "enable_memory_saver": args.offload_rollout,
        # distributed
        "host": host,
        "port": port,
        "nccl_port": nccl_port,
        "nnodes": nnodes,
        "node_rank": node_rank,
        "dist_init_addr": dist_init_addr,
        "gpu_id_step": 1,
        "base_gpu_id": base,
        # parallel
        **_server_parallel_args(args, args.genrm_num_gpus_per_engine, engine_config, genrm=True),
        # Pin moe_dense_tp_size for the genRM so it does NOT inherit the global
        # --sglang-moe-dense-tp-size (set to 1 for the MoE actor/rollout). The genRM
        # is a standalone dense model at tp_size>1; inheriting moe_dense_tp_size=1
        # shards its dense layers as TP=1 while it runs tp_size=2 → corrupted weights
        # → garbage judgements (all rewards 0). None = use tp_size (correct default).
        "moe_dense_tp_size": engine_config.get("moe_dense_tp_size", None),
        # # context and response length
        # "max_total_tokens": args.genrm_engine_config['max_total_tokens'],
        # always skip warmup to prevent warmup timeout.
        "skip_server_warmup": False,
        "enable_draft_weights_cpu_backup": (
            inherit_rollout_config and _enable_draft_weights_cpu_backup(args, engine_config)
        ),
        # GenRM receives no actor weight updates to restore its weights after offload.
        "enable_weights_cpu_backup": args.offload_rollout or inherit_rollout_config,
        # The global load format belongs to policy rollout engines. GenRM must
        # load real weights unless its own engine config explicitly overrides it.
        "load_format": "auto",
    }
    # Allow per-genrm SGLang mem_fraction_static via --genrm-engine-config; this overrides
    # the global --sglang-mem-fraction-static below so rollout and genrm can share GPUs.
    if "mem_fraction_static" in engine_config:
        kwargs["mem_fraction_static"] = engine_config["mem_fraction_static"]

    if worker_type == "prefill":
        kwargs["disaggregation_mode"] = "prefill"
        kwargs["load_balance_method"] = "round_robin"
        assert disaggregation_bootstrap_port is not None, (
            "disaggregation_bootstrap_port must be set for prefill worker"
        )
        kwargs["disaggregation_bootstrap_port"] = disaggregation_bootstrap_port
    elif worker_type == "decode":
        kwargs["disaggregation_mode"] = "decode"

    if not inherit_rollout_config:
        kwargs["enable_return_routed_experts"] = False
    elif args.use_rollout_routing_replay:
        kwargs["enable_return_routed_experts"] = True
    if inherit_rollout_config and args.fp16:
        kwargs["dtype"] = "float16"
    external_engine_need_check_fields = [k for k in kwargs.keys() if k not in _EXTERNAL_ENGINE_SKIP_CHECK_FIELDS]

    unused_keys = set(kwargs.keys())
    for name in server_arg_fields:
        if worker_type == "decode" and name == "enable_hierarchical_cache":
            continue
        if inherit_rollout_config and hasattr(args, f"sglang_{name}") and name not in kwargs:
            kwargs[name] = getattr(args, f"sglang_{name}")
        unused_keys.discard(name)

    # A judge with a different architecture cannot consume the policy's model-specific options.
    if inherit_rollout_config:
        policy_adapters = model_launch_adapters(args.hf_checkpoint)
        judge_adapters = model_launch_adapters(hf_model_path)
        for adapter in set(policy_adapters).difference(judge_adapters):
            for name in adapter.MODEL_CONFIG_FIELDS:
                kwargs.pop(name, None)

    # Per-genrm overrides from --genrm-engine-config. Applied after base args
    # and sglang_* defaults so user-supplied keys take highest priority. Keys
    # not recognized by the installed SGLang ServerArgs are dropped with a
    # warning rather than causing a TypeError at ServerArgs(**kwargs).
    for key, value in engine_config.items():
        if key in ("env_vars", "inherit_rollout_config"):
            continue
        if key not in server_arg_fields:
            logger.info(
                f"Warning: --genrm-engine-config key {key!r} is not a ServerArgs field in the "
                f"installed SGLang; dropping."
            )
            continue
        if key not in ("admin_api_key", "api_key") and key in kwargs and kwargs[key] != value:
            logger.info(f"genrm_engine_config: overriding {key}={kwargs[key]} -> {value} (rank={rank})")
        kwargs[key] = value
        unused_keys.discard(key)

    # CUDA IPC cannot cross nodes, and SGLang rejects it on ROCm. Resolve the default
    # after GenRM's own topology and overrides; an explicit None retains SGLang's
    # automatic selection.
    if (
        "mm_feature_transport" in server_arg_fields
        and "mm_feature_transport" not in engine_config
        and kwargs.get("mm_feature_transport") is None
        and kwargs["nnodes"] == 1
        and not device_utils.is_rocm
        and (kwargs.get("device") or ("npu" if device_utils.is_npu_available else "cuda")) == "cuda"
    ):
        kwargs["mm_feature_transport"] = "cuda_ipc"

    if (
        "cuda_graph_backend_prefill" in server_arg_fields
        and kwargs.get("enable_memory_saver")
        and kwargs.get("cuda_graph_backend_prefill") is None
    ):
        # Match policy engines: the default breakable prefill backend is incompatible with memory saver mode.
        kwargs["cuda_graph_backend_prefill"] = "disabled"

    # for compatibility with old args
    if len(unused_keys) > 0:
        logger.info(f"Warning: The following arguments is not supported in the current sglang: {unused_keys}.")
        for key in unused_keys:
            kwargs.pop(key)

    return kwargs, external_engine_need_check_fields


def _compute_server_args(
    args,
    rank,
    dist_init_addr,
    nccl_port,
    host,
    port,
    worker_type: str = "regular",
    disaggregation_bootstrap_port: int | None = None,
    base_gpu_id: int | None = None,
    sglang_overrides: dict | None = None,
    num_gpus_per_engine: int | None = None,
    is_policy_engine: bool = True,
):
    _gpus_per_engine = num_gpus_per_engine or args.rollout_num_gpus_per_engine
    nnodes = max(1, _gpus_per_engine // args.num_gpus_per_node)
    node_rank = rank % nnodes
    if sglang_overrides and "base_gpu_id" in sglang_overrides:
        # This is already a server-local index. Ray may expose devices by UUID,
        # so do not try to parse them as physical integer IDs first.
        base = sglang_overrides["base_gpu_id"]
    else:
        base = base_gpu_id if base_gpu_id is not None else get_base_gpu_id(args, rank)
        base = _to_local_gpu_id(base)

    hf_model_path = args.hf_checkpoint
    server_arg_fields = _server_arg_field_names()
    kwargs = {
        "model_path": hf_model_path if is_s3_uri(hf_model_path) else os.path.normpath(hf_model_path),
        "trust_remote_code": True,
        "random_seed": args.seed + rank,
        # memory
        "enable_memory_saver": args.offload_rollout,
        # distributed
        "host": host,
        "port": port,
        "nccl_port": nccl_port,
        "nnodes": nnodes,
        "node_rank": node_rank,
        "dist_init_addr": dist_init_addr,
        "gpu_id_step": 1,
        "base_gpu_id": base,
        # parallel
        **_server_parallel_args(args, _gpus_per_engine, sglang_overrides or {}),
        # always skip warmup to prevent warmup timeout.
        "skip_server_warmup": True,
        # MTP training syncs draft weights from the actor; otherwise only speculative
        # rollout needs draft weights backup for checkpoints without MTP weights.
        "enable_draft_weights_cpu_backup": _enable_draft_weights_cpu_backup(args, sglang_overrides),
        "enable_metrics": True,
    }

    # LoRA adapter mode: launch the engine with SGLang's runtime LoRA serving so the
    # trained adapter can be pushed each step via load_lora_adapter (see
    # UpdateWeightFromTensor._push_lora_adapter) and selected at generation via lora_path.
    if is_lora_enabled(args) and args.lora_adapter_mode:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = args.lora_rank
        # SGLang matches modules by leaf name; CLI holds canonical Megatron names. Fused
        # projections that SGLang groups differently from HF (GDN in_proj -> in_proj_qkvz)
        # must use the engine flavor, otherwise the module is never wrapped.
        config_path = resolve_s3_model_metadata_to_shm(args.hf_checkpoint, args)
        kwargs["lora_target_modules"] = convert_megatron_to_sglang_target_modules(
            args.lora_target_modules,
            model_type=PretrainedConfig.get_config_dict(config_path)[0]["model_type"],
        )
        # We serve exactly one policy adapter. max_loaded_loras >= max_loras_per_batch is a
        # SGLang startup requirement; 2 leaves room for the unload->reload overlap.
        kwargs["max_loras_per_batch"] = 1
        kwargs["max_loaded_loras"] = 2
        # Mandatory: base is synced once, so it must survive colocate sleep/wake. Without CPU
        # backup, release_memory_occupation drops the GPU pages and base becomes garbage after
        # the first wake (other modes re-push full base every step and never notice).
        kwargs["enable_weights_cpu_backup"] = True

    if worker_type == "prefill":
        kwargs["disaggregation_mode"] = "prefill"
        kwargs["load_balance_method"] = "round_robin"
        assert disaggregation_bootstrap_port is not None, (
            "disaggregation_bootstrap_port must be set for prefill worker"
        )
        kwargs["disaggregation_bootstrap_port"] = disaggregation_bootstrap_port
    elif worker_type == "decode":
        kwargs["disaggregation_mode"] = "decode"

    if args.use_rollout_routing_replay:
        kwargs["enable_return_routed_experts"] = True
    if args.use_rollout_indexer_replay:
        kwargs["enable_return_indexer_topk"] = True
    if args.fp16:
        kwargs["dtype"] = "float16"
    skip_weight_sync = args.qwen_ple_skip_frozen_sync or (
        is_policy_engine and getattr(args, "rollout_load_frozen_ple_from_hf", False)
    )
    if args.offload_rollout and skip_weight_sync:
        # Training-only env overrides are not visible here. Preserve weights
        # whenever skipping is requested so they survive release/resume.
        kwargs["enable_weights_cpu_backup"] = True
    external_engine_need_check_fields = [k for k in kwargs.keys() if k not in _EXTERNAL_ENGINE_SKIP_CHECK_FIELDS]

    unused_keys = set(kwargs.keys())
    for name in server_arg_fields:
        if worker_type == "decode" and name == "enable_hierarchical_cache":
            continue
        if hasattr(args, f"sglang_{name}") and name not in kwargs:
            kwargs[name] = getattr(args, f"sglang_{name}")
        unused_keys.discard(name)

    # Per-engine-group overrides from --sglang-config YAML.
    # Applied after base args so they take highest priority.
    if sglang_overrides:
        for key, value in sglang_overrides.items():
            if key in kwargs and key not in ("admin_api_key", "api_key"):
                logger.info(f"sglang_overrides: overriding {key}={kwargs[key]} -> {value} (rank={rank})")
            kwargs[key] = value
            unused_keys.discard(key)

    if skip_weight_sync and kwargs.get("enable_memory_saver") and not kwargs.get("enable_weights_cpu_backup"):
        raise ValueError("Weight-sync parameter skipping with rollout offload requires enable_weights_cpu_backup")

    # Use CUDA IPC only for engines confined to one node; multi-node engines
    # retain SGLang's auto policy, including CUDA VMM where supported. SGLang
    # rejects CUDA IPC on ROCm, so ROCm engines always keep the auto policy.
    if (
        "mm_feature_transport" in server_arg_fields
        and "mm_feature_transport" not in (sglang_overrides or {})
        and kwargs.get("mm_feature_transport") is None
        and kwargs["nnodes"] == 1
        and not device_utils.is_rocm
        and (kwargs.get("device") or ("npu" if device_utils.is_npu_available else "cuda")) == "cuda"
    ):
        kwargs["mm_feature_transport"] = "cuda_ipc"

    # Repeated policy updates benefit from keeping shared and routed experts
    # separate. Explicit per-engine settings or enforced fusion take precedence.
    if (
        "disable_shared_experts_fusion" in server_arg_fields
        and "disable_shared_experts_fusion" not in (sglang_overrides or {})
        and not kwargs.get("enforce_shared_experts_fusion", False)
    ):
        kwargs["disable_shared_experts_fusion"] = True

    if "custom_weight_loader" in server_arg_fields:
        from relax.backends.sglang.weight_loader import EXPERT_SLICE_LOADER, NATIVE_SYNC_FENCE_LOADER

        # Register alongside user loaders. The sender negotiates this exact
        # capability from server_info before emitting partial native tensors.
        loaders = list(kwargs.get("custom_weight_loader") or [])
        if EXPERT_SLICE_LOADER not in loaders:
            loaders.append(EXPERT_SLICE_LOADER)
        if args.colocate and NATIVE_SYNC_FENCE_LOADER not in loaders:
            loaders.append(NATIVE_SYNC_FENCE_LOADER)
        if args.use_shard_p2p_weight_sync:
            from relax.distributed.checkpoint_service.backends.shard_p2p.common import (
                SHARD_P2P_LOADER,
                shard_p2p_admission_reason,
            )

            quant_cfg = getattr(args, "quantization_config", None)
            sglang_quant = kwargs.get("quantization")
            if isinstance(sglang_quant, dict):
                quant_cfg = sglang_quant
            elif quant_cfg is None and sglang_quant not in (None, "fp8", "compressed-tensors"):
                quant_cfg = sglang_quant
            if (
                shard_p2p_admission_reason(args, quantization_config=quant_cfg) is None
                and SHARD_P2P_LOADER not in loaders
            ):
                loaders.append(SHARD_P2P_LOADER)
        if _delta_sync_requested(args, is_policy_engine, sglang_overrides):
            from relax.backends.sglang.delta_weight_sync.delta_loader import DELTA_LOADER

            if DELTA_LOADER not in loaders:
                loaders.append(DELTA_LOADER)
        kwargs["custom_weight_loader"] = loaders
    if (
        "cuda_graph_backend_prefill" in server_arg_fields
        and kwargs.get("enable_memory_saver")
        and kwargs.get("cuda_graph_backend_prefill") is None
    ):
        # Breakable is SGLang's default prefill backend on CUDA, but it is incompatible with memory saver mode.
        kwargs["cuda_graph_backend_prefill"] = "disabled"

    # for compatibility with old args
    if len(unused_keys) > 0:
        logger.info(f"Warning: The following arguments is not supported in the current sglang: {unused_keys}.")
        for key in unused_keys:
            kwargs.pop(key)

    if is_policy_engine:
        for adapter in model_launch_adapters(args.hf_checkpoint, kwargs["model_path"], hook="configure_policy"):
            adapter.configure_policy(args, kwargs)

    return kwargs, external_engine_need_check_fields


_EXTERNAL_ENGINE_SKIP_CHECK_FIELDS = [
    "model_path",
    "trust_remote_code",
    "random_seed",
    "nccl_port",
    "dist_init_addr",
    "skip_server_warmup",
    "enable_draft_weights_cpu_backup",
    "mem_fraction_static",
]
