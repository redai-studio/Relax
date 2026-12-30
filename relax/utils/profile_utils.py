# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import gzip
import inspect
import json
import os
import shutil
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import torch

from relax.utils import device as device_utils
from relax.utils.env import Envs
from relax.utils.http_utils import get_router_worker_urls
from relax.utils.logging_utils import get_logger
from relax.utils.memory_utils import print_memory


logger = get_logger(__name__)


def _profile_this_rank() -> bool:
    """Limit optional profiler capture to the requested global ranks."""
    selected = Envs.RELAX_PROFILE_RANKS
    if not selected:
        return True
    try:
        ranks = {int(value.strip()) for value in selected.split(",") if value.strip()}
    except ValueError as exc:
        raise ValueError("RELAX_PROFILE_RANKS must be a comma-separated list of global ranks") from exc
    if not ranks or any(rank < 0 for rank in ranks):
        raise ValueError("RELAX_PROFILE_RANKS must contain non-negative global ranks")
    if not torch.distributed.is_initialized():
        raise RuntimeError("RELAX_PROFILE_RANKS requires an initialized distributed process group")
    return torch.distributed.get_rank(group=torch.distributed.group.WORLD) in ranks


def _get_trace_ranks() -> dict[str, int]:
    """Read process-group coordinates locally, once when creating the
    capture."""
    dist = torch.distributed
    if not dist.is_initialized():
        return {}
    ranks = {"global": dist.get_rank(group=dist.group.WORLD)}
    try:
        from megatron.core import mpu
    except ImportError:
        return ranks
    if mpu.model_parallel_is_initialized():
        ranks.update(
            dp=mpu.get_data_parallel_rank(with_context_parallel=True),
            tp=mpu.get_tensor_model_parallel_rank(),
            pp=mpu.get_pipeline_model_parallel_rank(),
        )
        if mpu.get_context_parallel_group(check_initialized=False) is not None:
            ranks["cp"] = mpu.get_context_parallel_rank()
        if mpu.get_expert_model_parallel_group(check_initialized=False) is not None:
            ranks["ep"] = mpu.get_expert_model_parallel_rank()
    return ranks


def _get_rank_tag(ranks: dict[str, int]) -> str:
    if "global" not in ranks:
        return f"pid{os.getpid()}"
    tag = f"rank{ranks['global']}"
    if "dp" in ranks:
        tag += f"_dp{ranks['dp']}_tp{ranks['tp']}_pp{ranks['pp']}"
    return tag


def _should_profile_train_rank(args) -> bool:
    ranks = getattr(args, "profile_ranks", None)
    # MindSpeed registers --profile-ranks with default [-1], documented as
    # "-1 means to profile all ranks"; honor that sentinel here.
    if not ranks or -1 in ranks:
        return _profile_this_rank()
    return _profile_this_rank() and torch.distributed.get_rank(group=torch.distributed.group.WORLD) in ranks


def start_train_memory_profiler(args):
    """Start process-wide recording only for selected training ranks."""
    if not (
        args.record_memory_history and "train_overall" in args.profile_target and _should_profile_train_rank(args)
    ):
        return None
    recorder = _BaseMemoryProfiler.create(args)
    recorder.start()
    logger.info(f"Memory profiler for overall training is enabled, dump dir: {args.memory_snapshot_dir}")
    return recorder


class TrainProfiler:
    def __init__(self, args):
        self.args = args
        self._torch_profiler_overall = None

        if args.use_pytorch_profiler and ("train_overall" in args.profile_target) and _should_profile_train_rank(args):
            self._torch_profiler_overall = _create_torch_profiler(args, name="train_overall")
            logger.info(f"PyTorch profiler for overall training is enabled, dump dir: {_get_train_trace_dir(args)}")

        self._memory_profiler_overall = start_train_memory_profiler(args)

    def on_init_end(self):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.start()

    def is_collecting(self) -> bool:
        profiler = self._torch_profiler_overall
        return self._memory_profiler_overall is not None or (
            profiler is not None and profiler.current_action != torch.profiler.ProfilerAction.NONE
        )

    def step(self, rollout_id: int):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.step()

        if (
            self._memory_profiler_overall is not None
            and ((s := self.args.memory_snapshot_num_steps) is not None)
            and (rollout_id == s - 1)
        ):
            # Tag the dump with the rollout step so training and SGLang-engine
            # dumps of the same step group together on disk.
            self._memory_profiler_overall.set_step(rollout_id)
            self._memory_profiler_overall.stop()
            self._memory_profiler_overall = None

    def iterate_train_actor(self, iterator):
        return _profile_simple_loop(iterator, self.args, name="train_actor")

    def iterate_train_log_probs(self, iterator):
        return _profile_simple_loop(iterator, self.args, name="train_log_probs")


def _profile_simple_loop(iterator, args, name):
    if not (args.use_pytorch_profiler and (name in args.profile_target) and _should_profile_train_rank(args)):
        yield from iterator
        return

    torch_profiler = _create_torch_profiler(args, name=name)
    torch_profiler.start()
    for item in iterator:
        yield item
        torch_profiler.step()


def _get_trace_base_dir(args):
    """Return the default base directory shared by the profilers.

    Uses ``./traces/<tb_experiment_name>`` as the default location. Falls back
    to ``./traces/<timestamp>`` when ``--tb-experiment-name`` is not set.
    """
    task_name = args.tb_experiment_name
    if task_name is None:
        from datetime import datetime

        task_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("traces", task_name)


def _get_train_trace_dir(args):
    """Return the output directory for training profiler traces.

    Uses ``./traces/<tb_experiment_name>/train_trace`` as the default location.
    An explicit --profile-output-dir is the final directory for the gzip files.
    """
    if args.profile_output_dir:
        return args.profile_output_dir
    return os.path.join(_get_trace_base_dir(args), "train_trace")


def _create_train_trace_handler(trace_dir: str, worker_name: str) -> Callable[[torch.profiler.profile], None]:
    compression = Envs.RELAX_PROFILE_GZIP_LEVEL
    if compression is None:
        handler = torch.profiler.tensorboard_trace_handler
        try:
            params = inspect.signature(handler).parameters
        except (TypeError, ValueError):
            params = {}
        kwargs = {"worker_name": worker_name}
        if not params or "use_gzip" in params:
            kwargs["use_gzip"] = True
        return handler(trace_dir, **kwargs)
    level = int(compression)
    if not 0 <= level <= 9:
        raise ValueError("RELAX_PROFILE_GZIP_LEVEL must be an integer from 0 through 9")

    def export_trace(profiler: torch.profiler.profile) -> None:
        directory = Path(trace_dir)
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / f"{worker_name}.{time.time_ns()}.pt.trace.json.gz"
        partial = output.with_suffix(output.suffix + ".partial")
        descriptor, local_name = tempfile.mkstemp(prefix=f"relax-{worker_name}-", suffix=".json")
        os.close(descriptor)
        local = Path(local_name)
        # Long Python stacks can produce tens of GB of JSON. Keep serialization
        # on local disk and allow fast compression without dropping stack data.
        # Retain incomplete files on errors for diagnosis; publish only on success.
        logger.info("Exporting training trace to %s, then %s (gzip level %s)", local, output, level)
        profiler.export_chrome_trace(str(local))
        with local.open("rb") as source, gzip.open(partial, "wb", compresslevel=level) as destination:
            shutil.copyfileobj(source, destination, length=2 * 1024 * 1024)
        partial.replace(output)
        local.unlink()
        logger.info("Training trace export completed: %s", output)

    return export_trace


def _create_torch_profiler(args, name):
    trace_dir = _get_train_trace_dir(args)
    ranks = _get_trace_ranks()
    worker_name = f"{name}_{_get_rank_tag(ranks)}"
    if args.profile_with_stack:
        # Preload the CUPTI monitor to avoid corrupt call stacks (redai-studio/Relax#697).
        # TODO: Remove after upgrading to PyTorch 2.14.0 or newer (pytorch/pytorch#186359).
        with torch.profiler.record_function("relax_profiler_warmup"):
            pass
    profiler = torch.profiler.profile(
        schedule=torch.profiler.schedule(
            # TODO the train_actor and train_log_probs ones may need to have different args to control step
            wait=max(args.profile_step_start - 1, 0),
            warmup=1 if args.profile_step_start > 0 else 0,
            active=args.profile_step_end - args.profile_step_start + 1,  # end is inclusive
            repeat=1,
        ),
        on_trace_ready=_create_train_trace_handler(trace_dir, worker_name),
        record_shapes=True,
        with_stack=args.profile_with_stack,
        # Kineto exports operator Call stack fields only in verbose mode.
        experimental_config=torch._C._profiler._ExperimentalConfig(verbose=args.profile_with_stack),
        profile_memory=args.profile_with_memory,
        with_flops=args.profile_with_flops,
    )
    metadata = {
        "schema_version": 1,
        "target": name,
        "ranks": ranks,
        "world_size": torch.distributed.get_world_size(group=torch.distributed.group.WORLD)
        if torch.distributed.is_initialized()
        else None,
        "dp_with_context_parallel": True,
        "window": {"start": args.profile_step_start, "end": args.profile_step_end},
        "options": {
            "record_shapes": True,
            "with_stack": args.profile_with_stack,
            "profile_memory": args.profile_with_memory,
            "with_flops": args.profile_with_flops,
        },
    }
    metadata_json = json.dumps(metadata)
    if hasattr(profiler, "preset_metadata_json"):
        profiler.preset_metadata_json("relax", metadata_json)
    else:
        profiler.add_metadata_json("relax", metadata_json)
    return profiler


def resolve_memory_snapshot_dir(args) -> str:
    """Resolve the dump directory shared by the training and SGLang engine
    recorders.

    Uses ``--memory-snapshot-dir`` when set, otherwise
    ``traces/<tb_experiment_name>/memory_snapshot``.
    """
    snapshot_dir = getattr(args, "memory_snapshot_dir", None)
    if snapshot_dir is None:
        snapshot_dir = os.path.join(_get_trace_base_dir(args), "memory_snapshot")
    return snapshot_dir


class _BaseMemoryProfiler:
    @staticmethod
    def create(args):
        c = {
            "torch": _TorchMemoryProfiler,
            "memray": _MemrayMemoryProfiler,
        }[args.memory_recorder]
        return c(args)

    def __init__(self, args):
        self._snapshot_dir = resolve_memory_snapshot_dir(args)
        os.makedirs(self._snapshot_dir, exist_ok=True)
        self._rank_tag = _get_rank_tag(_get_trace_ranks())
        self._suffix = args.memory_snapshot_path
        # Rollout step most recently reported by the profiler; dumps are named
        # with it so training and SGLang-engine dumps of the same step group
        # together on disk.
        self._step = None

    def set_step(self, step: int) -> None:
        """Track the current rollout step so dumps can be grouped per step."""
        self._step = step

    def _dump_path(self) -> Path:
        step_tag = f"step{self._step}_" if self._step is not None else ""
        return (
            Path(self._snapshot_dir) / f"memory_snapshot_{step_tag}time{time.time()}_{self._rank_tag}_{self._suffix}"
        )

    def start(self):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError

    def close(self):
        """Release an unfinished recording without requesting a snapshot."""
        self.stop()


class _TorchMemoryProfiler(_BaseMemoryProfiler):
    def start(self):
        self._active = False
        self._dumped = False
        logger.info("Attach OOM dump memory history.")

        # Memory snapshot APIs are currently CUDA-specific.
        # On non-CUDA backends, log a warning and skip.
        device_mod = device_utils.get_torch_device_module()
        if not hasattr(device_mod, "memory"):
            logger.warning(
                f"Memory snapshot profiling is not supported on {device_utils.get_device_name()} backend, skipping."
            )
            return

        device_mod.memory._record_memory_history(
            max_entries=1000000,
            # record stack information for the trace events
            # trace_alloc_record_context=True,
            stacks="all",
        )

        self._active = True

        def oom_observer(device, alloc, device_alloc, device_free):
            # CUDA keeps observers registered after this recording ends.
            if not self._active or self._dumped:
                return
            path = self._dump_path()
            logger.info(
                f"Observe OOM, will dump snapshot to {path}. ({device=} {alloc=} {device_alloc=} {device_free=}; stacktrace is as follows)"
            )
            traceback.print_stack()
            try:
                device_mod.memory._dump_snapshot(path)
            except Exception:
                logger.warning("OOM snapshot failed; will retry on stop", exc_info=True)
                return
            self._dumped = True
            print_memory("when oom")

        # The attach call initializes the CUDA runtime and raises on hosts without a usable
        # CUDA device (CPU CI, CPU-only nodes running a CUDA-built torch), and it only
        # serves the CUDA allocator: attach only when the active device backend really
        # is torch.cuda and CUDA is usable. Other backends (NPU) have no C-level OOM
        # observer and rely on the crash-path dump instead.
        if (
            device_mod is torch.cuda
            and torch.cuda.is_available()
            and hasattr(torch._C, "_cuda_attach_out_of_memory_observer")
        ):
            torch._C._cuda_attach_out_of_memory_observer(oom_observer)

    def stop(self):
        if not self._active:
            return
        self._active = False
        memory = device_utils.get_torch_device_module().memory
        try:
            if not self._dumped:
                path = self._dump_path()
                logger.info(f"Dump memory snapshot to: {path}")
                memory._dump_snapshot(path)
        finally:
            memory._record_memory_history(enabled=None)

    def close(self):
        if self._active:
            self._active = False
            device_utils.get_torch_device_module().memory._record_memory_history(enabled=None)


class _MemrayMemoryProfiler(_BaseMemoryProfiler):
    def __init__(self, args):
        super().__init__(args)
        assert args.memory_snapshot_num_steps is not None, "In memray, must provide --memory-snapshot-num-steps"

    def start(self):
        logger.info("Memray tracker started.")
        import memray

        # The tracker file is opened before the step is known; stop() renames
        # it with the step tag so dumps still group by rollout step.
        self._tracker_path = self._dump_path()
        self._tracker = memray.Tracker(
            file_name=self._tracker_path,
            native_traces=True,
        )
        self._tracker.__enter__()

    def stop(self):
        self._tracker.__exit__(None, None, None)
        logger.info(f"Memray tracker stopped and dump snapshot to: {self._tracker_path}")
        if self._step is not None:
            renamed = self._dump_path()
            os.replace(self._tracker_path, renamed)
            logger.info(f"Renamed memray dump snapshot to: {renamed}")


# ---------------------------------------------------------------------------
# SGLang profiling orchestration
#
# These helpers coordinate profiling across all SGLang engines by discovering
# worker URLs from the router and issuing HTTP start/stop requests.
# ---------------------------------------------------------------------------


def _get_sglang_trace_dir(args) -> str:
    """Return the base output directory for SGLang profiler traces.

    Uses the user-specified ``--sglang-profile-output-dir`` if set, otherwise
    falls back to ``./traces/<tb_experiment_name>/sglang_trace``.
    """
    base_dir = args.sglang_profile_output_dir
    if base_dir is None:
        base_dir = os.path.join(_get_trace_base_dir(args), "sglang_trace")
    return base_dir


def _should_profile_sglang(args, rollout_id: int) -> bool:
    """Determine whether SGLang profiling should be active for the given
    rollout step.

    Resolution order:
    1. ``--sglang-profile`` must be enabled (master switch).
    2. ``--sglang-profile-steps`` (explicit list) takes precedence if set.
    3. ``--sglang-profile-step-start`` / ``--sglang-profile-step-end`` (range)
       is checked next.  Both bounds are *inclusive* and use absolute rollout IDs.
    4. If neither is set, every step is profiled.
    """
    if not args.sglang_profile:
        return False

    profile_steps = args.sglang_profile_steps
    if profile_steps is not None:
        return rollout_id in profile_steps

    step_start = args.sglang_profile_step_start
    step_end = args.sglang_profile_step_end
    if step_start is not None or step_end is not None:
        lo = step_start if step_start is not None else 0
        hi = step_end if step_end is not None else float("inf")
        return lo <= rollout_id <= hi

    # No filter specified — profile every step.
    return True


# Worker discovery and the dump fan-out run in the rollout's `finally` block;
# the shared HTTP client has no timeout, so this budget is the only thing
# keeping a wedged engine or router from hanging teardown. Generous on
# purpose: the route itself waits (bounded) for the schedulers' pickles.
_SGLANG_DUMP_TIMEOUT_S = 180.0
# Credential resolution runs on a worker thread (the shared-key lookup can
# block on `ray.get`, and the Turbo path reads a key file); it keeps its own
# fixed budget instead of sharing the fan-out one above, which tests shrink.
_SGLANG_KEY_RESOLVE_TIMEOUT_S = 60.0


async def _get_sglang_worker_urls(args) -> list[str]:
    """Discover SGLang worker URLs from the router."""
    return await get_router_worker_urls(f"http://{args.sglang_router_ip}:{args.sglang_router_port}")


async def start_sglang_profile(args, rollout_id: int) -> None:
    """Start torch profiling on all SGLang engines if ``--sglang-profile`` is
    enabled.

    Profile traces are organized as::

        traces/<tb_experiment_name>/sglang_trace/rollout_<rollout_id>/<trace files>

    When ``--sglang-profile-output-dir`` is explicitly set, that path is used
    as the base instead.
    """
    if not _should_profile_sglang(args, rollout_id):
        return

    from relax.backends.sglang.admin_auth import get_engine_admin_headers
    from relax.utils.http_utils import post

    # Build per-step output directory:  <base>/rollout_<id>
    base_dir = _get_sglang_trace_dir(args)
    step_dir = os.path.join(base_dir, f"rollout_{rollout_id}")
    os.makedirs(step_dir, exist_ok=True)

    num_steps = args.sglang_profile_num_steps
    if num_steps is not None and num_steps < 0:
        num_steps = None

    urls = await _get_sglang_worker_urls(args)
    base_payload = {
        "output_dir": step_dir,
        "num_steps": num_steps,
        "activities": args.sglang_profile_activities,
        "profile_by_stage": args.sglang_profile_by_stage,
        "with_stack": args.sglang_profile_with_stack,
        "record_shapes": args.sglang_profile_record_shapes,
    }

    logger.info(
        f"Starting SGLang profiling on {len(urls)} engines for rollout step {rollout_id}, "
        f"output_dir={step_dir}, num_steps={num_steps}"
    )
    headers = get_engine_admin_headers(args)
    tasks = []
    for i, url in enumerate(urls):
        payload = {**base_payload, "profile_prefix": f"engine{i}"}
        tasks.append(post(f"{url}/start_profile", payload, headers=headers))
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for url, result in zip(urls, results, strict=False):
        if isinstance(result, BaseException):
            logger.warning(f"Failed to start profile on {url}: {result}")
        else:
            logger.info(f"Started profiling on {url}")


async def stop_sglang_profile(args, rollout_id: int) -> None:
    """Stop torch profiling on all SGLang engines if ``--sglang-profile`` is
    enabled."""
    if not _should_profile_sglang(args, rollout_id):
        return

    # If num_steps was set, SGLang auto-stops — skip explicit stop.
    if args.sglang_profile_num_steps > 0:
        return

    from relax.backends.sglang.admin_auth import get_engine_admin_headers
    from relax.utils.http_utils import post

    urls = await _get_sglang_worker_urls(args)
    logger.info(f"Stopping SGLang profiling on {len(urls)} engines for rollout step {rollout_id}")
    headers = get_engine_admin_headers(args)
    tasks = [post(f"{url}/stop_profile", {}, headers=headers) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for url, result in zip(urls, results, strict=False):
        if isinstance(result, BaseException):
            logger.warning(f"Failed to stop profile on {url}: {result}")
        else:
            logger.info(f"Stopped profiling on {url}")


def should_dump_sglang_memory_snapshot(args, rollout_id: int) -> bool:
    """Whether the SGLang engines should dump their memory snapshots now.

    Mirrors the training-side ``TrainProfiler`` step condition: dump
    once rollout ``num_steps - 1`` completes while ``--record-memory-history``
    is on.
    """
    if not getattr(args, "record_memory_history", False):
        return False
    num_steps = getattr(args, "memory_snapshot_num_steps", None)
    return num_steps is not None and rollout_id == num_steps - 1


async def dump_sglang_memory_snapshots(args, rollout_id: int) -> None:
    """Request a memory snapshot dump on every SGLang engine.

    Fans the request out through the router (the only channel guaranteed to
    reach engines on every node) to the ``POST /relax_dump_memory_snapshot``
    route; each engine's scheduler pollers then dump their accumulated
    allocator history once and stop recording — matching the training side's
    ``--memory-snapshot-num-steps`` semantics. Never raises: a failed
    diagnostic dump must not fail the rollout step, and never hangs either: the
    shared HTTP client has no timeout, this runs in the rollout's ``finally``
    block, and a wedged engine or router must not block teardown beyond the
    budgets below. Those budgets also cover resolving the admin credentials —
    the shared-key lookup can block on ``ray.get`` and the Turbo path reads a
    key file — so a broken credential degrades to a logged no-op instead of
    failing the rollout or hanging the event loop.
    """
    if not should_dump_sglang_memory_snapshot(args, rollout_id):
        return

    from relax.backends.sglang.admin_auth import get_engine_admin_headers
    from relax.utils.http_utils import post

    # The route carries sglang's ADMIN_OPTIONAL level (like /start_profile), so
    # the driver must present the admin key the engines were launched with.
    try:
        headers = await asyncio.wait_for(
            asyncio.to_thread(get_engine_admin_headers, args), timeout=_SGLANG_KEY_RESOLVE_TIMEOUT_S
        )
    except asyncio.TimeoutError:
        logger.warning(
            f"Timed out after {_SGLANG_KEY_RESOLVE_TIMEOUT_S}s resolving the engine admin key for the memory snapshot dump"
        )
        return
    except Exception:
        logger.warning("Failed to resolve the engine admin key for the memory snapshot dump", exc_info=True)
        return
    try:
        urls = await asyncio.wait_for(_get_sglang_worker_urls(args), timeout=_SGLANG_DUMP_TIMEOUT_S)
    except asyncio.TimeoutError:
        logger.warning(
            f"Timed out after {_SGLANG_DUMP_TIMEOUT_S}s discovering SGLang workers for memory snapshot dump"
        )
        return
    except Exception:
        logger.warning("Failed to discover SGLang workers for memory snapshot dump", exc_info=True)
        return
    logger.info(f"Requesting SGLang memory snapshots on {len(urls)} engines for rollout step {rollout_id}")
    # The engines tag their dump files with the rollout id so the training and
    # inference dumps of one step group together on disk. The route itself
    # waits (bounded) for the schedulers' pickles to land before responding.
    headers_by_url = await _sglang_dump_headers_by_url(args, urls, headers)
    tasks = [
        post(f"{url}/relax_dump_memory_snapshot?rollout_id={rollout_id}", {}, headers=headers_by_url[url])
        for url in urls
    ]
    try:
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=_SGLANG_DUMP_TIMEOUT_S
        )
    except asyncio.TimeoutError:
        logger.warning(
            f"Timed out after {_SGLANG_DUMP_TIMEOUT_S}s requesting SGLang memory snapshots; some may be missing"
        )
        return
    for url, result in zip(urls, results, strict=False):
        if isinstance(result, BaseException):
            logger.warning(f"Failed to request memory snapshot on {url}: {result}")
        elif isinstance(result, dict) and result.get("success") is False:
            # The route held its response for the scheduler pickles but some
            # could not land (disk full, read-only dir): say so instead of
            # logging an unqualified success the driver would silently drop.
            logger.warning(
                f"Memory snapshot dump on {url} reported {result.get('failed', '?')} failed scheduler dump(s)"
            )
        else:
            logger.info(f"Requested memory snapshot dump on {url}")


async def _sglang_dump_headers_by_url(
    args, urls: list[str], default_headers: dict[str, str] | None
) -> dict[str, dict[str, str] | None]:
    """Per-engine admin headers for the dump fan-out.

    Without ``RELAX_HICACHE_ADMIN_KEY_FILE`` every engine takes the rollout
    admin key. With it (versioned HiCache PD), prefill engines authenticate
    with their own key — sending the rollout key there would 401 the dump and
    leave their recording on — so confirm each worker's role through the router
    first, exactly like the runtime's abort path. A failed role confirmation is
    no reason to skip the dump: fall back to the rollout key everywhere and let
    the per-engine results report the 401s.
    """
    if not os.environ.get("RELAX_HICACHE_ADMIN_KEY_FILE"):
        return {url: default_headers for url in urls}
    try:
        return await asyncio.wait_for(
            _hicache_aware_dump_headers(args, urls, default_headers), timeout=_SGLANG_DUMP_TIMEOUT_S
        )
    except Exception:
        logger.warning(
            "Failed to confirm worker roles for the HiCache-aware memory snapshot dump; using the rollout admin key everywhere",
            exc_info=True,
        )
        return {url: default_headers for url in urls}


async def _hicache_aware_dump_headers(
    args, urls: list[str], default_headers: dict[str, str] | None
) -> dict[str, dict[str, str] | None]:
    from relax.utils.http_utils import get, router_worker_base_urls

    response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/workers")
    workers = response.get("workers") if isinstance(response, dict) else None
    if not isinstance(workers, list):
        raise RuntimeError("router /workers response without worker roles")
    roles: dict[str, str] = {}
    for worker in workers:
        if not isinstance(worker, dict) or not isinstance(worker.get("url"), str):
            raise RuntimeError("invalid worker identity for the memory snapshot dump")
        worker_type = worker.get("worker_type") or ""
        for base_url in router_worker_base_urls([worker["url"]]):
            if roles.setdefault(base_url, worker_type) != worker_type:
                # An engine identity split across roles is a router-level
                # anomaly (the same base URL cannot be both prefill and
                # decode): fail the confirmation rather than silently keying
                # half the engines with the wrong admin credential.
                raise RuntimeError("conflicting worker roles for the memory snapshot dump")
    if any(url not in roles for url in urls):
        raise RuntimeError("unknown worker for the memory snapshot dump")
    prefill_urls = {url for url in urls if roles[url] == "prefill"}
    if not prefill_urls:
        return {url: default_headers for url in urls}
    from relax.backends.sglang.admin_auth import admin_request_headers
    from relax.backends.sglang.hicache_weight_namespace import load_hicache_admin_key

    # The key file read stays off the event loop, like the rollout key above.
    prefill_headers = admin_request_headers(await asyncio.to_thread(load_hicache_admin_key))
    return {url: (prefill_headers if url in prefill_urls else default_headers) for url in urls}
