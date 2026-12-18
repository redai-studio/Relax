# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import gzip
import json
import os
import shutil
import tempfile
import time
import traceback
from pathlib import Path
from typing import Callable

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
    return _profile_this_rank() and (
        not ranks or torch.distributed.get_rank(group=torch.distributed.group.WORLD) in ranks
    )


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

    def step(self, rollout_id: int):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.step()

        if (
            self._memory_profiler_overall is not None
            and ((s := self.args.memory_snapshot_num_steps) is not None)
            and (rollout_id == s - 1)
        ):
            self._memory_profiler_overall.stop()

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
        return torch.profiler.tensorboard_trace_handler(trace_dir, worker_name=worker_name, use_gzip=True)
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
    profiler.preset_metadata_json("relax", json.dumps(metadata))
    return profiler


class _BaseMemoryProfiler:
    @staticmethod
    def create(args):
        c = {
            "torch": _TorchMemoryProfiler,
            "memray": _MemrayMemoryProfiler,
        }[args.memory_recorder]
        return c(args)

    def __init__(self, args):
        snapshot_dir = args.memory_snapshot_dir
        if snapshot_dir is None:
            snapshot_dir = os.path.join(_get_trace_base_dir(args), "memory_snapshot")
        os.makedirs(snapshot_dir, exist_ok=True)
        rank_tag = _get_rank_tag(_get_trace_ranks())
        self._path_dump = (
            Path(snapshot_dir) / f"memory_snapshot_time{time.time()}_{rank_tag}_{args.memory_snapshot_path}"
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
            logger.info(
                f"Observe OOM, will dump snapshot to {self._path_dump}. ({device=} {alloc=} {device_alloc=} {device_free=}; stacktrace is as follows)"
            )
            traceback.print_stack()
            try:
                device_mod.memory._dump_snapshot(self._path_dump)
            except Exception:
                logger.warning("OOM snapshot failed; will retry on stop", exc_info=True)
                return
            self._dumped = True
            print_memory("when oom")

        if hasattr(torch._C, "_cuda_attach_out_of_memory_observer"):
            torch._C._cuda_attach_out_of_memory_observer(oom_observer)

    def stop(self):
        if not self._active:
            return
        self._active = False
        memory = device_utils.get_torch_device_module().memory
        try:
            if not self._dumped:
                logger.info(f"Dump memory snapshot to: {self._path_dump}")
                memory._dump_snapshot(self._path_dump)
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

        self._tracker = memray.Tracker(
            file_name=self._path_dump,
            native_traces=True,
        )
        self._tracker.__enter__()

    def stop(self):
        logger.info(f"Memray tracker stopped and dump snapshot to: {self._path_dump}")
        self._tracker.__exit__(None, None, None)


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
    tasks = []
    for i, url in enumerate(urls):
        payload = {**base_payload, "profile_prefix": f"engine{i}"}
        tasks.append(post(f"{url}/start_profile", payload, headers=get_engine_admin_headers(args)))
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
    tasks = [post(f"{url}/stop_profile", {}, headers=get_engine_admin_headers(args)) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for url, result in zip(urls, results, strict=False):
        if isinstance(result, BaseException):
            logger.warning(f"Failed to stop profile on {url}: {result}")
        else:
            logger.info(f"Stopped profiling on {url}")
