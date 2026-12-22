# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""On-demand Nsight Systems capture for SFT and GRPO actors."""

import re
import threading
import time
from pathlib import Path
from typing import Any

from .state import control_directory


RANGE = "relax.sft.capture"


def validate_ranks(ranks: Any) -> tuple[int, ...]:
    if (
        not isinstance(ranks, list)
        or not ranks
        or any(type(i) is not int or i < 0 for i in ranks)
        or len(set(ranks)) != len(ranks)
    ):
        raise ValueError("nsys_ranks requires a nonempty list of distinct nonnegative actor ranks")
    return tuple(ranks)


def launch_options(args: Any, world_size: int, env: dict) -> dict[int, dict]:
    settings = getattr(args, "sft_updates", None) or {}
    if "nsys_ranks" in settings:
        if not settings.get("runtime_profiling"):
            raise ValueError("sft_updates.nsys_ranks requires runtime_profiling")
        ranks = validate_ranks(settings["nsys_ranks"])
        directory = control_directory(args)
    else:
        config = getattr(args, "_hot_tune", None)
        if not config or not config.nsys_ranks:
            return {}
        ranks = config.nsys_ranks
        directory = config.actor_directory
    if max(ranks) >= world_size:
        raise ValueError(f"nsys_ranks must be smaller than actor world size {world_size}")
    if getattr(args, "use_pytorch_profiler", False):
        raise ValueError("Nsight Systems and PyTorch CUDA profiling cannot share CUPTI")
    output = directory / "profiles" / "nsys"
    # Ray builds the worker command from these arguments without shell quoting.
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", str(output)):
        raise ValueError("Use a simple shared directory for Nsight Systems reports")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    return {
        rank: {
            "runtime_env": {
                "env_vars": {**env, "NSYS_NVTX_PROFILER_REGISTER_ONLY": "0"},
                "_nsight": {
                    "o": str(output / f"rank-{rank}-%p"),
                    "trace": "cuda,nvtx",
                    "sample": "none",
                    "cpuctxsw": "none",
                    "capture-range": "nvtx",
                    "nvtx-capture": RANGE,
                    "capture-range-end": "repeat:async",
                    "kill": "none",
                },
            }
        }
        for rank in ranks
    }


def report_available(path: Path) -> bool:
    # Nsight Systems 2026.4 creates an empty report before exporting the frames.
    trailer = b"U3w[END]"
    try:
        with path.open("rb") as stream:
            if not stream.read(32).startswith(b"NVIDIA Tegra Profiler Report"):
                return False
            stream.seek(-len(trailer), 2)
            return stream.read() == trailer
    except OSError:
        return False


def valid_options(options: dict) -> bool:
    operator = options.get("operator")
    seconds = options.get("max_seconds", 5)
    calls = options.get("calls", 1)
    return (
        not options.keys() - {"operator", "phase", "calls", "max_seconds"}
        and type(seconds) in (float, int)
        and 0 < seconds <= 60
        and type(calls) is int
        and 1 <= calls <= 10000
        and options.get("phase", "both") in ("both", "forward", "backward")
        and (
            (operator is None and not options.keys() & {"operator", "phase", "calls"})
            or (
                isinstance(operator, str)
                and bool(re.fullmatch(r"[A-Za-z0-9_]{1,100}(\.[A-Za-z0-9_]{1,100}){2}", operator))
            )
        )
    )


class NsysCapture:
    """One continuous NVTX range, ending at the last requested call, timeout or
    step end."""

    def __init__(self, options: dict, report: Path) -> None:
        self.options = options
        self.report = report
        self.calls = 0
        self.armed = False
        self.reason = None
        self.timer = None
        self.lock = threading.Lock()
        self.mode = None

    def start(self) -> None:
        if "operator" not in self.options:
            self.begin()
            return
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        capture = self
        target = self.options["operator"]
        phase = self.options.get("phase", "both")

        class Match(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if not capture.armed or capture.reason is not None or str(func) != target:
                    return func(*args, **(kwargs or {}))
                backward = torch._C._current_autograd_node() is not None
                if phase != "both" and backward != (phase == "backward"):
                    return func(*args, **(kwargs or {}))
                if not capture.calls:
                    capture.begin()
                capture.calls += 1
                with torch.cuda.nvtx.range(f"{target} #{capture.calls}"):
                    result = func(*args, **(kwargs or {}))
                if capture.calls >= capture.options.get("calls", 1) and capture.reason is None:
                    # Closing the NVTX range at host dispatch can drop the last queued kernels.
                    # Drain only the profiled stream, once per explicit operator capture.
                    if torch.cuda.is_initialized():
                        torch.cuda.current_stream().synchronize()
                    capture.stop("calls")
                return result

        self.mode = Match()
        self.mode.__enter__()

    def begin(self) -> None:
        from torch.cuda import nvtx

        self.handle = nvtx.range_start(RANGE)
        if not self.handle:
            self.reason = "unavailable"
            return
        self.started = time.monotonic()
        self.timer = threading.Timer(self.options.get("max_seconds", 5), self.stop, ("timeout",))
        self.timer.daemon = True
        self.timer.start()

    def stop(self, reason: str) -> None:
        from torch.cuda import nvtx

        with self.lock:
            if self.reason is None and self.timer is not None:
                self.reason = reason
                self.timer.cancel()
                self.elapsed = time.monotonic() - self.started
                nvtx.range_end(self.handle)

    def finish(self) -> dict:
        if self.mode is not None:
            self.mode.__exit__(None, None, None)
        self.stop("step_end")
        if self.reason == "unavailable":
            raise RuntimeError("No active Nsight Systems NVTX collector")
        if self.reason is None:
            raise RuntimeError(f"No matching operator in training step: {self.options['operator']}")
        return dict(report=str(self.report), calls=self.calls, seconds=self.elapsed, stopped_by=self.reason)
