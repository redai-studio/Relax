# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import re
import time
from contextlib import contextmanager
from functools import partial
from typing import Any

from relax.hot_tune.megatron.nsys import NsysCapture, valid_options
from relax.hot_tune.state import publish_json, request_file
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class ProfileConflict(ValueError):
    """A rank cannot run two collectors."""


def profile_specs(profiles: list[dict], capabilities: dict) -> list[dict]:
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("Expected a nonempty list of profiles")
    attached = capabilities.get("nsys_ranks", [])
    world_size = capabilities["world_size"]
    selected = set()
    specs = []
    for spec in profiles:
        if not isinstance(spec, dict) or spec.keys() - {"profiler", "ranks", "options", "output_subdir"}:
            raise ValueError("Invalid profile fields")
        profiler = spec.get("profiler")
        options = spec.get("options", {})
        ranks = spec.get("ranks")
        output = spec.get("output_subdir", profiler)
        if (
            profiler not in capabilities["profilers"]
            or not isinstance(output, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", output)
            or not isinstance(options, dict)
        ):
            raise ValueError("Invalid profiler, output subdirectory or options")
        if ranks is not None and (
            not isinstance(ranks, list)
            or not ranks
            or any(type(rank) is not int or not 0 <= rank < world_size for rank in ranks)
            or len(set(ranks)) != len(ranks)
        ):
            raise ValueError("ranks must contain distinct training ranks")
        if profiler == "nsys":
            ranks = ranks or attached
            if not ranks or not set(ranks) <= set(attached) or output != "nsys" or not valid_options(options):
                raise ValueError("Invalid Nsight options or rank without a preloaded collector")
        else:
            allowed = (
                {"record_shapes", "with_stack", "profile_memory", "with_flops"} if profiler == "torch" else {"modules"}
            )
            if set(options) - allowed or any(type(value) is not bool for value in options.values()):
                raise ValueError("Invalid profiler options")
            if profiler == "torch" and attached and (ranks is None or set(ranks).intersection(attached)):
                raise ProfileConflict("PyTorch CUDA profiling conflicts with preloaded Nsight Systems on this rank")
        targets = range(world_size) if ranks is None else ranks
        if selected.intersection(targets):
            raise ProfileConflict("Each training rank can run only one profiler per step")
        selected.update(targets)
        specs.append(dict(profiler=profiler, ranks=ranks, options=options, output_subdir=output))
    return specs


class TrainingProfile:
    """Execute a bounded capture using the SFT session's rank agreement."""

    def __init__(
        self, session: Any, end_step: int, capabilities: list[str], nsys_ranks: list[int] | None = None
    ) -> None:
        # The HTTP control plane imports profile_specs without a training runtime.
        from relax.hot_tune.megatron.session import run_on_leader

        self._on_leader = partial(run_on_leader, session.group)
        self.nsys_index = 0
        self.session = session
        self.end_step = end_step
        self.directory = session.directory / "profiles"
        self.active: dict[str, Any] | None = None
        self.seen: str | None = None
        self.handle = None
        self.local: dict | None = None
        self.capabilities = {"profilers": capabilities, "world_size": session.world_size}
        if nsys_ranks:
            self.capabilities.update(profilers=[*capabilities, "nsys"], nsys_ranks=nsys_ranks)

        def initialize() -> None:
            self.directory.mkdir(mode=0o700, exist_ok=True)
            publish_json(self.directory / "capabilities.json", self.capabilities)

        self._on_leader(initialize)

    def prepare(self, command: dict | None, step: int) -> None:
        if command is None:
            return
        if command.get("cancel"):
            if self.active is not None:
                self.finish("cancelled")
            elif command["id"] != self.seen:
                self.seen = command["id"]
                self.write({**command, "phase": "cancelled", "steps": []})
            return
        if command["id"] == self.seen:
            return
        self.seen = command["id"]
        start = command.get("start_step", step)
        self.active = {**command, "phase": "queued", "start_step": start, "steps": []}
        if start < step or start + command["num_steps"] > self.end_step:
            self.finish("failed", error="Capture window is outside the remaining training steps")

    def write(self, receipt: dict) -> None:
        if "segment_step" not in receipt:
            self._on_leader(partial(self._publish, receipt))

    def _publish(self, receipt: dict) -> None:
        publish_json(request_file(self.directory, receipt["id"], "receipt"), receipt)

    def fail_local(self, error: str) -> None:
        """Training failure and teardown may reach only one rank."""
        active, self.active = self.active, None
        if active is not None and self.session.rank == 0 and "segment_step" not in active:
            self._publish(dict(active, phase="failed", error=error))

    def finish(self, phase: str, **fields: Any) -> None:
        active, self.active = self.active, None
        active.update(fields, phase=phase)
        self.write(active)

    @contextmanager
    def capture(self, step: int):
        reset = self.session.resident_reset
        if reset is not None and reset.active:
            # Replay shares one outer training step. Leave live requests for the live batch.
            step = reset.index
            replay = reset.receipt.get("profile")
            if replay is None or step != replay["segment_step"]:
                yield False
                return
            self.active = replay
        if self.active is not None and self.session.trial is not None and step >= self.active["start_step"]:
            self.finish("failed", error="Cannot profile during an operator performance trial")
        attempted = self.active is not None and step >= self.active["start_step"]
        running = self.start(step)
        try:
            if isinstance(self.handle, NsysCapture):
                # Exclude rank agreement operations from matching ATen calls.
                self.handle.armed = True
            yield attempted
        except BaseException:
            # Other ranks may be blocked in training collectives. Never rendezvous here.
            if running:
                try:
                    self._stop_local(step, export=False)
                except Exception:
                    logger.exception("Failed to stop the local profiler")
                try:
                    self.fail_local("Training failed")
                except Exception:
                    logger.exception("Failed to record profile failure")
            raise
        if running:
            self.end(step)

    def start(self, step: int) -> bool:
        active = self.active
        if active is None or step < active["start_step"]:
            return False
        active["phase"] = "running"
        self.write(active)
        specs = active.get("profiles", [active])
        self.local = next((s for s in specs if s["ranks"] is None or self.session.rank in s["ranks"]), None)
        # Finish Kineto initialization before opening a time-limited NVTX range.
        for nsys in sorted({spec["profiler"] == "nsys" for spec in specs}):
            _, reports = self.session.collect_reports(partial(self._start_local, nsys=nsys))
            if self.session.has_failures(reports):
                self.session.collect_reports(lambda: self._stop_local(step, export=False))
                self.finish("failed", ranks=reports)
                return False
        return True

    def _start_local(self, *, nsys: bool) -> None:
        active = self.local
        if active is None or (active["profiler"] == "nsys") != nsys:
            return
        if nsys:
            name = f"rank-{self.session.rank}-{os.getpid()}.{self.nsys_index + 1}.nsys-rep"
            self.handle = NsysCapture(active["options"], self.directory / "nsys" / name)
            self.handle.start()
        elif active["profiler"] == "straggler":
            from relax.utils.straggler.relax_integration import begin_requested_trace

            self.handle = begin_requested_trace(active["options"].get("modules", False))
        else:
            import torch

            profile = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                **active["options"],
            )
            profile.start()
            self.handle = profile

    def _stop_local(self, step: int, *, export: bool) -> str | dict | None:
        handle, self.handle = self.handle, None
        if handle is None:
            return None
        if isinstance(handle, NsysCapture):
            result = handle.finish()
            self.nsys_index += 1
            return result if export else None
        active = self.local
        straggler = active["profiler"] == "straggler"
        if straggler:
            trace = handle()
        else:
            handle.stop()
        if not export:
            return None
        directory = self.directory / active["output_subdir"] / self.active["id"]
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = directory / f"step-{step}-rank-{self.session.rank}.json"
        if straggler:
            if trace is None:
                raise RuntimeError("No Straggler brackets were sampled")
            publish_json(path, trace)
        else:
            handle.export_chrome_trace(str(path))
        return str(path)

    def end(self, step: int) -> None:
        started = time.monotonic()
        _, reports = self.session.collect_reports(lambda: self._stop_local(step, export=True))
        self.active["steps"].append({"step": step, "ranks": reports, "finish_seconds": time.monotonic() - started})
        if self.session.has_failures(reports):
            self.finish("failed", error="Training or profile export failed")
        elif len(self.active["steps"]) == self.active["num_steps"]:
            self.finish("completed")
        else:
            self.write(self.active)
