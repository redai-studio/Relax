# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import time
from contextlib import contextmanager
from typing import Any

from relax.hot_tune.megatron.nsys import NsysCapture
from relax.hot_tune.state import publish_json, request_file


class SFTProfile:
    """Execute a bounded capture using the SFT session's rank agreement."""

    def __init__(
        self, session: Any, end_step: int, capabilities: list[str], nsys_ranks: list[int] | None = None
    ) -> None:
        self.nsys_index = 0
        self.session = session
        self.end_step = end_step
        self.directory = session.directory / "profiles"
        self.active: dict[str, Any] | None = None
        self.seen: str | None = None
        self.handle = None
        if session.rank == 0:
            self.directory.mkdir(mode=0o700, exist_ok=True)
            info = {"profilers": capabilities, "world_size": session.world_size}
            if nsys_ranks:
                info.update(profilers=[*capabilities, "nsys"], nsys_ranks=nsys_ranks)
            publish_json(self.directory / "capabilities.json", info)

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
        if self.session.rank == 0:
            publish_json(request_file(self.directory, receipt["id"], "receipt"), receipt)

    def finish(self, phase: str, **fields: Any) -> None:
        self.active.update(fields, phase=phase)
        self.write(self.active)
        self.active = None

    @contextmanager
    def capture(self, step: int):
        if self.active is not None and self.session.trial is not None and step >= self.active["start_step"]:
            self.finish("failed", error="Cannot profile during an operator performance trial")
        attempted = self.active is not None and step >= self.active["start_step"]
        running = self.start(step)
        succeeded = False
        try:
            if isinstance(self.handle, NsysCapture):
                # Exclude rank agreement operations from matching ATen calls.
                self.handle.armed = True
            yield attempted
            succeeded = True
        finally:
            if running:
                self.end(step, succeeded)

    def start(self, step: int) -> bool:
        active = self.active
        if active is None or step < active["start_step"]:
            return False
        active["phase"] = "running"
        self.write(active)
        _, reports = self.session._collect(self._start_local)
        if self.session._failed(reports):
            self.session._collect(lambda: self._stop_local(step, export=False))
            self.finish("failed", ranks=reports)
            return False
        return True

    def _start_local(self) -> None:
        active = self.active
        if active["ranks"] is not None and self.session.rank not in active["ranks"]:
            return
        if active["profiler"] == "nsys":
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
        active = self.active
        directory = self.directory / active["output_subdir"] / active["id"]
        straggler = active["profiler"] == "straggler"
        if straggler:
            trace = handle()
        else:
            handle.stop()
        if not export:
            return None
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = directory / f"step-{step}-rank-{self.session.rank}.json"
        if straggler:
            if trace is None:
                raise RuntimeError("No Straggler brackets were sampled")
            publish_json(path, trace)
        else:
            handle.export_chrome_trace(str(path))
        return str(path)

    def end(self, step: int, succeeded: bool) -> None:
        started = time.monotonic()
        _, reports = self.session._collect(lambda: self._stop_local(step, export=succeeded))
        self.active["steps"].append({"step": step, "ranks": reports, "finish_seconds": time.monotonic() - started})
        if not succeeded or self.session._failed(reports):
            self.finish("failed", error="Training or profile export failed")
        elif len(self.active["steps"]) == self.active["num_steps"]:
            self.finish("completed")
        else:
            self.write(self.active)
