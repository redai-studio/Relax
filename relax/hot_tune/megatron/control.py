# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Profile and input capture requests for Megatron training workers."""

import fcntl
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from fastapi.responses import FileResponse

from relax.hot_tune.control import UpdateControl, require_benchmark
from relax.hot_tune.mode import HotTuneMode
from relax.hot_tune.state import publish_json, read_json, request_file

from .nsys import report_available
from .profile import ProfileConflict, profile_specs


class MegatronControl(UpdateControl):
    def _runtime_targets(self) -> dict[str, dict]:
        return {k: v for k, v in self.call_sites().items() if k in ("sft.packing", "megatron.packing")}

    def _admit(self, operation: dict, *, rollback: bool = False) -> None:
        if self.mode == HotTuneMode.BENCHMARK:
            return
        site = self._runtime_targets().get(operation.get("target"))
        if not site:
            require_benchmark(self.mode)
        # Undo uses the retained rank-local binding, never client-supplied values.
        if rollback:
            return
        candidate = operation.get("candidate")
        if not isinstance(candidate, dict) or not candidate or candidate.keys() - set(site["options"]):
            require_benchmark(self.mode)
        if "packing_strategy" in candidate and candidate["packing_strategy"] not in ("balanced", "binpack"):
            require_benchmark(self.mode)
        if "max_tokens_per_gpu" in candidate:
            budget = candidate["max_tokens_per_gpu"]
            if (
                type(budget) is not int
                or not site["min_tokens_per_gpu"] <= budget <= site["max_tokens_per_gpu"]
                or budget % site["token_alignment"]
            ):
                require_benchmark(self.mode)

    @property
    def profile_directory(self) -> Path:
        return self.directory / "profiles"

    def schedule_profile(self, body: dict[str, Any]) -> dict[str, Any]:
        require_benchmark(self.mode)
        directory = self.profile_directory
        capabilities = read_json(directory / "capabilities.json")
        if capabilities is None:
            raise HTTPException(404, "Runtime profiling is disabled for this job")
        count = body.get("num_steps")
        step = body.get("start_step")
        if type(count) is not int or count < 1 or ("start_step" in body and (type(step) is not int or step < 0)):
            raise HTTPException(422, "Invalid profile step range")
        fields = {k: v for k, v in body.items() if k not in ("num_steps", "start_step")}
        try:
            if "profiles" in fields:
                if len(fields) != 1:
                    raise ValueError("Specify profiles or a single profiler")
                spec = {"profiles": profile_specs(fields["profiles"], capabilities)}
            else:
                (spec,) = profile_specs([fields], capabilities)
        except ProfileConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        identifier = uuid.uuid4().hex
        request = dict(body, id=identifier, **spec)
        with self.job_state.locked():
            state = self.job_state.read()
            if not state or state.get("closed") or state.get("switching") or state.get("maintenance"):
                raise HTTPException(409, "Training update session is unavailable")
            pending = read_json(directory / "pending.json")
            if pending and self.profile_status(pending["id"])["phase"] in ("queued", "running"):
                raise HTTPException(409, "A profile request is already in flight")
            publish_json(request_file(directory, identifier, "request"), request)
            publish_json(directory / "pending.json", request)
        return {"id": identifier}

    def profile_status(self, identifier: str) -> dict[str, Any]:
        directory = self.profile_directory
        try:
            request = read_json(request_file(directory, identifier, "request"))
        except ValueError:
            request = None
        if request is None:
            raise HTTPException(404, "Unknown profile request")
        receipt = read_json(request_file(directory, identifier, "receipt")) or {
            **request,
            "phase": "queued",
            "steps": [],
        }
        state = self.job_state.read()
        if state and state.get("closed") and receipt["phase"] in ("queued", "running"):
            receipt.update(phase="failed", error="Job ended before capture completed")
        self._report_availability(receipt)
        return receipt

    @staticmethod
    def _report_availability(profile: dict) -> None:
        for step in profile["steps"]:
            for rank in step["ranks"]:
                value = rank["value"]
                if isinstance(value, dict) and "report" in value:
                    value["report_available"] = report_available(Path(value["report"]))

    def status(self, identifier: str) -> dict[str, Any]:
        receipt = super().status(identifier)
        if "profile" in receipt:
            self._report_availability(receipt["profile"])
        return receipt

    def cancel_profile(self, identifier: str) -> dict[str, Any]:
        if not self.profile_directory.is_dir():
            raise HTTPException(404, "Runtime profiling is disabled for this job")
        with self.job_state.locked():
            receipt = self.profile_status(identifier)
            if receipt["phase"] in ("queued", "running"):
                publish_json(self.profile_directory / "pending.json", {"id": identifier, "cancel": True})
        return {"id": identifier}

    @property
    def capture_directory(self) -> Path:
        return self.directory / "captures"

    def schedule_capture(self, body: dict[str, Any]) -> dict[str, Any]:
        require_benchmark(self.mode)
        step = body.get("step")
        limit = body.get("max_microbatches")
        ranks = body.get("ranks")
        if (
            body.keys() - {"step", "ranks", "max_microbatches", "digest_only"}
            or type(body.get("digest_only", False)) is not bool
            or type(step) is not int
            or step < 0
            or (limit is not None and (type(limit) is not int or limit < 1))
            or (
                ranks is not None
                and (not isinstance(ranks, list) or not ranks or any(type(r) is not int for r in ranks))
            )
        ):
            raise HTTPException(
                422, "Expected nonnegative step, optional ranks, positive max_microbatches and boolean digest_only"
            )
        directory = self.capture_directory
        if not directory.is_dir():
            raise HTTPException(404, "Model input capture is disabled for this job")
        with (directory / "capture.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            progress = read_json(directory / "progress.json")
            state = self.job_state.read()
            if progress is None or state is None:
                raise HTTPException(503, "Training ranks have not initialized capture")
            if state.get("closed") or not progress["last_started_step"] < step < progress["end_step"]:
                raise HTTPException(409, "Capture requires a future step in this job")
            if ranks is None:
                ranks = list(range(progress["world_size"]))
            if len(set(ranks)) != len(ranks) or not all(0 <= rank < progress["world_size"] for rank in ranks):
                raise HTTPException(422, "Capture ranks must be distinct training ranks")
            queue = directory / f"step-{step}.json"
            if queue.exists():
                raise HTTPException(409, "A capture is already scheduled for this step")
            identifier = uuid.uuid4().hex
            request = {"id": identifier, "step": step, "ranks": ranks, "max_microbatches": limit}
            if body.get("digest_only"):
                request["digest_only"] = True
            publish_json(request_file(directory, identifier, "request"), request)
            publish_json(queue, request)
        return {"id": identifier, "step": step, "phase": "queued"}

    def capture_status(self, identifier: str) -> dict[str, Any]:
        directory = self.capture_directory
        try:
            request = read_json(request_file(directory, identifier, "request"))
        except ValueError as exc:
            raise HTTPException(404, "Unknown capture") from exc
        if request is None:
            raise HTTPException(404, "Unknown capture")
        state = self.job_state.read()
        progress = read_json(directory / "progress.json")
        receipt = read_json(request_file(directory, identifier, "receipt"))
        if receipt is not None:
            return receipt
        missed = (state and state.get("closed")) or (progress and progress["last_started_step"] > request["step"])
        return {**request, "phase": "missed" if missed else "queued"}

    def capture_file(self, identifier: str, rank: int) -> FileResponse:
        receipt = self.capture_status(identifier)
        if not any(report["rank"] == rank and report["artifact"] for report in receipt.get("artifacts", [])):
            raise HTTPException(404, "No captured artifact for this rank")
        path = self.capture_directory / f"{identifier}-rank{rank}.pt"
        if not path.is_file():
            raise HTTPException(404, "Capture artifact is no longer available")
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")
