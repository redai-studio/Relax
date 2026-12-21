# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Job-local HTTP bridge for the SFT update coordinator."""

import argparse
import fcntl
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse

from relax.hot_tune.control import ArtifactControl, require_benchmark
from relax.hot_tune.control import load_or_create_token as load_or_create_token
from relax.hot_tune.mode import HotTuneMode
from relax.hot_tune.state import publish_json, read_json, request_file
from relax.hot_tune.trial import validate_trial

from .nsys import report_available, valid_options
from .state import TOPOLOGY_TARGET, artifact_inbox, control_directory


class MegatronControl(ArtifactControl):
    @property
    def profile_directory(self) -> Path:
        return self.directory / "profiles"

    def schedule_profile(self, body: dict[str, Any]) -> dict[str, Any]:
        require_benchmark(self.mode)
        directory = self.profile_directory
        capabilities = read_json(directory / "capabilities.json")
        if capabilities is None:
            raise HTTPException(404, "Runtime profiling is disabled for this job")
        profiler = body.get("profiler")
        options = body.get("options", {})
        ranks = body.get("ranks")
        count = body.get("num_steps")
        step = body.get("start_step")
        output = body.get("output_subdir", profiler)
        allowed_options = (
            {"record_shapes", "with_stack", "profile_memory", "with_flops"} if profiler == "torch" else {"modules"}
        )
        if (
            set(body) - {"profiler", "options", "ranks", "num_steps", "start_step", "output_subdir"}
            or profiler not in capabilities["profilers"]
            or type(count) is not int
            or count < 1
            or ("start_step" in body and (type(step) is not int or step < 0))
            or not isinstance(output, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", output)
            or not isinstance(options, dict)
        ):
            raise HTTPException(422, "Invalid profiler, step range, output subdirectory or options")
        if ranks is not None and (
            not isinstance(ranks, list)
            or not ranks
            or any(type(rank) is not int or not 0 <= rank < capabilities["world_size"] for rank in ranks)
            or len(set(ranks)) != len(ranks)
        ):
            raise HTTPException(422, "ranks must contain distinct training ranks")
        attached = capabilities.get("nsys_ranks", [])
        if profiler == "nsys":
            ranks = ranks or attached
            if not ranks or not set(ranks) <= set(attached) or output != "nsys" or not valid_options(options):
                raise HTTPException(422, "Invalid Nsight options or rank without a preloaded collector")
        elif set(options) - allowed_options or any(type(value) is not bool for value in options.values()):
            raise HTTPException(422, "Invalid profiler options")
        elif profiler == "torch" and attached and (ranks is None or set(ranks).intersection(attached)):
            raise HTTPException(409, "PyTorch CUDA profiling conflicts with preloaded Nsight Systems on this rank")
        identifier = uuid.uuid4().hex
        request = dict(body, id=identifier, output_subdir=output, options=options, ranks=ranks)
        with (directory / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.job_state.read()
            if not state or state.get("closed") or state.get("switching"):
                raise HTTPException(409, "Training update session is closed")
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
        if request["profiler"] == "nsys":
            for step in receipt["steps"]:
                for rank in step["ranks"]:
                    value = rank["value"]
                    if value:
                        value["report_available"] = report_available(Path(value["report"]))
        return receipt

    def cancel_profile(self, identifier: str) -> dict[str, Any]:
        if not self.profile_directory.is_dir():
            raise HTTPException(404, "Runtime profiling is disabled for this job")
        with (self.profile_directory / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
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


class SFTControl(MegatronControl):
    @classmethod
    def from_config(cls, config: Any) -> "SFTControl | None":
        directory = control_directory(config)
        if directory is None:
            return None
        mode = config._hot_tune.mode
        return cls(directory, load_or_create_token(directory, mode), mode=mode, inbox=artifact_inbox(config))

    def __init__(
        self, directory: Path, token: str | None = None, *, mode: HotTuneMode, inbox: Path | None = None
    ) -> None:
        super().__init__(directory, token, mode=mode, inbox=inbox, trial_validator=validate_trial)


def create_app(directory: Path, token: str | None = None) -> FastAPI:
    credentials = read_json(directory / "http-token.json")
    if not credentials or "mode" not in credentials:
        raise ValueError("Start a training job with hot_tune.mode before attaching the standalone service")
    control = SFTControl(directory, token or credentials["token"], mode=credentials["mode"])

    app = FastAPI()
    install_sft_routes(app, control)
    return app


def install_sft_routes(app: FastAPI, standalone: SFTControl | None = None) -> None:
    def replica() -> Any:
        from ray import serve

        return serve.get_replica_context().servable_object

    def authorize(authorization: str | None = Header(None)) -> SFTControl:
        control = standalone if standalone is not None else replica()._sft_control
        if control is None:
            raise HTTPException(404, "SFT updates are disabled for this job")
        control.authorize(authorization)
        return control

    def notify_followup() -> None:
        if standalone is None and (groups := replica()._sft_groups):
            groups.switch.notify_followup()

    @app.post("/sft/updates/plan", status_code=202)
    def http_sft_plan(
        body: dict, control: SFTControl = Depends(authorize), idempotency_key: str | None = Header(None)
    ) -> dict:
        response = control.plan(body, idempotency_key)
        if standalone is None and body["target"] == TOPOLOGY_TARGET:
            actor = replica()
            if actor._sft_groups:
                actor._sft_groups.switch.plan(actor.config, actor.step, response["id"])
        return response

    @app.post("/sft/updates", status_code=202)
    def http_sft_apply(
        body: dict, control: SFTControl = Depends(authorize), idempotency_key: str | None = Header(None)
    ) -> dict:
        response = control.apply(body, idempotency_key)
        notify_followup()
        return response

    @app.get("/sft/updates/{identifier}")
    def http_sft_status(identifier: str, control: SFTControl = Depends(authorize)) -> dict:
        return control.status(identifier)

    @app.post("/sft/updates/{identifier}/rollback", status_code=202)
    def http_sft_rollback(
        identifier: str,
        body: dict,
        control: SFTControl = Depends(authorize),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        response = control.rollback(identifier, body, idempotency_key)
        notify_followup()
        return response

    @app.post("/sft/profiles", status_code=202)
    def http_sft_profile(body: dict, control: SFTControl = Depends(authorize)) -> dict:
        response = control.schedule_profile(body)
        notify_followup()
        return response

    @app.get("/sft/profiles/{identifier}")
    def http_sft_profile_status(identifier: str, control: SFTControl = Depends(authorize)) -> dict:
        return control.profile_status(identifier)

    @app.delete("/sft/profiles/{identifier}", status_code=202)
    def http_sft_profile_cancel(identifier: str, control: SFTControl = Depends(authorize)) -> dict:
        return control.cancel_profile(identifier)

    @app.post("/sft/captures", status_code=202)
    def http_sft_capture(body: dict, control: SFTControl = Depends(authorize)) -> dict:
        return control.schedule_capture(body)

    @app.get("/sft/captures/{identifier}")
    def http_sft_capture_status(identifier: str, control: SFTControl = Depends(authorize)) -> dict:
        return control.capture_status(identifier)

    @app.get("/sft/captures/{identifier}/ranks/{rank}")
    def http_sft_capture_file(identifier: str, rank: int, control: SFTControl = Depends(authorize)) -> FileResponse:
        return control.capture_file(identifier, rank)

    if standalone is not None:
        return

    @app.get("/sft/call-sites")
    def http_sft_call_sites(control: SFTControl = Depends(authorize)) -> dict:
        return control.snapshot({"targets": control.call_sites()})["targets"]

    @app.post("/sft/artifacts", status_code=202)
    def http_sft_register_artifact(body: dict, control: SFTControl = Depends(authorize)) -> dict:
        return control.register_artifact(body)

    @app.get("/sft/artifacts/{identifier}")
    def http_sft_artifact_status(identifier: str, control: SFTControl = Depends(authorize)) -> dict:
        return control.artifact_status(identifier)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    uvicorn.run(create_app(args.directory), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
