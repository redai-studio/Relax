# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Job-local HTTP bridge for the SFT update coordinator."""

import argparse
from pathlib import Path
from threading import Condition, Event
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse

from relax.hot_tune.control import load_or_create_token as load_or_create_token
from relax.hot_tune.control import require_benchmark
from relax.hot_tune.megatron.control import MegatronControl
from relax.hot_tune.megatron.state import TOPOLOGY_TARGET, artifact_inbox, control_directory
from relax.hot_tune.mode import HotTuneMode
from relax.hot_tune.state import read_json
from relax.hot_tune.trial import validate_trial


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
        self.training_condition = Condition()
        self.pause_requested = False
        self.paused_at: int | None = None
        self.stopping = False
        self.terminal_status: str | None = None

    def request_stop(self) -> None:
        with self.training_condition:
            self.stopping = True
            self.training_condition.notify_all()

    def finish_training(self, status: str) -> None:
        with self.training_condition:
            self.terminal_status = status
            self.pause_requested = False
            self.training_condition.notify_all()

    def training(self, *, pause: bool | None = None) -> dict:
        with self.training_condition:
            if self.terminal_status or self.stopping:
                status = self.terminal_status or "stopping"
                if pause is not None:
                    raise HTTPException(409, {"status": status})
                return {"status": status}
            if pause is not None:
                self.pause_requested = pause
                if not pause:
                    self.training_condition.notify_all()
            if self.pause_requested and self.paused_at is not None:
                return {"status": "paused", "next_step": self.paused_at}
            return {"status": "pausing" if self.pause_requested else "running"}

    def wait_before_step(self, step: int, stop: Event) -> None:
        with self.training_condition:
            if not self.pause_requested or stop.is_set():
                return
            # The producer shares the job directory, not the Actor's condition.
            marker = self.directory / "training-paused"
            marker.touch()
            self.paused_at = step
            self.training_condition.notify_all()
            try:
                self.training_condition.wait_for(lambda: not self.pause_requested or stop.is_set())
            finally:
                self.paused_at = None
                marker.unlink(missing_ok=True)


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

    def training_control(control: SFTControl = Depends(authorize)) -> SFTControl:
        if standalone is not None:
            raise HTTPException(409, "Training control requires the live Actor endpoint")
        require_benchmark(control.mode)
        return control

    @app.get("/sft/training")
    def http_sft_training(control: SFTControl = Depends(training_control)) -> dict:
        return control.training()

    @app.post("/sft/training/pause", status_code=202)
    def http_sft_pause(control: SFTControl = Depends(training_control)) -> dict:
        status = control.training(pause=True)
        notify_followup()
        return status

    @app.post("/sft/training/resume")
    def http_sft_resume(control: SFTControl = Depends(training_control)) -> dict:
        return control.training(pause=False)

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
