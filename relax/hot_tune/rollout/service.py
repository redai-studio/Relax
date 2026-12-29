# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility HTTP endpoints hosted by the Rollout replica."""

from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from ray import serve

from relax.hot_tune.control import UpdateControl, load_or_create_token
from relax.hot_tune.rollout import update_directory


def rollout_control(config: Any) -> UpdateControl | None:
    directory = update_directory(config)
    return (
        UpdateControl(
            directory,
            load_or_create_token(directory, config._hot_tune.mode),
            mode=config._hot_tune.mode,
            concurrency_limit=config._hot_tune.concurrency_limit,
            running_capacity=config._hot_tune.running_capacity,
        )
        if directory
        else None
    )


def install_rollout_routes(app: FastAPI) -> None:
    def authorize(authorization: str | None = Header(None)) -> UpdateControl:
        control = serve.get_replica_context().servable_object._rollout_control
        if control is None:
            raise HTTPException(404, "Rollout updates are disabled for this job")
        control.authorize(authorization)
        return control

    @app.get("/updates")
    async def http_rollout_updates(control: UpdateControl = Depends(authorize)) -> dict:
        return control.snapshot(
            await serve.get_replica_context().servable_object.rollout_manager.rollout_update_snapshot.remote()
        )

    @app.post("/updates/plan", status_code=202)
    async def http_rollout_plan(
        body: dict, control: UpdateControl = Depends(authorize), idempotency_key: str | None = Header(None)
    ) -> dict:
        response = control.plan(body, idempotency_key)
        await serve.get_replica_context().servable_object.rollout_manager.plan_rollout_update.remote(response["id"])
        return response

    @app.post("/updates", status_code=202)
    def http_rollout_apply(
        body: dict, control: UpdateControl = Depends(authorize), idempotency_key: str | None = Header(None)
    ) -> dict:
        return control.apply(body, idempotency_key)

    @app.get("/updates/{identifier}")
    def http_rollout_status(identifier: str, control: UpdateControl = Depends(authorize)) -> dict:
        return control.status(identifier)

    @app.post("/updates/{identifier}/rollback", status_code=202)
    def http_rollout_rollback(
        identifier: str,
        body: dict,
        control: UpdateControl = Depends(authorize),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        return control.rollback(identifier, body, idempotency_key)
