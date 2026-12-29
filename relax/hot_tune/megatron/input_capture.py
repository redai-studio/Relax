# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import dataclasses
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from megatron.core.packed_seq_params import PackedSeqParams

from relax.hot_tune.megatron.session import run_on_leader
from relax.hot_tune.state import publish_json, read_json, request_file
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _portable(value: Any, *, non_blocking: bool = False) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True, non_blocking=non_blocking)
    if isinstance(value, PackedSeqParams):
        return {
            "_relax_type": "PackedSeqParams",
            **{
                field.name: _portable(getattr(value, field.name), non_blocking=non_blocking)
                for field in dataclasses.fields(value)
                if field.name not in {"cp_group", "cp_partition_route"}
            },
        }
    if isinstance(value, dict):
        return {key: _portable(item, non_blocking=non_blocking) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_portable(item, non_blocking=non_blocking) for item in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Cannot record input type {type(value).__name__}")


def _digest(value: Any) -> str:
    """Hash portable inputs in logical order, including tensor shape and
    dtype."""
    digest = hashlib.blake2b(digest_size=20)

    def visit(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            digest.update(f"tensor:{item.dtype}:{tuple(item.shape)}:".encode())
            digest.update(item.contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(item, (list, tuple, dict)):
            digest.update(f"{type(item).__name__}:{len(item)}:".encode())
            if isinstance(item, dict):
                for key in sorted(item, key=repr):
                    visit(key)
                    visit(item[key])
            else:
                for child in item:
                    visit(child)
        else:
            digest.update(json.dumps(item).encode() + b"\0")

    visit(value)
    return digest.hexdigest()


class TrainingInputCapture:
    """Capture the live model invocation for one selected optimizer step."""

    def __init__(self, directory: Path, group: dist.ProcessGroup, end_step: int) -> None:
        self.directory = directory / "captures"
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.end_step = end_step
        self.request: dict | None = None
        self.batches: list[dict] = []
        self.error: str | None = None

        def initialize() -> None:
            self.directory.mkdir(mode=0o700, exist_ok=True)
            if not (self.directory / "progress.json").exists():
                self._write_progress(-1)

        run_on_leader(group, initialize)

    def _write_progress(self, step: int) -> None:
        publish_json(
            self.directory / "progress.json",
            {"last_started_step": step, "end_step": self.end_step, "world_size": self.world_size},
        )

    def start(self, step: int, revision: int) -> bool:
        control = [None]
        if self.rank == 0:
            try:
                with (self.directory / "capture.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    self._write_progress(step)
                    control[0] = read_json(self.directory / f"step-{step}.json")
            except (OSError, ValueError) as exc:
                logger.warning("Skipping SFT capture at step %d: %s", step, exc)
        dist.broadcast_object_list(control, src=0, group=self.group)
        self.request = control[0]
        if self.request is None:
            return False
        self.request["active_revision"] = revision
        self.batches.clear()
        self.error = None
        return self.rank in self.request["ranks"]

    def record(self, forward_kwargs: dict, batch: dict) -> None:
        limit = self.request["max_microbatches"]
        if self.error is not None or (limit is not None and len(self.batches) >= limit):
            return
        try:
            fields = ("total_lengths", "response_lengths", "loss_masks", "unconcat_tokens", "pre_shifted_labels")
            inputs = {
                "model_inputs": _portable(forward_kwargs),
                "loss_inputs": _portable({key: batch[key] for key in fields if key in batch}),
            }
            if self.request.get("digest_only"):
                inputs = {key: _digest(value) for key, value in inputs.items()}
            self.batches.append(inputs)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def finish(self) -> None:
        request = self.request
        self.request = None
        if request is None:
            return
        artifact = None
        if self.rank in request["ranks"] and self.error is None:
            if not self.batches:
                self.error = "No model inputs reached the capture hook"
            else:
                try:
                    if request.get("digest_only"):
                        artifact = {"blake2b_160": list(self.batches)}
                    else:
                        artifact = self._save(request)
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
        reports = [None] * self.world_size
        dist.all_gather_object(
            reports, {"rank": self.rank, "artifact": artifact, "error": self.error}, group=self.group
        )
        self.batches.clear()
        if self.rank == 0:
            selected = [report for report in reports if report["rank"] in request["ranks"]]
            try:
                publish_json(
                    request_file(self.directory, request["id"], "receipt"),
                    {
                        **request,
                        "phase": "captured" if all(report["artifact"] for report in selected) else "incomplete",
                        "artifacts": selected,
                    },
                )
            except OSError as exc:
                logger.warning("Could not publish SFT capture receipt: %s", exc)

    def _save(self, request: dict) -> dict:
        path = self.directory / f"{request['id']}-rank{self.rank}.pt"
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(
                    {
                        "schema": 1,
                        "step": request["step"],
                        "rank": self.rank,
                        "active_revision": request["active_revision"],
                        "microbatches": self.batches,
                    },
                    stream,
                )
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return {"file": path.name, "microbatches": len(self.batches), "size_bytes": path.stat().st_size}
