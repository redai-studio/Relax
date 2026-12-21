# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Explicitly enabled, job-local Python candidates for resident and cold SFT
runs."""

import ast
import hashlib
import json
import os
import re
import stat
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import torch.distributed as dist

from relax.hot_tune.sft.protocol import PreparedUpdate, Target, UpdatePlan
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class CandidateTarget:
    """Only the job owner publishes code.

    Requests select it by content digest.
    """

    def __init__(self, args: Any, model: list) -> None:
        self.args = args
        self.model = model
        self.directory = Path(args.trusted_candidate_dir)
        if not self.directory.is_absolute():
            self.directory = Path(args.custom_config_path).parent / self.directory
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("Expected a trusted candidate directory writable only by the job owner")

    def _read(self, key: str) -> bytes:
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{40}", key):
            raise ValueError("Expected a BLAKE2b-160 candidate digest")
        path = self.directory / f"{key}.py"
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
                raise ValueError("Expected a regular candidate file writable only by the job owner")
            source = stream.read(1024 * 1024 + 1)
            if len(source) > 1024 * 1024:
                raise ValueError("Candidate exceeds 1 MiB")
        if hashlib.blake2b(source, digest_size=20).hexdigest() != key:
            raise ValueError("Candidate digest mismatch")
        return source

    def plan(self, candidate: str) -> UpdatePlan:
        tree = ast.parse(self._read(candidate))
        if not any(isinstance(node, ast.FunctionDef) and node.name == "prepare" for node in tree.body):
            raise ValueError("Missing candidate prepare(args, model)")
        return UpdatePlan(1, (candidate,))

    def prepare(self, candidate: str) -> PreparedUpdate:
        source = self._read(candidate)
        module = ModuleType(f"_relax_candidate_{candidate}")
        module.__file__ = str(self.directory / f"{candidate}.py")
        exec(compile(source, module.__file__, "exec", dont_inherit=True), vars(module))
        update = module.prepare(self.args, self.model)
        if not isinstance(update, PreparedUpdate):
            raise TypeError("Candidate prepare must return a PreparedUpdate")

        def witness() -> dict[str, Any]:
            row = update.witness()
            calls = row.get("calls")
            executed = row.get("executed") is True and type(calls) is int and calls > 0
            return dict(row, candidate=candidate, executed=executed)

        return replace(update, identity=candidate, witness=witness, rollback_on_unverified=True)


def register(args: Any, model: list) -> dict[str, Target]:
    return {"sft.candidate": CandidateTarget(args, model)}


def before_step(
    args: Any, rollout_id: int, step_id: int, model: list, optimizer: Any, opt_param_scheduler: Any
) -> None:
    """Install once, including on resume.

    Verify at the next training boundary.
    """
    owner = model[0]
    if not hasattr(owner, "_relax_cold_candidate"):
        update = CandidateTarget(args, model).prepare(args.initial_candidate)
        try:
            update.commit()
        except (Exception, SystemExit):
            update.rollback_checked()
            raise
        owner._relax_cold_candidate = update
    elif (update := owner._relax_cold_candidate) is not None:
        try:
            row = update.execution_witness()
            if not row["executed"]:
                raise RuntimeError("Cold candidate was not executed on the first step")
            logger.info("SFT candidate witness %s", json.dumps(dict(row, rank=dist.get_rank())))
        except (Exception, SystemExit):
            update.rollback_checked()
            raise
        owner._relax_cold_candidate = None
