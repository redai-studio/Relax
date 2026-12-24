# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run optional regeneration and capture before reserving training GPUs."""

import asyncio
import fcntl
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

from examples.specforge.config import SpecforgeWorkflowConfig
from examples.specforge.data.capture.feature_store import materialize_features
from examples.specforge.data.io import file_lock
from examples.specforge.training.draft_config import validate_draft_compatibility
from relax.utils.data.kimi_k3 import is_kimi_k3_tokenizer
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _regenerate(
    config: SpecforgeWorkflowConfig, source: Path, run: Path, tokenizer: Any, node_group: str | None
) -> dict:
    from examples.specforge.data.regen.adapter import ModelAdapter
    from examples.specforge.data.regen.config import GenerationConfig
    from examples.specforge.data.regen.runner import regenerate

    plan = config.data_preparation
    stage = plan.regen
    revision = plan.target_revision
    profile = "deepseek-v4-dspark"
    if config.draft.algorithm == "dflash":
        profile = "kimi-k3-dflash" if is_kimi_k3_tokenizer(tokenizer) else "qwen-dflash"
    generation = GenerationConfig(
        target_model_path=config.target.model_path,
        trust_remote_code=config.target.trust_remote_code,
        model_revision=revision if isinstance(revision, str) else json.dumps(revision),
        profile=profile,
        agentspark=stage.agentspark,
        **{
            "seed": config.draft.seed,
            "reasoning": "disable" if plan.enable_thinking is False else "save",
            **stage.sampling,
        },
    )
    report = asyncio.run(
        regenerate(
            generation,
            ModelAdapter(generation, tokenizer, stage.encoding_path),
            source,
            run / "regen",
            replace(stage.server, node_group=node_group),
            concurrency=stage.concurrency,
            timeout=stage.request_timeout,
            max_attempts=stage.max_attempts,
            resume=plan.resume or bool(config.training.resume_from),
            retry_errors=stage.retry_errors,
        )
    )
    if report["error"] or not report["success"]:
        raise ValueError(
            f"regen produced {report['success']} successes and {report['error']} errors; see {run / 'regen/regen_state'}"
        )
    return report


def prepare_features(workflow: dict, *, node_group: str | None = None) -> None:
    """Resolve data lengths in the actual workflow only after complete feature
    publication."""
    from transformers import AutoTokenizer

    config = SpecforgeWorkflowConfig.model_validate(workflow, context={"ray_managed": True})
    validate_draft_compatibility(config)
    plan = config.data_preparation
    source = Path(plan.source).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix != ".jsonl":
        raise ValueError("data_preparation.source must be a JSONL file")
    run = Path(config.run.output_dir).expanduser().resolve()
    dest = Path(config.data.hidden_states_path).expanduser().absolute()
    if dest.is_symlink() or source == dest or source.is_relative_to(dest):
        raise ValueError("hidden_states_path must be a separate feature directory")
    run.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config.target.model_path, trust_remote_code=config.target.trust_remote_code, local_files_only=True
    )
    if not is_kimi_k3_tokenizer(tokenizer) and not tokenizer.is_fast:
        raise ValueError("capture requires a fast tokenizer or the Kimi K3 segment tokenizer")

    with file_lock(dest.with_name(f".{dest.name}.lock"), fcntl.LOCK_EX):
        regen = None
        if plan.regen:
            logger.info("speculative phase=regen")
            regen = _regenerate(config, source, run, tokenizer, node_group)
            source = Path(regen["output_path"])
        logger.info("speculative phase=capture")
        with file_lock(source.with_name(f".{source.name}.lock"), fcntl.LOCK_SH) if regen else nullcontext():
            length, context = materialize_features(config, source, run, dest, tokenizer, regen, node_group)
        workflow["data"].update(hidden_states_path=str(dest), max_length=length)
        workflow["capture"]["context_length"] = context
        workflow.pop("data_preparation")
        logger.info(f"SpecForge features ready at {dest}: training length {length}, capture length {context}")
