# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Prepare offline features once on the driver, before Draft reserves training GPUs."""

import asyncio
import fcntl
import hashlib
import json
import signal
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

from relax.backends.specforge.data.regen.state import atomic_jsonl
from relax.backends.specforge.draft_config import validate_draft_compatibility
from relax.backends.specforge.schema import SpecforgeWorkflowConfig
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _fingerprint(value: object) -> str:
    # Keep the identity used by already published QS feature manifests.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def feature_metadata(root: Path, layer_ids: list[int]) -> dict:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    signature = []
    longest = 0
    with FakeTensorMode():
        for path in sorted(root.rglob("*.ckpt")):
            ids = torch.load(path, map_location="cpu", weights_only=True)["input_ids"]
            longest = max(longest, ids.numel())
            stat = path.stat()
            signature.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    if not signature or not longest:
        raise ValueError(f"no usable hidden-state .ckpt records under {root}")
    return {
        "samples": len(signature),
        "max_length": longest,
        "signature": _fingerprint(signature),
        "aux_layer_ids": layer_ids,
    }


@contextmanager
def _lock(path: Path, mode: int):
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another data preparation is using {path}") from error
        yield


@contextmanager
def _interruptible():
    # Unwind the pool and ledger before the driver's hard-exit handler runs.
    received = None

    def interrupt(signum, frame):
        nonlocal received
        if received is None:
            received = signum
            raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if received is not None:
            signal.raise_signal(received)


def _regenerate(
    config: SpecforgeWorkflowConfig, source: Path, run: Path, tokenizer: Any, node_group: str | None
) -> dict:
    from relax.backends.specforge.data.regen.adapter import ModelAdapter
    from relax.backends.specforge.data.regen.config import GenerationConfig
    from relax.backends.specforge.data.regen.runner import regenerate

    plan = config.data_preparation
    stage = plan.regen
    revision = plan.target_revision
    generation = GenerationConfig(
        target_model_path=config.target.model_path,
        model_revision=revision if isinstance(revision, str) else json.dumps(revision),
        profile="qwen-dflash" if config.draft.algorithm == "dflash" else "deepseek-v4-dspark",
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


def _materialize(
    config: SpecforgeWorkflowConfig,
    source: Path,
    run: Path,
    destination: Path,
    tokenizer: Any,
    regen: dict | None,
    node_group: str | None,
) -> tuple[int, int]:
    from relax.backends.specforge.capture import capture_features
    from relax.backends.specforge.data.capture.preflight import validate_preformatted
    from relax.utils.replay.bundle import sha256_file

    plan = config.data_preparation
    target = json.loads((Path(config.target.model_path) / "config.json").read_text())
    draft = json.loads(Path(config.draft.config_path).read_text())
    digest = sha256_file(source)
    provenance = {
        "target": plan.target_revision,
        "draft": _fingerprint(draft),
        "source": {"path": str(source), "sha256": digest},
        "capture_max_length": config.capture.context_length,
        "enable_thinking": plan.enable_thinking,
        "input_format": "preformatted",
    }
    if config.capture.num_samples is not None:
        provenance["num_samples"] = config.capture.num_samples
    if regen:
        if digest != regen["output_sha256"]:
            raise ValueError("regen output changed before capture")
        provenance["regen"] = _fingerprint({"run": regen["run_fingerprint"], "sha256": digest})
    else:
        provenance["tokenizer"] = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
        provenance["target_config"] = _fingerprint(target)

    manifest_path = destination / "features_manifest.json"
    if destination.exists():
        if destination.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"existing features lack a capture manifest: {destination}")
        manifest = json.loads(manifest_path.read_text())
        if manifest["provenance"] != provenance:
            raise ValueError("cached features do not match this input, target or draft; choose a new output directory")
        features = feature_metadata(destination, config.capture.aux_layer_ids)
        if features != manifest["features"]:
            raise ValueError("cached feature files changed since capture completed")
        context = manifest.get("capture_max_length", config.capture.context_length)
        if not isinstance(context, int) or context < 1:
            raise ValueError("cached features lack the resolved capture length")
    else:
        report = validate_preformatted(
            str(source), tokenizer, limit=config.capture.num_samples, max_length=config.capture.context_length
        )
        context = config.capture.context_length or report["max_tokens"]
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temp:
            work = Path(temp)
            output = work / "features"
            output.mkdir()
            capture_features(config, source, work, output, report, target["model_type"], node_group)
            if not regen and sha256_file(source) != digest:
                raise ValueError("rendered input changed during capture")
            features = feature_metadata(output, config.capture.aux_layer_ids)
            atomic_jsonl(
                output / manifest_path.name,
                iter(
                    [
                        {
                            "owner": str(run),
                            "provenance": provenance,
                            "features": features,
                            "capture_max_length": context,
                        }
                    ]
                ),
            )
            output.rename(destination)
    record = {
        "path": str(destination),
        **features,
        "capture_max_length": context,
        "target": _fingerprint(target),
        "draft": provenance["draft"],
    }
    if regen:
        record["regen"] = provenance["regen"]
    saved = run / "features.json"
    if config.training.resume_from and saved.is_file():
        previous = json.loads(saved.read_text())
        previous.setdefault("capture_max_length", config.capture.context_length)
        if previous != record:
            raise ValueError("target, draft or features changed since the saved training run")
    atomic_jsonl(saved, iter([record]))
    return features["max_length"], context


def prepare_features(workflow: dict, *, node_group: str | None = None) -> None:
    """Resolve data lengths in the actual workflow only after complete feature publication."""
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
    tokenizer = AutoTokenizer.from_pretrained(config.target.model_path, trust_remote_code=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("capture supervision requires a fast tokenizer")

    with _interruptible(), _lock(dest.with_name(f".{dest.name}.lock"), fcntl.LOCK_EX):
        regen = None
        if plan.regen:
            logger.info("speculative phase=regen")
            regen = _regenerate(config, source, run, tokenizer, node_group)
            source = Path(regen["output_path"])
        logger.info("speculative phase=capture")
        with _lock(source.with_name(f".{source.name}.lock"), fcntl.LOCK_SH) if regen else nullcontext():
            length, context = _materialize(config, source, run, dest, tokenizer, regen, node_group)
        workflow["data"].update(hidden_states_path=str(dest), max_length=length)
        workflow["capture"]["context_length"] = context
        workflow.pop("data_preparation")
        logger.info(f"SpecForge features ready at {dest}: training length {length}, capture length {context}")
