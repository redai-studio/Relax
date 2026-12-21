# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate, publish and reuse captured hidden states."""

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from examples.specforge.config import SpecforgeWorkflowConfig
from examples.specforge.data.io import atomic_jsonl


def _fingerprint(value: object) -> str:
    # Keep the identity used by already published QS feature manifests.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def feature_metadata(root: Path, layer_ids: list[int]) -> dict:
    """Inspect every format consumed by the offline reader without loading
    tensors."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    signature = []
    longest = 0
    records = (
        Path(directory) / name
        for directory, _, names in os.walk(root)
        for name in names
        if name.endswith((".ckpt", ".ckpt.gz"))
    )
    with FakeTensorMode():
        for path in sorted(records):
            opener = gzip.open if path.name.endswith(".ckpt.gz") else open
            with opener(path, "rb") as stream:
                ids = torch.load(stream, map_location="cpu", weights_only=True)["input_ids"]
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


def materialize_features(
    config: SpecforgeWorkflowConfig,
    source: Path,
    run: Path,
    destination: Path,
    tokenizer: Any,
    regen: dict | None,
    node_group: str | None,
) -> tuple[int, int]:
    from examples.specforge.data.capture.driver import capture_features
    from examples.specforge.data.capture.preflight import validate_preformatted
    from examples.specforge.relax_adapter.rendering import tokenizer_digest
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
        provenance["tokenizer"] = tokenizer_digest(tokenizer, config.target.model_path)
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
