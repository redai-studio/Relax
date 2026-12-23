# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Export and load standalone EAGLE-3 draft assets.

An exported asset contains the SGLang-compatible ``LlamaForCausalLMEagle3``
config, the draft weights and a provenance record identifying the target
feature contract that produced them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file

from relax.models.eagle3.config import Eagle3DraftConfig
from relax.models.eagle3.model import Eagle3DraftModel


EXPORT_FORMAT_VERSION = "relax-eagle3-draft-v1"
_CONFIG_FILENAME = "config.json"
_WEIGHTS_FILENAME = "model.safetensors"
_PROVENANCE_FILENAME = "eagle3_provenance.json"


def export_draft_asset(
    model: Eagle3DraftModel,
    config: Eagle3DraftConfig,
    output_dir: str | Path,
    *,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write config, weights and provenance for a standalone draft asset."""

    if not isinstance(config, Eagle3DraftConfig):
        raise TypeError(f"Expected Eagle3DraftConfig, got {type(config).__name__}")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    config_path = output_path / _CONFIG_FILENAME
    config.to_json(config_path)
    state_dict = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    weights_path = output_path / _WEIGHTS_FILENAME
    save_file(state_dict, str(weights_path))
    record: dict[str, Any] = {
        "format": EXPORT_FORMAT_VERSION,
        "config": config.to_dict(),
    }
    if provenance:
        record["provenance"] = provenance
    provenance_path = output_path / _PROVENANCE_FILENAME
    provenance_path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "config": config_path,
        "weights": weights_path,
        "provenance": provenance_path,
    }


def load_draft_asset(output_dir: str | Path) -> tuple[Eagle3DraftModel, Eagle3DraftConfig]:
    """Load an exported draft asset with strict state-dict validation."""

    root = Path(output_dir)
    config = Eagle3DraftConfig.from_json(root / _CONFIG_FILENAME)
    model = Eagle3DraftModel(config)
    state_dict = load_file(str(root / _WEIGHTS_FILENAME))
    model.load_state_dict(state_dict, strict=True)
    return model, config
