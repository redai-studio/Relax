# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CLI: evaluate acceptance metrics of an exported EAGLE-3 draft asset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from relax.engine.draft.evaluate import evaluate_eagle3_draft
from relax.engine.draft.feature_extract import resolve_torch_dtype
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate EAGLE-3 draft acceptance against a target HF checkpoint")
    parser.add_argument("--target-checkpoint", type=str, required=True, help="Target HF checkpoint directory.")
    parser.add_argument("--draft-asset", type=str, required=True, help="Exported draft asset directory.")
    parser.add_argument("--data-path", type=str, required=True, help="JSONL prompts with prompt or text fields.")
    parser.add_argument("--ttt-length", type=_positive_int, default=3, help="Draft proposal depth per round.")
    parser.add_argument("--max-new-tokens", type=_positive_int, default=16, help="Generated tokens per prompt.")
    parser.add_argument("--max-samples", type=_positive_int, default=None, help="Maximum prompts to evaluate.")
    parser.add_argument(
        "--model-dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="Target model dtype used during evaluation.",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device; defaults to cuda when available.")
    parser.add_argument("--metrics-out", type=str, default=None, help="Optional path to write metrics JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    metrics = evaluate_eagle3_draft(
        args.target_checkpoint,
        args.draft_asset,
        args.data_path,
        ttt_length=args.ttt_length,
        max_new_tokens=args.max_new_tokens,
        max_samples=args.max_samples,
        device=device,
        model_dtype=resolve_torch_dtype(args.model_dtype),
    )
    payload = metrics.to_dict()
    if args.metrics_out:
        output_path = Path(args.metrics_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(
        "EAGLE-3 draft acceptance: samples=%d accepted=%d/%d completion=%d rounds=%d "
        "micro_accept_rate=%.4f micro_accept_length=%.4f",
        metrics.samples,
        metrics.accepted_tokens,
        metrics.drafted_tokens,
        metrics.completion_tokens,
        metrics.verify_rounds,
        metrics.micro_accept_rate,
        metrics.micro_accept_length,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
