# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CLI: materialize EAGLE-3 debug features from a HuggingFace target checkpoint."""

from __future__ import annotations

import argparse

import torch

from relax.engine.draft.feature_extract import extract_eagle3_features, resolve_torch_dtype
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract EAGLE-3 debug features from a target HF checkpoint")
    parser.add_argument("--target-checkpoint", type=str, required=True, help="Target HF checkpoint directory.")
    parser.add_argument("--data-path", type=str, required=True, help="JSONL file with prompt/response or text fields.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for the debug feature fixture.")
    parser.add_argument(
        "--aux-layer-ids",
        nargs="+",
        type=_nonnegative_int,
        default=None,
        help="Target layer ids to capture; defaults to [1, L//2-1, L-4].",
    )
    parser.add_argument("--max-seq-length", type=_positive_int, default=1024, help="Maximum sequence length.")
    parser.add_argument("--max-samples", type=_positive_int, default=None, help="Maximum usable samples to extract.")
    parser.add_argument(
        "--contract-dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Stored feature dtype recorded in the feature contract.",
    )
    parser.add_argument("--append-eos", action="store_true", help="Append EOS to response tokens when missing.")
    parser.add_argument(
        "--model-dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="Target model dtype used for feature extraction.",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device; defaults to cuda when available.")
    parser.add_argument(
        "--shard-max-samples",
        type=_positive_int,
        default=64,
        help="Maximum samples per safetensors shard.",
    )
    parser.add_argument(
        "--store-lm-head",
        action="store_true",
        help="Also store target_lm_head in the fixture (off by default; training can load it from the target).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    result = extract_eagle3_features(
        args.target_checkpoint,
        args.data_path,
        output_dir=args.output_dir,
        aux_layer_ids=args.aux_layer_ids,
        max_seq_length=args.max_seq_length,
        max_samples=args.max_samples,
        contract_dtype=args.contract_dtype,
        append_eos=args.append_eos,
        device=device,
        model_dtype=resolve_torch_dtype(args.model_dtype),
        shard_max_samples=args.shard_max_samples,
        store_lm_head=args.store_lm_head,
        log_fn=logger.info,
    )
    logger.info(
        "Extracted EAGLE-3 features: %d written, %d skipped -> %s",
        result["written_samples"],
        result["skipped_samples"],
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
