# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CLI arguments for standalone EAGLE-3 draft training.

Kept dependency-light (standard library only) so both ``relax/utils/arguments``
and the standalone ``relax/entrypoints/train_draft.py`` can register and
validate the same option schema without importing the RL stack.
"""

from __future__ import annotations

import argparse
import math
from typing import Any


DRAFT_ALGORITHMS = ("none", "eagle3")
DRAFT_TRAIN_BACKENDS = ("local",)
EAGLE3_FEATURE_SOURCES = ("tq", "debug")
EAGLE3_LOSS_TYPES = ("forward_kl", "lk_alpha", "lk_lambda")
EAGLE3_TARGET_CACHES = ("lazy", "logits")
DEFAULT_TTT_LENGTH = 3
DEFAULT_PLOSS_WEIGHTS = (1.0, 0.8, 0.64)
DEFAULT_STREAM_PARTITION = "eagle3_features"
DEFAULT_PREFETCH_DEPTH = 1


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


def add_draft_training_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register EAGLE-3 draft training flags on ``parser``."""

    parser.add_argument(
        "--draft-algorithm",
        choices=DRAFT_ALGORITHMS,
        default="none",
        help="Standalone draft training algorithm. 'none' disables draft mode.",
    )
    parser.add_argument(
        "--draft-train-backend",
        choices=DRAFT_TRAIN_BACKENDS,
        default="local",
        help=(
            "Draft training backend. 'local' runs the single-process PyTorch trainer; "
            "the FSDP2 draft backend will be added behind this flag."
        ),
    )
    parser.add_argument(
        "--draft-target-checkpoint",
        type=str,
        default=None,
        help="Target HF checkpoint directory; also defines the feature identity contract.",
    )
    parser.add_argument(
        "--draft-freeze-lm-head",
        action="store_true",
        default=False,
        help=(
            "Seed the draft lm_head from the target checkpoint and keep it frozen. "
            "Draft token embeddings are always seeded from the target and frozen."
        ),
    )
    parser.add_argument(
        "--eagle3-feature-source",
        choices=EAGLE3_FEATURE_SOURCES,
        default="tq",
        help="Feature source: 'tq' (online TransferQueue, planned) or 'debug' (local fixture directory).",
    )
    parser.add_argument(
        "--eagle3-debug-feature-dir",
        type=str,
        default=None,
        help="Debug feature fixture directory read when --eagle3-feature-source=debug.",
    )
    parser.add_argument(
        "--eagle3-stream-partition",
        type=str,
        default=DEFAULT_STREAM_PARTITION,
        help="TransferQueue partition name for online feature streaming.",
    )
    parser.add_argument(
        "--eagle3-prefetch-depth",
        type=_positive_int,
        default=DEFAULT_PREFETCH_DEPTH,
        help="Number of feature batches to prefetch from the online stream.",
    )
    parser.add_argument(
        "--eagle3-buffer-samples",
        type=_positive_int,
        default=None,
        help="In-flight feature buffer size in samples; defaults to a budget derived from the buffer formula.",
    )
    parser.add_argument(
        "--eagle3-materialize-debug",
        type=_nonnegative_int,
        default=0,
        help="Additionally dump N samples as a local debug fixture while streaming online features.",
    )
    parser.add_argument(
        "--eagle3-aux-layer-ids",
        nargs="+",
        type=_nonnegative_int,
        default=None,
        help="Target layer ids captured for EAGLE-3. Defaults to [1, L//2-1, L-4] derived from the target config.",
    )
    parser.add_argument(
        "--eagle3-ttt-length",
        type=_positive_int,
        default=DEFAULT_TTT_LENGTH,
        help="Number of recurrent TTT prediction depths.",
    )
    parser.add_argument(
        "--eagle3-ploss-weights",
        nargs="+",
        type=float,
        default=list(DEFAULT_PLOSS_WEIGHTS),
        help="Per-depth loss weights; length must equal --eagle3-ttt-length.",
    )
    parser.add_argument(
        "--eagle3-loss-type",
        choices=EAGLE3_LOSS_TYPES,
        default="forward_kl",
        help="EAGLE-3 distillation objective.",
    )
    parser.add_argument(
        "--eagle3-lk-eta",
        type=float,
        default=3.0,
        help="Schedule eta for lk_lambda: lambda = exp(-eta * mean_acceptance_rate).",
    )
    parser.add_argument(
        "--eagle3-target-cache",
        choices=EAGLE3_TARGET_CACHES,
        default="logits",
        help="Teacher cache mode: 'logits' reuses projected teacher logits across depths; 'lazy' keeps hidden states.",
    )
    parser.add_argument(
        "--draft-vocab-size",
        type=_positive_int,
        default=None,
        help="Draft vocabulary size; must currently equal the target vocabulary.",
    )
    return parser


def _draft_option_non_default(args: argparse.Namespace) -> list[str]:
    defaults: list[tuple[str, Any]] = [
        ("draft_train_backend", "local"),
        ("draft_target_checkpoint", None),
        ("draft_freeze_lm_head", False),
        ("eagle3_feature_source", "tq"),
        ("eagle3_debug_feature_dir", None),
        ("eagle3_stream_partition", DEFAULT_STREAM_PARTITION),
        ("eagle3_prefetch_depth", DEFAULT_PREFETCH_DEPTH),
        ("eagle3_buffer_samples", None),
        ("eagle3_materialize_debug", 0),
        ("eagle3_aux_layer_ids", None),
        ("eagle3_ttt_length", DEFAULT_TTT_LENGTH),
        ("eagle3_ploss_weights", None),
        ("eagle3_loss_type", "forward_kl"),
        ("eagle3_lk_eta", 3.0),
        ("eagle3_target_cache", "logits"),
        ("draft_vocab_size", None),
    ]
    changed: list[str] = []
    for name, default in defaults:
        value = getattr(args, name, default)
        if name == "eagle3_ploss_weights":
            if value is not None and tuple(float(weight) for weight in value) != DEFAULT_PLOSS_WEIGHTS:
                changed.append("--eagle3-ploss-weights")
            continue
        if value != default:
            changed.append("--" + name.replace("_", "-"))
    return changed


def normalize_draft_training_args(args: argparse.Namespace) -> argparse.Namespace:
    """Validate and normalize draft options; fail closed on unsupported combinations."""

    algorithm = getattr(args, "draft_algorithm", "none")
    if algorithm not in DRAFT_ALGORITHMS:
        raise ValueError(f"Unknown --draft-algorithm={algorithm!r}; expected one of {list(DRAFT_ALGORITHMS)}")
    if algorithm == "none":
        changed = _draft_option_non_default(args)
        if changed:
            raise ValueError("Draft options require --draft-algorithm eagle3: " + ", ".join(changed))
        return args

    backend = getattr(args, "draft_train_backend", "local")
    if backend not in DRAFT_TRAIN_BACKENDS:
        raise ValueError(f"Unknown --draft-train-backend={backend!r}; expected one of {list(DRAFT_TRAIN_BACKENDS)}")
    if backend != "local":
        raise NotImplementedError(f"--draft-train-backend={backend!r} is not implemented yet")

    for flag in ("fully_async", "hybrid", "enable_mtp_training", "mtp_only_training"):
        if getattr(args, flag, False):
            raise ValueError(f"--draft-algorithm eagle3 cannot be combined with --{flag.replace('_', '-')}")
    if getattr(args, "lora_rank", 0):
        raise ValueError("--draft-algorithm eagle3 cannot be combined with LoRA (--lora-rank)")

    target_checkpoint = getattr(args, "draft_target_checkpoint", None)
    if not isinstance(target_checkpoint, str) or not target_checkpoint:
        raise ValueError("--draft-algorithm eagle3 requires --draft-target-checkpoint")

    feature_source = getattr(args, "eagle3_feature_source", "tq")
    if feature_source not in EAGLE3_FEATURE_SOURCES:
        raise ValueError(
            f"Unknown --eagle3-feature-source={feature_source!r}; expected one of {list(EAGLE3_FEATURE_SOURCES)}"
        )
    if feature_source == "tq":
        raise NotImplementedError(
            "Online TransferQueue feature source is not implemented yet; "
            "use --eagle3-feature-source debug with --eagle3-debug-feature-dir"
        )
    debug_dir = getattr(args, "eagle3_debug_feature_dir", None)
    if not isinstance(debug_dir, str) or not debug_dir:
        raise ValueError("--eagle3-feature-source debug requires --eagle3-debug-feature-dir")

    materialize_debug = getattr(args, "eagle3_materialize_debug", 0)
    if materialize_debug < 0:
        raise ValueError(f"--eagle3-materialize-debug must be >= 0, got {materialize_debug}")
    if materialize_debug > 0:
        raise NotImplementedError("--eagle3-materialize-debug is not implemented yet")

    ttt_length = getattr(args, "eagle3_ttt_length", DEFAULT_TTT_LENGTH)
    if isinstance(ttt_length, bool) or not isinstance(ttt_length, int) or ttt_length < 1:
        raise ValueError(f"--eagle3-ttt-length must be >= 1, got {ttt_length!r}")
    raw_weights = getattr(args, "eagle3_ploss_weights", None)
    weights = (
        tuple(0.8**index for index in range(ttt_length))
        if raw_weights is None
        else tuple(float(weight) for weight in raw_weights)
    )
    if len(weights) != ttt_length:
        raise ValueError(
            f"--eagle3-ploss-weights must have {ttt_length} values to match --eagle3-ttt-length, got {len(weights)}"
        )
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError(f"--eagle3-ploss-weights must be finite and positive, got {weights!r}")
    args.eagle3_ploss_weights = weights

    loss_type = getattr(args, "eagle3_loss_type", "forward_kl")
    if loss_type not in EAGLE3_LOSS_TYPES:
        raise ValueError(f"Unknown --eagle3-loss-type={loss_type!r}; expected one of {list(EAGLE3_LOSS_TYPES)}")
    lk_eta = getattr(args, "eagle3_lk_eta", 3.0)
    if not math.isfinite(lk_eta) or lk_eta <= 0:
        raise ValueError(f"--eagle3-lk-eta must be finite and positive, got {lk_eta!r}")

    target_cache = getattr(args, "eagle3_target_cache", "logits")
    if target_cache not in EAGLE3_TARGET_CACHES:
        raise ValueError(
            f"Unknown --eagle3-target-cache={target_cache!r}; expected one of {list(EAGLE3_TARGET_CACHES)}"
        )

    aux_layer_ids = getattr(args, "eagle3_aux_layer_ids", None)
    if aux_layer_ids is not None:
        if len(aux_layer_ids) == 0:
            raise ValueError("--eagle3-aux-layer-ids must not be empty")
        if len(set(aux_layer_ids)) != len(aux_layer_ids):
            raise ValueError(f"--eagle3-aux-layer-ids must be unique, got {aux_layer_ids!r}")
        if any(layer_id < 0 for layer_id in aux_layer_ids):
            raise ValueError(f"--eagle3-aux-layer-ids must be non-negative, got {aux_layer_ids!r}")
        args.eagle3_aux_layer_ids = tuple(aux_layer_ids)

    draft_vocab_size = getattr(args, "draft_vocab_size", None)
    if draft_vocab_size is not None and draft_vocab_size <= 0:
        raise ValueError(f"--draft-vocab-size must be positive, got {draft_vocab_size}")
    return args
