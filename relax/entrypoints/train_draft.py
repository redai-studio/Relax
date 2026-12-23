# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Standalone entrypoint for EAGLE-3 draft training (debug feature source).

This first slice runs the full local loop on a debug feature fixture:
contract validation -> draft model + TTT loss -> optimizer updates -> export a
standalone draft asset. Online TransferQueue feature streaming will reuse the
same model, loss and export components.
"""

from __future__ import annotations

import argparse

import torch

from relax.engine.draft.arguments import add_draft_training_arguments, normalize_draft_training_args
from relax.engine.draft.dataset import DebugFeatureDataset
from relax.engine.draft.export import export_draft_asset
from relax.engine.draft.feature_contract import FeatureContract, hash_target_checkpoint
from relax.engine.draft.init_weights import seed_draft_model_from_target
from relax.engine.draft.target_weights import load_target_lm_head
from relax.engine.draft.trainer import run_local_draft_training
from relax.models.eagle3.config import Eagle3DraftConfig
from relax.models.eagle3.loss import Eagle3TTTModel
from relax.models.eagle3.model import Eagle3DraftModel
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Relax standalone EAGLE-3 draft training")
    add_draft_training_arguments(parser)
    parser.add_argument(
        "--draft-config",
        type=str,
        default=None,
        help="Optional draft config JSON; derived from --draft-target-checkpoint when omitted.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for the exported draft asset.")
    parser.add_argument("--num-steps", type=_positive_int, default=1, help="Optimizer steps to run.")
    parser.add_argument("--batch-size", type=_positive_int, default=1, help="Feature samples per optimizer step.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="AdamW learning rate.")
    parser.add_argument("--log-interval", type=_positive_int, default=1, help="Steps between metric logs.")
    parser.add_argument("--seed", type=int, default=42, help="Torch RNG seed.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for local draft training.")
    return parser


def _resolve_draft_config(args: argparse.Namespace) -> Eagle3DraftConfig:
    if args.draft_config:
        config = Eagle3DraftConfig.from_json(args.draft_config)
        if args.eagle3_aux_layer_ids is not None and tuple(args.eagle3_aux_layer_ids) != config.target_layer_ids:
            raise ValueError(
                "--eagle3-aux-layer-ids does not match target_layer_ids in --draft-config: "
                f"{tuple(args.eagle3_aux_layer_ids)} != {config.target_layer_ids}"
            )
        return config
    return Eagle3DraftConfig.from_target_checkpoint(
        args.draft_target_checkpoint,
        target_layer_ids=args.eagle3_aux_layer_ids,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    normalize_draft_training_args(args)
    if args.draft_algorithm != "eagle3":
        parser.error("--draft-algorithm eagle3 is required")

    dataset = DebugFeatureDataset(args.eagle3_debug_feature_dir)
    config = _resolve_draft_config(args)
    if args.draft_vocab_size is not None and args.draft_vocab_size != config.vocab_size:
        raise ValueError(
            f"--draft-vocab-size={args.draft_vocab_size} must equal target vocab_size={config.vocab_size}; "
            "pruned draft vocabulary is not supported yet"
        )
    expected_contract = FeatureContract(
        target_checkpoint_hash=hash_target_checkpoint(args.draft_target_checkpoint),
        target_layer_ids=config.target_layer_ids,
        target_hidden_size=config.target_hidden_size,
        num_aux_hidden_states=config.num_aux_hidden_states,
        dtype=dataset.contract.dtype,
        teacher_hidden_normed=True,
    )
    dataset.contract.assert_compatible(expected_contract)

    target_lm_head = dataset.target_lm_head()
    if target_lm_head is None:
        target_lm_head = load_target_lm_head(args.draft_target_checkpoint)
    expected_head_shape = (config.vocab_size, config.target_hidden_size)
    if tuple(target_lm_head.shape) != expected_head_shape:
        raise ValueError(f"target_lm_head shape {tuple(target_lm_head.shape)} != expected {expected_head_shape}")

    device = torch.device(args.device)
    draft_model = Eagle3DraftModel(config)
    seed_result = seed_draft_model_from_target(
        draft_model,
        args.draft_target_checkpoint,
        freeze_lm_head=args.draft_freeze_lm_head,
    )
    logger.info(
        "Seeded draft model from target checkpoint: embedding_frozen=%s lm_head_frozen=%s",
        seed_result["embedding_frozen"],
        seed_result["lm_head_frozen"],
    )
    ttt_model = Eagle3TTTModel(
        draft_model,
        ttt_length=args.eagle3_ttt_length,
        ploss_weights=args.eagle3_ploss_weights,
        loss_type=args.eagle3_loss_type,
        target_cache=args.eagle3_target_cache,
        lk_eta=args.eagle3_lk_eta,
    )
    logger.info(
        "Starting EAGLE-3 debug draft training: samples=%d steps=%d ttt_length=%d target_cache=%s device=%s",
        len(dataset),
        args.num_steps,
        args.eagle3_ttt_length,
        args.eagle3_target_cache,
        device,
    )
    history = run_local_draft_training(
        dataset,
        ttt_model,
        torch.from_numpy(target_lm_head),
        steps=args.num_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=device,
        seed=args.seed,
        log_interval=args.log_interval,
        log_fn=logger.info,
    )
    provenance = {
        "feature_contract": dataset.contract.to_dict(),
        "feature_contract_identity": dataset.contract.identity(),
        "ttt_length": args.eagle3_ttt_length,
        "ploss_weights": list(args.eagle3_ploss_weights),
        "loss_type": args.eagle3_loss_type,
        "lk_eta": args.eagle3_lk_eta,
        "target_cache": args.eagle3_target_cache,
        "num_steps": args.num_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "draft_freeze_lm_head": args.draft_freeze_lm_head,
        "embedding_frozen": seed_result["embedding_frozen"],
        "lm_head_frozen": seed_result["lm_head_frozen"],
        "final_loss": history[-1]["loss"] if history else None,
    }
    artifacts = export_draft_asset(draft_model, config, args.output_dir, provenance=provenance)
    logger.info("Exported EAGLE-3 draft asset: %s", ", ".join(str(path) for path in artifacts.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
