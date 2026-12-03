# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Build the offline training configuration from the script's CLI groups."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


_CONFIG_FIELDS = {
    "run_id": "run.id",
    "specforge_tracking_jsonl": "tracking.jsonl_path",
    "specforge_attempt_id": "tracking.attempt_id",
    "output_dir": "run.output_dir",
    "stages": "run.stages",
    "nnodes": "topology.nnodes",
    "nproc_per_node": "topology.nproc_per_node",
    "master_port": "topology.master_port",
    "hf_checkpoint": "target.model_path",
    "target_dtype": "target.dtype",
    "embedding_key": "target.embedding_key",
    "lm_head_key": "target.lm_head_key",
    "mask_token_id": "target.mask_token_id",
    "trust_remote_code": "target.trust_remote_code",
    "draft_config": "draft.config_path",
    "draft_num_hidden_layers": "overrides.num_hidden_layers",
    "draft_block_size": "overrides.block_size",
    "draft_moe_intermediate_size": "overrides.moe_intermediate_size",
    "draft_intermediate_size": "overrides.intermediate_size",
    "draft_init": "draft.init",
    "draft_checkpoint": "draft.checkpoint_path",
    "main_proj_init": "draft.main_proj_init",
    "seed": "draft.seed",
    "hidden_states_path": "data.hidden_states_path",
    "is_preformatted": "data.is_preformatted",
    "max_length": "data.max_length",
    "chat_template": "data.chat_template",
    "num_epoch": "training.num_epochs",
    "max_steps": "training.max_steps",
    "batch_size": "training.batch_size",
    "num_anchors": "training.num_anchors",
    "loss_decay_gamma": "training.loss_decay_gamma",
    "objective_chunk_blocks": "training.objective_chunk_blocks",
    "accumulation_steps": "training.accumulation_steps",
    "lr": "training.learning_rate",
    "max_grad_norm": "training.max_grad_norm",
    "lr_warmup_ratio": "training.lr_warmup_ratio",
    "save_interval": "training.save_interval",
    "log_interval": "training.log_interval",
    "max_checkpoints": "training.max_checkpoints",
    "resume_from": "training.resume_from",
    "dataloader_num_workers": "training.dataloader_num_workers",
    "fsdp_sharding": "training.fsdp_sharding",
    "fsdp_no_sync_grad_accum": "training.fsdp_no_sync_grad_accum",
    "optimizer_cpu_offload": "training.optimizer_cpu_offload",
    "attention_backend": "training.attention_backend",
    "dspark_ce_loss_alpha": "training.dspark_ce_loss_alpha",
    "dspark_l1_loss_alpha": "training.dspark_l1_loss_alpha",
    "dspark_confidence_head_alpha": "training.dspark_confidence_head_alpha",
    "aux_layer_ids": "capture.aux_layer_ids",
    "context_length": "capture.context_length",
    "export_format": "export.format",
}


def _add_shared_argument(parser: argparse.ArgumentParser, *options: str, **kwargs: Any) -> None:
    """Reuse Relax fields while retaining DSpark's required flags and
    aliases."""
    action = parser._option_string_actions.get(options[0])
    if action is None:
        parser.add_argument(*options, **kwargs)
        return
    action.required = kwargs.get("required", False)
    for option in options:
        if option not in action.option_strings:
            if option in parser._option_string_actions:
                raise ValueError(f"conflicting DSpark option: {option}")
            action.option_strings.append(option)
            parser._option_string_actions[option] = action


def add_dspark_arguments(
    parser: argparse.ArgumentParser, *, ray_managed: bool = True, algorithm: str = "dspark"
) -> argparse.ArgumentParser:
    """Register DSpark options on either Relax's parser or the standalone
    CLI."""
    parser.add_argument("--path-base-dir", help="Resolve relative paths against the submit directory.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--specforge-tracking-jsonl")
    parser.add_argument("--specforge-attempt-id")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stages", nargs="+", required=True)
    parser.add_argument("--nnodes", type=int, required=not ray_managed)
    parser.add_argument("--nproc-per-node", type=int, default=8)
    parser.add_argument("--master-port", type=int)
    _add_shared_argument(parser, "--hf-checkpoint", required=True)
    parser.add_argument("--target-dtype", required=True)
    parser.add_argument("--embedding-key", required=True)
    parser.add_argument("--lm-head-key", required=True)
    parser.add_argument("--mask-token-id", type=int, required=True)
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction)
    parser.add_argument("--draft-config", required=True)
    parser.add_argument("--draft-num-hidden-layers", type=int)
    parser.add_argument("--draft-block-size", type=int)
    parser.add_argument("--draft-moe-intermediate-size", type=int)
    parser.add_argument("--draft-intermediate-size", type=int)
    parser.add_argument("--draft-init", required=True)
    parser.add_argument("--draft-checkpoint")
    parser.add_argument("--main-proj-init", required=True)
    _add_shared_argument(parser, "--seed", type=int, required=True)
    parser.add_argument("--specforge-data-plan", help="JSON file with data_preparation and optional capture settings")
    parser.add_argument("--hidden-states-path", required=True)
    parser.add_argument("--is-preformatted", action=argparse.BooleanOptionalAction)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--chat-template", required=True)
    _add_shared_argument(parser, "--num-epoch", "--num-epochs", type=int, required=True)
    parser.add_argument(
        "--max-steps", type=int, help="Optimizer-step limit; omitted: use all complete offline accumulation windows."
    )
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-anchors", type=int)
    parser.add_argument("--loss-decay-gamma", type=float)
    parser.add_argument("--objective-chunk-blocks", type=int, default=128)
    parser.add_argument("--accumulation-steps", type=int, required=True)
    _add_shared_argument(parser, "--lr", type=float, required=True)
    parser.add_argument("--max-grad-norm", type=float, required=True)
    parser.add_argument("--lr-warmup-ratio", type=float, required=True)
    _add_shared_argument(parser, "--save-interval", type=int, required=True)
    parser.add_argument("--log-interval", type=int, required=True)
    parser.add_argument("--max-checkpoints", type=int, required=True)
    parser.add_argument("--resume-from")
    parser.add_argument("--dataloader-num-workers", type=int, required=True)
    parser.add_argument("--fsdp-sharding", required=True)
    parser.add_argument("--fsdp-no-sync-grad-accum", action=argparse.BooleanOptionalAction)
    parser.add_argument("--optimizer-cpu-offload", action=argparse.BooleanOptionalAction)
    parser.add_argument("--attention-backend", required=True)
    parser.add_argument("--dspark-ce-loss-alpha", type=float, required=True)
    parser.add_argument("--dspark-l1-loss-alpha", type=float, required=True)
    parser.add_argument("--dspark-confidence-head-alpha", type=float, required=True)
    parser.add_argument("--aux-layer-ids", nargs="+", type=int, required=True)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--export-format", choices=("hf", "sglang", "official_bundle"))
    if algorithm == "dflash":
        defaults = {
            "target_dtype": "bfloat16",
            "embedding_key": None,
            "lm_head_key": "lm_head.weight",
            "mask_token_id": None,
            "draft_init": "random",
            "main_proj_init": None,
            "attention_backend": "flex_attention",
            "dspark_ce_loss_alpha": None,
            "dspark_l1_loss_alpha": None,
            "dspark_confidence_head_alpha": None,
            "aux_layer_ids": None,
            "export_format": "hf",
        }
        for action in parser._actions:
            if action.dest in defaults:
                action.required = False
                action.default = defaults[action.dest]
    return parser


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Config-factory hook used by Relax only when this factory is selected."""
    return add_dspark_arguments(parser)


def build_config(
    argv: Sequence[str] | argparse.Namespace | None = None, *, role_args: argparse.Namespace | None = None
) -> dict[str, Any]:
    """Accept Relax's parsed Namespace or argv from the standalone config
    CLI."""
    if isinstance(argv, argparse.Namespace):
        return build_dspark_config_from_args(argv, role_args=role_args)
    parser = add_dspark_arguments(
        argparse.ArgumentParser(description=__doc__, allow_abbrev=False), ray_managed=role_args is not None
    )
    args = parser.parse_args(argv)
    return build_dspark_config_from_args(args, role_args=role_args)


def build_dspark_config_from_args(
    args: argparse.Namespace, *, role_args: argparse.Namespace | None = None, algorithm: str = "dspark"
) -> dict[str, Any]:
    """Map only DSpark fields from the shared Namespace into its workflow."""
    from relax.backends.specforge.draft_config import load_draft_config, resolve_draft_config
    from relax.backends.specforge.schema import SpecforgeWorkflowConfig

    path_base_dir = Path(args.path_base_dir or Path.cwd()).expanduser().resolve()

    config: dict[str, Any] = {"mode": "offline", "draft": {"algorithm": algorithm}}
    for key, destination in _CONFIG_FIELDS.items():
        value = getattr(args, key)
        if value is not None:
            section, field = destination.split(".")
            config.setdefault(section, {})[field] = value

    if getattr(args, "specforge_data_plan", None):
        plan = json.loads((path_base_dir / args.specforge_data_plan).read_text())
        if not isinstance(plan, dict) or set(plan) - {"data_preparation", "capture"} or "data_preparation" not in plan:
            raise ValueError("expected data_preparation and optional capture in --specforge-data-plan")
        config["data_preparation"] = dict(plan["data_preparation"])
        source = Path(config["data_preparation"]["source"]).expanduser()
        config["data_preparation"]["source"] = str((path_base_dir / source).resolve())
        config.setdefault("capture", {}).update(plan.get("capture", {}))

    if role_args is not None:
        total_gpus = role_args.resource["draft"][1]
        topology = config["topology"]
        nproc_per_node = topology["nproc_per_node"]
        if total_gpus <= 0 or nproc_per_node <= 0:
            raise ValueError("--resource GPU count and --nproc-per-node must be positive")
        nproc_per_node = min(nproc_per_node, total_gpus)
        if total_gpus % nproc_per_node:
            raise ValueError("--resource GPU count must be divisible by --nproc-per-node")
        nnodes = total_gpus // nproc_per_node
        if "nnodes" in topology and topology["nnodes"] != nnodes:
            raise ValueError("--nnodes conflicts with the topology derived from --resource and --nproc-per-node")
        topology.update(nnodes=nnodes, nproc_per_node=nproc_per_node)

    overrides = config.pop("overrides", {})
    alias = overrides.pop("intermediate_size", None) if algorithm == "dspark" else None
    if alias is not None:
        if "moe_intermediate_size" in overrides and overrides["moe_intermediate_size"] != alias:
            raise ValueError("--draft-intermediate-size conflicts with --draft-moe-intermediate-size")
        overrides["moe_intermediate_size"] = alias

    # Subprocesses may use a different working directory from the submit host.
    for section, field in (
        ("run", "output_dir"),
        ("target", "model_path"),
        ("draft", "config_path"),
        ("draft", "checkpoint_path"),
        ("data", "hidden_states_path"),
        ("training", "resume_from"),
    ):
        if config[section].get(field):
            config[section][field] = str((path_base_dir / Path(config[section][field]).expanduser()).resolve())

    if config.get("tracking", {}).get("jsonl_path"):
        config["tracking"]["jsonl_path"] = str(
            (path_base_dir / Path(config["tracking"]["jsonl_path"]).expanduser()).resolve()
        )

    if algorithm == "dflash":
        draft_config = load_draft_config(config["draft"]["config_path"])
        config.setdefault("capture", {}).setdefault("aux_layer_ids", draft_config["dflash_config"]["target_layer_ids"])
        with open(Path(config["target"]["model_path"]) / "config.json") as stream:
            model_type = json.load(stream).get("model_type")
        config["target"].setdefault(
            "embedding_key",
            "model.language_model.embed_tokens.weight"
            if model_type in ("qwen3_5", "qwen3_5_moe")
            else "model.embed_tokens.weight",
        )

    # Validate without serializing defaults: an absent master_port lets Ray pick
    # a free port, whereas TopologyConfig's default 29500 is for manual launches.
    SpecforgeWorkflowConfig.model_validate(config, context={"ray_managed": True})
    config["draft"]["config_path"] = resolve_draft_config(
        config["draft"]["config_path"], config["run"]["output_dir"], overrides
    )
    return {"specforge_workflow": config}
