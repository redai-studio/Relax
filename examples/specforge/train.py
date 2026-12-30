# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run an offline DFlash or DSpark workflow as one Ray Job."""

import argparse
import copy
import json
import os
from collections.abc import Sequence
from pathlib import Path

import yaml

from .config import SpecforgeWorkflowConfig
from .training.draft_config import load_draft_config, resolve_draft_config, validate_draft_compatibility


# One mapping serves the model launchers and CLI overrides to a YAML recipe.
_OPTIONS = {
    "run-id": ("run.id", str),
    "specforge-tracking-jsonl": ("tracking.jsonl_path", str),
    "specforge-attempt-id": ("tracking.attempt_id", str),
    "output-dir": ("run.output_dir", str),
    "stages": ("run.stages", list[str]),
    "nnodes": ("topology.nnodes", int),
    "nproc-per-node": ("topology.nproc_per_node", int),
    "master-port": ("topology.master_port", int),
    "hf-checkpoint": ("target.model_path", str),
    "target-dtype": ("target.dtype", str),
    "embedding-key": ("target.embedding_key", str),
    "lm-head-key": ("target.lm_head_key", str),
    "mask-token-id": ("target.mask_token_id", int),
    "trust-remote-code": ("target.trust_remote_code", bool),
    "draft-config": ("draft.config_path", str),
    "draft-num-hidden-layers": ("overrides.num_hidden_layers", int),
    "draft-block-size": ("overrides.block_size", int),
    "draft-moe-intermediate-size": ("overrides.moe_intermediate_size", int),
    "draft-intermediate-size": ("overrides.intermediate_size", int),
    "draft-init": ("draft.init", str),
    "draft-checkpoint": ("draft.checkpoint_path", str),
    "main-proj-init": ("draft.main_proj_init", str),
    "seed": ("draft.seed", int),
    "hidden-states-path": ("data.hidden_states_path", str),
    "is-preformatted": ("data.is_preformatted", bool),
    "max-length": ("data.max_length", int),
    "chat-template": ("data.chat_template", str),
    "num-epoch": ("training.num_epochs", int),
    "max-steps": ("training.max_steps", int),
    "batch-size": ("training.batch_size", int),
    "num-anchors": ("training.num_anchors", int),
    "loss-decay-gamma": ("training.loss_decay_gamma", float),
    "objective-chunk-blocks": ("training.objective_chunk_blocks", int),
    "accumulation-steps": ("training.accumulation_steps", int),
    "lr": ("training.learning_rate", float),
    "max-grad-norm": ("training.max_grad_norm", float),
    "lr-warmup-ratio": ("training.lr_warmup_ratio", float),
    "save-interval": ("training.save_interval", int),
    "log-interval": ("training.log_interval", int),
    "max-checkpoints": ("training.max_checkpoints", int),
    "resume-from": ("training.resume_from", str),
    "dataloader-num-workers": ("training.dataloader_num_workers", int),
    "fsdp-sharding": ("training.fsdp_sharding", str),
    "fsdp-no-sync-grad-accum": ("training.fsdp_no_sync_grad_accum", bool),
    "optimizer-cpu-offload": ("training.optimizer_cpu_offload", bool),
    "attention-backend": ("training.attention_backend", str),
    "dspark-ce-loss-alpha": ("training.dspark_ce_loss_alpha", float),
    "dspark-l1-loss-alpha": ("training.dspark_l1_loss_alpha", float),
    "dspark-confidence-head-alpha": ("training.dspark_confidence_head_alpha", float),
    "aux-layer-ids": ("capture.aux_layer_ids", list[int]),
    "context-length": ("capture.context_length", int),
    "export-format": ("export.format", str),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="Offline workflow YAML or JSON")
    parser.add_argument("--algorithm", choices=("dspark", "dflash"))
    parser.add_argument("--total-gpus", type=int, help="Derive the node count from the available GPU quota")
    parser.add_argument("--path-base-dir", type=Path, default=Path.cwd(), help="Base for relative workflow paths")
    parser.add_argument(
        "--specforge-data-plan", type=Path, help="JSON containing data_preparation and capture overrides"
    )
    parser.add_argument("--enable-affinity", action=argparse.BooleanOptionalAction, default=True)
    for name, (_, kind) in _OPTIONS.items():
        flags = ["--" + name]
        if name == "num-epoch":
            flags.append("--num-epochs")
        if kind is bool:
            parser.add_argument(*flags, action=argparse.BooleanOptionalAction)
        elif kind in (list[int], list[str]):
            parser.add_argument(*flags, type=int if kind == list[int] else str, nargs="+")
        else:
            parser.add_argument(*flags, type=kind)
    return parser.parse_args(argv)


def resolve_workflow(args: argparse.Namespace) -> dict:
    """Translate CLI overrides, then resolve the shared workflow mapping."""
    base = args.path_base_dir.expanduser().resolve()
    workflow = {}
    if hasattr(args, "config"):
        recipe = args.config.expanduser()
        if not recipe.is_file():
            recipe = base / recipe
        document = yaml.safe_load(recipe.read_text())
        if not isinstance(document, dict):
            raise ValueError("--config must contain a workflow mapping")
        workflow = document.get("specforge_workflow", document)
        if not isinstance(workflow, dict):
            raise ValueError("specforge_workflow must contain a mapping")
    draft = workflow.setdefault("draft", {})
    if hasattr(args, "algorithm"):
        if "algorithm" in draft and draft["algorithm"] != args.algorithm:
            raise ValueError("--algorithm conflicts with the recipe")
        draft["algorithm"] = args.algorithm
    for name, (destination, _) in _OPTIONS.items():
        value = getattr(args, name.replace("-", "_"), None)
        if value is not None:
            section, key = destination.split(".")
            workflow.setdefault(section, {})[key] = value
    if hasattr(args, "specforge_data_plan"):
        plan = json.loads((base / args.specforge_data_plan).read_text())
        if not isinstance(plan, dict) or "data_preparation" not in plan or set(plan) - {"data_preparation", "capture"}:
            raise ValueError("data plan must contain data_preparation and optional capture")
        workflow["data_preparation"] = plan["data_preparation"]
        workflow.setdefault("capture", {}).update(plan.get("capture", {}))
    resolved = resolve_workflow_config(workflow, path_base_dir=base, total_gpus=getattr(args, "total_gpus", None))
    if hasattr(args, "total_gpus") and hasattr(args, "nnodes") and args.nnodes != resolved["topology"]["nnodes"]:
        raise ValueError("--nnodes conflicts with --total-gpus")
    return resolved


def resolve_workflow_config(
    workflow: dict,
    *,
    path_base_dir: Path | None = None,
    total_gpus: int | None = None,
) -> dict:
    """Resolve paths, topology and draft overrides for CLI and platform
    callers."""
    workflow = copy.deepcopy(workflow)
    base = (path_base_dir or Path.cwd()).expanduser().resolve()
    draft = workflow.setdefault("draft", {})
    if total_gpus is not None:
        topology = workflow.setdefault("topology", {})
        per_node = min(total_gpus, topology.get("nproc_per_node", 8))
        if per_node <= 0 or total_gpus % per_node:
            raise ValueError("--total-gpus must be positive and divisible by the effective --nproc-per-node")
        topology.update(nnodes=total_gpus // per_node, nproc_per_node=per_node)
    for section, key in (
        ("run", "output_dir"),
        ("target", "model_path"),
        ("target", "tokenizer_path"),
        ("draft", "config_path"),
        ("draft", "checkpoint_path"),
        ("data", "hidden_states_path"),
        ("data_preparation", "source"),
        ("training", "resume_from"),
        ("tracking", "jsonl_path"),
        ("export", "output_dir"),
    ):
        value = (workflow.get(section) or {}).get(key)
        if value:
            path = base / Path(value).expanduser()
            # A model preset travels in the Ray working_dir even when the submitter's checkout is local.
            if (
                key == "config_path"
                and not path.is_file()
                and Path(value).parts[:3] == ("examples", "specforge", "configs")
            ):
                path = Path(__file__).parent.joinpath(*Path(value).parts[2:])
            # Capture rejects a symlink destination before publishing atomically.
            workflow[section][key] = str(path.absolute() if key == "hidden_states_path" else path.resolve())
    regen = (workflow.get("data_preparation") or {}).get("regen")
    if regen and regen.get("encoding_path"):
        regen["encoding_path"] = str((base / Path(regen["encoding_path"]).expanduser()).resolve())

    overrides = workflow.pop("overrides", {})
    if draft.get("algorithm", "dspark") == "dspark":
        if (width := overrides.pop("intermediate_size", None)) is not None:
            if overrides.setdefault("moe_intermediate_size", width) != width:
                raise ValueError("conflicting DSpark intermediate-size overrides")
    else:
        if draft.get("checkpoint_path") and "config_path" not in draft:
            draft["config_path"] = str(Path(draft["checkpoint_path"]) / "config.json")
        if draft.get("config_path") and "aux_layer_ids" not in workflow.get("capture", {}):
            model = load_draft_config(draft["config_path"])
            workflow.setdefault("capture", {})["aux_layer_ids"] = model["dflash_config"]["target_layer_ids"]
    config = SpecforgeWorkflowConfig.model_validate(workflow, context={"ray_managed": True})
    draft["config_path"] = resolve_draft_config(config.draft.config_path, config.run.output_dir, overrides)
    config.draft.config_path = draft["config_path"]
    validate_draft_compatibility(config)
    return workflow


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    workflow = resolve_workflow(args)

    import ray

    from .data.pipeline import prepare_features
    from .relax_adapter.placement import train_on_nodes
    from .workflow import run_workflow

    group = os.environ.get("RELAX_INITIAL_NODE_GROUP") if args.enable_affinity else None
    ray.init(address="auto")
    try:
        run_workflow(workflow, node_group=group, prepare_features=prepare_features, train_on_nodes=train_on_nodes)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
