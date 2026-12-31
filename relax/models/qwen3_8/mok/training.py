# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bind the Qwen3.8 checkpoint, GDN and projection checks to the MoK training window."""

import os
from argparse import Namespace
from pathlib import Path
from typing import Any


def _bind_layers(args: Namespace, policy: Any) -> None:
    from megatron.core import parallel_state as ps

    from relax.backends.megatron.mok_nvfp4.training import bind_overlap, install_update_audit

    from .checkpoint import active_tape
    from .gdn_replay import GDNTrainingPath

    chunks = (policy.outer,)
    modules = policy.modules
    # The hybrid MTP stack starts its own layer numbering at zero.
    # Bind by expert identity so it cannot collide with decoder layer 0.
    targets = {}
    for chunk in chunks:
        for name, module in chunk.named_modules():
            mlp = getattr(module, "mlp", None)
            expert = getattr(mlp, "megakernel_experts", None)
            if expert is not None and hasattr(module, "self_attention"):
                targets[expert] = (module.self_attention, mlp, ".mtp." in name)
    projections = targets[modules[0]][0]._q38_projection_stats
    layers = []
    for i, module in enumerate(modules):
        attention, mlp, is_mtp = targets[module]
        if attention._q38_projection_stats is not projections:
            raise RuntimeError("Each pipeline stage must own one set of projection counters")
        linear = type(attention).__name__ == "GatedDeltaNet"
        if is_mtp != (i == len(projections.decoder_numbers)) or linear != (i in projections.gdn_indices):
            raise RuntimeError("Unexpected GDN/attention ordering for MoK replay")
        layers.append(mlp)
    bind_overlap(layers, active_tape)
    alignment = GDNTrainingPath(chunks, projections.gdn_indices)

    def finish_replay(rank: int, update: int, microbatches: int) -> dict:
        return dict(gdn_training_path=alignment.finish(rank, update, microbatches))

    def finish_projections(microbatches: int) -> dict:
        projection_counts = projections.take_counts()
        gdn = len(projections.gdn_indices)
        if projection_counts["completed"] != {"GDN": gdn * microbatches, "QSA": (len(modules) - gdn) * microbatches}:
            raise RuntimeError(f"Unexpected FP8 projection gradient coverage: {projection_counts}")
        return dict(
            precision="MoK NVFP4, GDN/QSA projections FP8, shared expert and QSA BF16",
            requested_mixed_policy=dict(
                attention_linear="fp8", shared_expert_linear="bf16", attention_qkv="bf16", indexer_qk="bf16"
            ),
            projection_join=projection_counts,
        )

    def discard_window() -> None:
        alignment.reset_window()
        projections.take_counts()

    install_update_audit(
        policy,
        Path(os.environ["QWEN38_RUN_DIR"]) / "mok-fsdp-audit",
        stage=dict(
            pp_rank=ps.get_pipeline_model_parallel_rank(),
            decoder_layer_numbers=projections.decoder_numbers,
            mtp_layers=int(bool(args.mtp_num_layers) and ps.is_pipeline_last_stage()),
        ),
        finish_replay=finish_replay,
        finish_projections=finish_projections,
        discard_window=discard_window,
    )


def before_step(
    args: Namespace, rollout_id: int, step_id: int, model: Any, optimizer: Any, opt_param_scheduler: Any
) -> None:
    from relax.backends.megatron.mok_nvfp4.fsdp.bootstrap import ensure_owner_policy
    from relax.backends.megatron.mok_nvfp4.fsdp.window import begin_update

    from .precision import MOK_TOPOLOGY

    policy = ensure_owner_policy(model, optimizer, expected_topology=MOK_TOPOLOGY)
    if policy.update_audit is None:
        policy.validate_before_step(policy.modules)
        _bind_layers(args, policy)
    begin_update(policy)
