# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validation for native Megatron-FSDP pipeline checkpoints."""


def check_fsdp_pp_checkpoint_support(args) -> None:
    """Validate a native checkpoint operation against the image's FSDP PP
    support."""
    if not getattr(args, "use_megatron_fsdp", False):
        return
    if getattr(args, "pipeline_model_parallel_size", 1) <= 1:
        return
    if getattr(args, "ckpt_format", None) != "fsdp_dtensor":
        return
    if (getattr(args, "virtual_pipeline_model_parallel_size", None) or 1) > 1:
        raise RuntimeError(
            "[Relax] --ckpt-format fsdp_dtensor with --use-megatron-fsdp, "
            "--pipeline-model-parallel-size > 1, and virtual pipeline parallelism "
            "(--num-virtual-stages-per-pipeline-rank / --virtual-pipeline-model-parallel-size) "
            "is not supported: the global-layer-numbering patch only handles one model chunk "
            "per rank. Drop VPP, or disable native Megatron checkpoint load/save for a smoke test."
        )
