# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Build the Megatron actor environment shared by Qwen4 Hopper SFT recipes."""

from __future__ import annotations

import argparse
import json
import os
import sys


def context_parallel_env() -> dict[str, str]:
    return {
        "QWEN38_PLE_CPU_OFFLOAD": "1",
        "RELAX_QWEN38_PLE_SHARDED": "1",
        "INDEXER_ROPE_NEOX_STYLE": "0",
        # Hopper QSA: DoSA selection, grouped CP attention and CSR backward.
        "MCORE_QSA_SPARSE_BACKEND": "id_sparse",
        "RELAX_QWEN38_QSA_COMMUNITY_BACKEND": "mixed",
        "RELAX_QWEN38_QSA_CP": "1",
        "RELAX_QWEN38_QSA_MIXED_LONG_BACKEND": "grouped_cp",
        "RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD": "1",
        "RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K": "32",
        "RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES": "3",
        "RELAX_QWEN38_QSA_FUSED_SELECTOR": "0",
        "RELAX_QWEN38_QSA_FUSED_ATTENTION": "0",
        "RELAX_QWEN38_QSA_LOCAL_QUERY": "1",
        "RELAX_QWEN38_QSA_CPU_LAYOUT": "1",
        "RELAX_QWEN38_QSA_SPARSE_BLOCKMASK": "1",
        "RELAX_QWEN38_QSA_RECOMPUTE_REPLAY": "1",
        "RELAX_QWEN38_QSA_SELECTOR_BACKEND": "dosa",
        "QWEN38_DOSA_VARIANT": "boundary",
        "QWEN38_DOSA_INTERVAL_CONFIG": json.dumps(
            {
                "coarse_rows": 128,
                "coarse_keys": 128,
                "chunk_rows": 1024,
                "compact_tile": 1024,
                "refine_tile": 64,
                "capacity": 256,
                "half_scores": True,
                "boundary_reuse_topk": True,
            }
        ),
        "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
        "RELAX_QWEN38_HC_TRITON_MIX": "1",
        "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
        "RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG": "1",
        "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
        "CUBLASLT_HEURISTICS_CACHE_CAPACITY": "32768",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("16xh800", "32xh800", "text-256k"), required=True)
    args = parser.parse_args()

    if args.profile == "16xh800":
        env = {
            "QWEN38_PLE_CPU_OFFLOAD": "1",
            "MCORE_QSA_SPARSE_BACKEND": "flex",
            "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
            "INDEXER_ROPE_NEOX_STYLE": "0",
            "RELAX_QWEN38_QSA_FUSED_ATTENTION": "triton_v2",
            "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
            "RELAX_QWEN38_QSA_FUSED_SELECTOR": "1",
        }
    else:
        env = context_parallel_env()

    passthrough = ["NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"]
    if args.profile != "text-256k":
        passthrough.extend(["RELAX_LORA_SHARE_EXPERT_ADAPTERS", "RELAX_LORA_EXCLUDE_FROZEN_MODULES"])
    if args.profile == "32xh800":
        env.update(RELAX_SFT_SELECTIVE_LOGITS="1", RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS="1")
        passthrough.append("NCCL_NVLS_ENABLE")
    for name in passthrough:
        if name in os.environ:
            env[name] = os.environ[name]
    json.dump(env, sys.stdout)


if __name__ == "__main__":
    main()
