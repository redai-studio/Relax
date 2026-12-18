# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Validate actual per-rank training evidence, including variable microbatch
counts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import yaml


def validate(
    data: dict, rank: int, step: int, policy: dict, mtp: bool = False, mix_fp8: bool = False, pp0_layers: int = 24
) -> Counter:
    def require(ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(f"rank {rank}, update {step}: {message}")

    require((data["rank"], data["update"]) == (rank, step), "incorrect record identity")
    require(data["requested_mixed_policy"] == policy, "precision mismatch")
    require(data["optimizer_update_successful"] and math.isfinite(data["grad_norm"]), "optimizer or gradient failure")
    micro = data["microbatches"]
    local_mtp = int(mtp and data["pp_rank"] == 1)
    require(data.get("mtp_layers", 0) == local_mtp, "unexpected MTP count")
    require(data["pp_rank"] == rank // 16, "unexpected pipeline rank")
    decoder = list(range(1, pp0_layers + 1) if data["pp_rank"] == 0 else range(pp0_layers + 1, 49))
    if pp0_layers != 24 or "decoder_layer_numbers" in data:
        require(data["decoder_layer_numbers"] == decoder, "unexpected decoder layer placement")
    layers = len(decoder) + local_mtp
    gdn = sum(number % 4 != 0 for number in decoder)
    path = data["gdn_training_path"]
    require(path["F"] == path["R"] == gdn * micro, "incomplete GDN forward or recompute")
    require(micro > 0 and data["layers"] == layers, "incomplete MoK window")
    require(data["builds_per_layer"] == [1] * layers, "expected one NVFP4 weight build per layer")
    require(data["hits_per_layer"] == [3 * micro] * layers, "incomplete NVFP4 weight reuse")
    calls = layers * micro
    x = data["x_replay"]
    require(x["hits"] == x["recorded"] == calls, "incomplete MoK schedule replay")
    require(x["fc2_forward"] == x["fc2_recompute"] == calls, "incomplete FC2 forward or recompute")
    require(not any(x["fc2_extreme"]) and not any(x["dx_extreme"]), "FP8 peer write exceeded row range")
    require(data["dy_direct"] == [micro] * layers, "incomplete dual dY output")
    fc1 = data["cudnn_fc1_per_layer"]
    expected = {"fused_ordinary_fc1_without_gu": micro, "fused_recompute_fc1": micro}
    require(
        len(fc1) == layers and all(layer["calls_this_update"] == expected for layer in fc1), "incomplete FC1 fusion"
    )
    require(
        data["projection_join"]["completed"] == {"GDN": gdn * micro, "QSA": (layers - gdn) * micro},
        "FP8 join missing or fell back",
    )
    if local_mtp:
        mode = "fp8" if mix_fp8 else "bf16"
        expected_calls = {
            "linear_qkv.fp8": 2 * micro,
            "linear_proj.fp8": 2 * micro,
            f"e_proj.{mode}": micro,
            f"h_proj.{mode}": micro,
        }
        require(data["projection_join"]["mtp_calls"] == expected_calls, "MTP TE execution mode or count differs")
    owner = data["owner_transport_completed_window_and_native_prefetch"]
    current = owner["previous_window"]
    require(current["gather_counts_for_completed_window"]["true_expert_gathers"] == 0, "expert BF16 gather")
    require(
        len(current["actual_wire_preparations_for_completed_window"]) == layers
        and len(owner["actual_next_generation_wire_preparations"]) == layers
        and owner["state_after_native_step"] == "PENDING",
        "owner generation incomplete",
    )
    return Counter(
        rank_updates=1,
        fc2_forward=x["fc2_forward"],
        fc2_recompute=x["fc2_recompute"],
        mtp_rank_updates=local_mtp,
        mtp_microbatches=local_mtp * micro,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--mtp-mix-fp8", action="store_true")
    parser.add_argument("--pp0-layers", type=int, choices=(24, 25, 26, 27), default=24)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.mtp_mix_fp8 and not args.mtp:
        parser.error("--mtp-mix-fp8 requires --mtp")
    policy = yaml.safe_load((Path(__file__).resolve().parent / "policy.yaml").read_text())["qwen38_mixed_precision"]
    summary = Counter()
    for step in range(1, args.steps + 1):
        for rank in range(32):
            file = args.run / "mok-fsdp-audit" / f"rank-{rank}-update-{step}.json"
            record = json.loads(file.read_text())
            summary.update(validate(record, rank, step, policy, args.mtp, args.mtp_mix_fp8, args.pp0_layers))
        if args.mtp and summary["mtp_rank_updates"] != 16 * step:
            raise ValueError(f"Expected one MTP layer on the 16 PP1 ranks at update {step}")
    sys.stdout.write(json.dumps(dict(summary), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
