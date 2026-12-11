# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Drive a fixed A/B/A trial through the running SFT update API."""

import argparse
import ast
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path


CANDIDATES = {
    0: ("sft.packing", {"max_tokens_per_gpu": 32768}),
    1: ("sft.head", "te"),
    2: ("sft.head", "quack"),
    3: ("sft.swiglu", "swiglu"),
    4: ("sft.swiglu", "swiglu"),
}


def training_metrics(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    return {
        int(match[1]): ast.literal_eval(match[2])
        for match in re.finditer(r"perf (\d+): (\{.*?\})", path.read_text(errors="replace"))
    }


def summarize(metrics: dict[int, dict], start: int, end: int) -> dict:
    rows = [row for step, row in sorted(metrics.items()) if start <= step < end]
    elapsed = sum(row["perf/actor_train_time"] for row in rows)
    if not rows or not elapsed:
        return {"steps": 0}
    tokens = sum(row["perf/actor_train_tokens"] for row in rows)
    total_elapsed = sum(row.get("perf/step_time", row["perf/actor_train_time"]) for row in rows)
    times = [row["perf/actor_train_time"] for row in rows]
    return {
        "steps": len(rows),
        "range": [start, end],
        "tokens_per_second": tokens / elapsed,
        "end_to_end_tokens_per_second": tokens / total_elapsed,
        "mfu": sum(row["perf/mfu/actor_train"] * row["perf/actor_train_time"] for row in rows) / elapsed,
        "median_train_step_s": statistics.median(times),
        "max_train_step_s": max(times),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=int, choices=CANDIDATES)
    parser.add_argument("control", type=Path, help="The job's update-control directory")
    parser.add_argument("worker_log", type=Path, help="The rank-zero training worker log")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/actor", help="Ray Serve Actor URL")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--native-fusion", choices=("bias_dropout_fusion", "apply_rope_fusion", "bias_swiglu_fusion"))
    parser.add_argument("--loss-bounds", nargs=2, type=float, default=[0.25, 0.85])
    parser.add_argument("--grad-norm-bounds", nargs=2, type=float, default=[0.5, 12.0])
    parser.add_argument("--min-speedup", type=float, default=0.01)
    parser.add_argument("--trial-steps", type=int, default=7)
    args = parser.parse_args()
    if args.native_fusion and args.level != 1:
        parser.error("--native-fusion requires level 1")
    token = json.loads((args.control / "http-token.json").read_text())["token"]
    endpoint = args.base_url.rstrip("/") + "/sft/updates"
    deadline = time.monotonic() + 2700

    def call(path: str = "", body: dict | None = None) -> dict:
        request = urllib.request.Request(
            endpoint + path,
            None if body is None else json.dumps(body).encode(),
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.load(response)

    def wait_until(predicate):
        while time.monotonic() < deadline:
            if result := predicate():
                return result
            time.sleep(1)
        raise TimeoutError("Fixed-trial deadline exceeded")

    def wait_step(step: int) -> None:
        wait_until(lambda: step in training_metrics(args.worker_log))

    def submit(path: str, body: dict) -> dict:
        identifier = call(path, body)["id"]

        def completed() -> dict | None:
            receipt = call(f"/{identifier}")
            return receipt if receipt["phase"] not in ("queued", "awaiting_execution", "trial_running") else None

        result = wait_until(completed)
        print(json.dumps(result), flush=True)
        return result

    target, candidate = CANDIDATES[args.level]
    if args.native_fusion:
        target, candidate = "megatron.fusions", {args.native_fusion: True}
    wait_step(7)
    planned = submit("/plan", {"target": target, "candidate": candidate, "expected_revision": 0})
    if planned["phase"] != "planned" or planned["plan"]["level"] != args.level:
        raise RuntimeError("Requested trial did not produce the expected update level")
    apply = {"plan_id": planned["id"], "expected_revision": 0}
    if args.native_fusion:
        apply["trial"] = {
            "steps": args.trial_steps,
            "min_speedup": args.min_speedup,
            "loss_bounds": args.loss_bounds,
            "grad_norm_bounds": args.grad_norm_bounds,
        }
    active = submit("", apply)
    if args.native_fusion and active["phase"] == "rolled_back":
        if "trial" not in active:
            raise RuntimeError("Native fusion was rolled back before its trial could run")
        wait_step(args.steps - 1)
        return
    if active["phase"] not in ("verified", "unverified"):
        raise RuntimeError(f"Update failed: {active['phase']}")
    applied = active["step"]
    wait_step(applied + 9)
    rollback = submit(f"/{active['id']}/rollback", {"expected_revision": active["active_revision"]})
    if rollback["phase"] != "rolled_back":
        raise RuntimeError(f"Rollback failed: {rollback['phase']}")
    wait_step(args.steps - 1)
    metrics = training_metrics(args.worker_log)
    print(
        json.dumps(
            {
                "level": args.level,
                "execution_verified": active["phase"] == "verified",
                "baseline": summarize(metrics, 4, applied),
                "candidate": summarize(metrics, applied + 2, rollback["step"]),
                "rollback": summarize(metrics, rollback["step"] + 1, args.steps),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
