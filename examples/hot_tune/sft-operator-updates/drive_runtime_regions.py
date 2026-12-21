# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Submit the runtime L3 and L4 activation trials in sequence."""

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("inbox", type=Path)
    parser.add_argument("--operator", choices=("swiglu", "linear_ce"), default="swiglu")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/actor/sft")
    parser.add_argument("--warmup", type=int, help="Override the warmup steps per region trial")
    parser.add_argument("--steps", type=int, help="Override the timed steps per region trial")
    args = parser.parse_args()
    deadline = time.monotonic() + 2700

    def wait(probe):
        while time.monotonic() < deadline:
            try:
                if (value := probe()) is not None:
                    return value
            except FileNotFoundError:
                pass
            time.sleep(0.5)
        raise TimeoutError("Runtime-region trial timed out")

    token = wait(lambda: json.loads((args.control / "http-token.json").read_text()))["token"]

    def call(route: str, payload: dict | None = None) -> dict[str, Any]:
        request = urllib.request.Request(
            args.base_url.rstrip("/") + route,
            None if payload is None else json.dumps(payload).encode(),
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    def ready():
        try:
            return call("/call-sites") or None
        except (OSError, urllib.error.HTTPError):
            return None

    def completed(id: str) -> dict:
        def status():
            receipt = call(f"/updates/{id}")
            return receipt if receipt["phase"] not in ("queued", "awaiting_execution", "trial_running") else None

        result = wait(status)
        print(json.dumps(result), flush=True)
        return result

    def step() -> int:
        return json.loads((args.control / "captures" / "progress.json").read_text())["last_started_step"]

    def wait_step(target: int) -> None:
        wait(lambda: True if step() >= target else None)

    def state() -> dict:
        return json.loads((args.control / "state.json").read_text())

    sites = wait(ready)
    linear_ce = args.operator == "linear_ce"
    artifact_dir = Path(__file__).with_name("runtime_artifacts")
    source_path = args.source or artifact_dir / ("compiled_linear_ce.py" if linear_ce else "swiglu.py")
    warmup = args.warmup if args.warmup is not None else (4 if linear_ce else 5)
    timed_steps = (5, 7) if linear_ce else (6, 6)
    wait_step(14 if linear_ce else 7)
    missed_gates = []
    for level, default_steps in zip((3, 4), timed_steps, strict=True):
        site = f"sft.{args.operator}.l{level}"
        steps = args.steps if args.steps is not None else default_steps
        source = source_path.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        temporary = args.inbox / f"{digest}.tmp"
        temporary.write_bytes(source)
        temporary.replace(args.inbox / f"{digest}.py")
        artifact = call("/artifacts", {"call_site": site, "abi": sites[site]["abi"], "sha256": digest})
        revision = state()["active_revision"]
        plan = call(
            "/updates/plan",
            {"target": site, "candidate": {"artifact_id": artifact["id"]}, "expected_revision": revision},
        )
        plan_status = completed(plan["id"])
        if plan_status["phase"] != "planned" or plan_status["plan"]["level"] != level:
            raise RuntimeError(f"L{level} plan was refused")
        policy = {
            "artifact_sha256": digest,
            "steps": steps,
            "warmup_steps": warmup,
            "min_speedup": 0.01,
            "loss_bounds": [0.25, 0.85],
            "grad_norm_bounds": [0.5, 12.0],
        }
        active = call("/updates", {"plan_id": plan["id"], "expected_revision": revision, "trial": policy})
        result = completed(active["id"])
        if result["phase"] != "verified":
            missed_gates.append(f"L{level}: {result['phase']}")
        if level == 3:
            wait_step(step() + 4)

    for _ in range(2):
        current = state()
        if current["active_update"] is None:
            break
        rollback = call(
            f"/updates/{current['active_update']}/rollback", {"expected_revision": current["active_revision"]}
        )
        result = completed(rollback["id"])
        if result["phase"] != "rolled_back":
            raise RuntimeError("Explicit rollback did not restore the prior binding")

    if missed_gates:
        raise RuntimeError("Trials that failed to verify: " + ", ".join(missed_gates))


if __name__ == "__main__":
    main()
