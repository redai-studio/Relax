# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Plan, apply and optionally roll back a change in a running SFT job."""

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import httpx

from relax.hot_tune.megatron.state import RESIDENT_CP_TARGET, RESIDENT_EP_TARGET, TOPOLOGY_TARGET
from relax.hot_tune.trial import validate_trial


def publish(inbox: Path, source: bytes) -> str:
    if len(source) > 1024 * 1024:
        raise ValueError("Runtime artifacts may be at most 1 MiB")
    digest = hashlib.sha256(source).hexdigest()
    with tempfile.NamedTemporaryFile(dir=inbox, delete=False) as temporary:
        path = Path(temporary.name)
        try:
            temporary.write(source)
            temporary.close()
            path.replace(inbox / f"{digest}.py")
        finally:
            path.unlink(missing_ok=True)
    return digest


def submit(client: httpx.Client, route: str, body: dict, expected: str, timeout: float) -> dict:
    response = client.post(route, json=body)
    response.raise_for_status()
    identifier = response.json()["id"]
    sys.stderr.write(f"Submitted {route}: {identifier}\n")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"updates/{identifier}")
        response.raise_for_status()
        receipt = response.json()
        phase = receipt["phase"]
        if phase not in {"queued", "switching", "awaiting_execution", "trial_running"}:
            sys.stdout.write(json.dumps(receipt) + "\n")
            if phase != expected:
                raise RuntimeError(f"Request {identifier} finished as {phase}, expected {expected}")
            return receipt
        time.sleep(0.5)
    raise TimeoutError(f"Check GET /updates/{identifier} before submitting another request")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path, help="Job update-control directory")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/actor/sft/")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--rollback", action="store_true", help="Restore the previous setting after verification")
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("packing")
    packing.add_argument("tokens", type=int, help="Maximum tokens per GPU")
    layout = commands.add_parser("layout")
    options = layout.add_mutually_exclusive_group(required=True)
    options.add_argument("--candidate", type=json.loads, help="New layout as JSON")
    options.add_argument("--resident-cp", type=int)
    options.add_argument("--resident-ep", type=json.loads, help="EP size or a combined CP and EP object")
    operator = commands.add_parser("operator")
    operator.add_argument("target", help="Registered call site")
    operator.add_argument("source", type=Path)
    operator.add_argument("--inbox", type=Path, required=True)
    fusion = commands.add_parser("fusion")
    fusion.add_argument("candidate", type=json.loads, help="Native fusion options as JSON")
    for trial in (operator, fusion):
        trial.add_argument("--loss-bounds", nargs=2, type=float, required=True)
        trial.add_argument("--grad-norm-bounds", nargs=2, type=float, required=True)
        trial.add_argument("--warmup", type=int, default=1)
        trial.add_argument("--steps", type=int, default=5)
        trial.add_argument("--min-speedup", type=float)
    args = parser.parse_args()

    token = json.loads((args.control / "http-token.json").read_text())["token"]
    with httpx.Client(
        base_url=args.base_url, headers={"Authorization": f"Bearer {token}"}, timeout=15, trust_env=False
    ) as client:
        revision = json.loads((args.control / "state.json").read_text())["active_revision"]
        apply = {"expected_revision": revision}
        if args.command == "packing":
            target, candidate = "sft.packing", {"max_tokens_per_gpu": args.tokens}
        elif args.command == "layout":
            if args.resident_cp is not None:
                target, candidate = RESIDENT_CP_TARGET, args.resident_cp
            elif args.resident_ep is not None:
                target, candidate = RESIDENT_EP_TARGET, args.resident_ep
            else:
                target, candidate = TOPOLOGY_TARGET, args.candidate
        else:
            policy = {
                "warmup_steps": args.warmup,
                "steps": args.steps,
                "loss_bounds": args.loss_bounds,
                "grad_norm_bounds": args.grad_norm_bounds,
            }
            if args.min_speedup is None:
                policy["measure_only"] = True
            else:
                policy["min_speedup"] = args.min_speedup
            validate_trial(policy)
            if args.command == "fusion":
                target, candidate = "megatron.fusions", args.candidate
            else:
                target = args.target
                sites = client.get("call-sites").raise_for_status().json()
                if not sites.get(target, {}).get("abi"):
                    raise ValueError(f"No artifact ABI registered for {target!r}")
                source = args.source.read_bytes()
                compile(source, str(args.source), "exec")
                digest = publish(args.inbox, source)
                manifest = {"call_site": target, "abi": sites[target]["abi"], "sha256": digest}
                artifact = client.post("artifacts", json=manifest).raise_for_status().json()
                candidate = {"artifact_id": artifact["id"]}
                policy["artifact_sha256"] = digest
            apply["trial"] = policy

        request = {"target": target, "candidate": candidate, "expected_revision": revision}
        planned = submit(client, "updates/plan", request, "planned", args.timeout)
        plan = planned["plan"]
        if not plan["supported"]:
            raise RuntimeError(plan["reason"])
        if plan.get("requires_trial", False) != ("trial" in apply):
            raise RuntimeError("Trial options do not match the plan")
        apply["plan_id"] = planned["id"]
        result = submit(client, "updates", apply, "verified", args.timeout)
        if args.rollback:
            submit(
                client,
                f"updates/{result['id']}/rollback",
                {"expected_revision": result["active_revision"]},
                "rolled_back",
                args.timeout,
            )


if __name__ == "__main__":
    main()
