# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Register, measure, and roll back a trusted operator in a running SFT job."""

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path

from relax.hot_tune.sft.trial import validate_trial


def publish(inbox: Path, source: bytes) -> str:
    if len(source) > 1024 * 1024:
        raise ValueError("Runtime artifacts may be at most 1 MiB")
    digest = hashlib.sha256(source).hexdigest()
    with tempfile.NamedTemporaryFile(dir=inbox, delete=False) as temporary:
        path = Path(temporary.name)
        try:
            temporary.write(source)
            temporary.close()
            os.chmod(path, 0o644)
            path.replace(inbox / f"{digest}.py")
        finally:
            path.unlink(missing_ok=True)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("inbox", type=Path)
    parser.add_argument("target")
    parser.add_argument("source", type=Path)
    parser.add_argument("--loss-bounds", nargs=2, type=float, required=True)
    parser.add_argument("--grad-norm-bounds", nargs=2, type=float, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/actor/sft")
    args = parser.parse_args()

    policy = {
        "measure_only": True,
        "warmup_steps": args.warmup,
        "steps": args.steps,
        "loss_bounds": args.loss_bounds,
        "grad_norm_bounds": args.grad_norm_bounds,
    }
    validate_trial(policy)
    token = json.loads((args.control / "http-token.json").read_text())["token"]

    def request(route: str, payload: dict | None = None) -> dict:
        req = urllib.request.Request(
            args.base_url.rstrip("/") + route,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)

    def completed(update: dict, expected: str) -> dict:
        identifier = update["id"]
        print(json.dumps({"submitted": identifier}), flush=True)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            receipt = request(f"/updates/{identifier}")
            if receipt["phase"] not in {"queued", "awaiting_execution", "trial_running"}:
                print(json.dumps(receipt), flush=True)
                if receipt["phase"] != expected:
                    raise RuntimeError(f"Update {identifier} finished in phase {receipt['phase']}")
                return receipt
            time.sleep(0.5)
        raise TimeoutError(f"Update {identifier} is still pending. Query its status with GET /updates/{identifier}.")

    sites = request("/call-sites")
    if args.target not in sites:
        raise ValueError(f"Call site {args.target!r} is not registered by this job")
    source = args.source.read_bytes()
    compile(source, str(args.source), "exec")
    digest = publish(args.inbox, source)
    artifact = request("/artifacts", {"call_site": args.target, "abi": sites[args.target]["abi"], "sha256": digest})
    revision = json.loads((args.control / "state.json").read_text())["active_revision"]
    plan = completed(
        request(
            "/updates/plan",
            {"target": args.target, "candidate": {"artifact_id": artifact["id"]}, "expected_revision": revision},
        ),
        "planned",
    )
    result = completed(
        request(
            "/updates",
            {"plan_id": plan["id"], "expected_revision": revision, "trial": {**policy, "artifact_sha256": digest}},
        ),
        "verified",
    )
    completed(
        request(f"/updates/{result['id']}/rollback", {"expected_revision": result["active_revision"]}),
        "rolled_back",
    )


if __name__ == "__main__":
    main()
