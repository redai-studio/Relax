# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Submit a tensor-parallel update to a running rollout service."""

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

from relax.hot_tune.rollout.targets import TP_TARGET


def wait_for_receipt(client: httpx.Client, identifier: str, expected: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"updates/{identifier}")
        response.raise_for_status()
        receipt = response.json()
        if receipt["phase"] == expected:
            return receipt
        if receipt["phase"] not in {"queued", "switching"}:
            raise RuntimeError(json.dumps(receipt))
        time.sleep(0.5)
    raise TimeoutError(f"Rollout update {identifier} did not reach {expected}")


def submit(client: httpx.Client, path: str, body: dict, phase: str, timeout: float) -> dict:
    response = client.post(path, json=body)
    response.raise_for_status()
    identifier = response.json()["id"]
    sys.stderr.write(f"Submitted {path}: {identifier}\n")
    return wait_for_receipt(client, identifier, phase, timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/rollout/")
    parser.add_argument("--tp", type=int, required=True, choices=(1, 2, 4))
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()

    deadline = time.monotonic() + args.timeout
    token_path = args.directory / "http-token.json"
    while not token_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Rollout update credentials did not appear in {args.directory}")
        time.sleep(0.5)
    token = json.loads(token_path.read_text())["token"]
    with httpx.Client(
        base_url=args.url, headers={"Authorization": f"Bearer {token}"}, timeout=15, trust_env=False
    ) as client:
        while True:
            try:
                response = client.get("updates")
            except httpx.TransportError:
                if time.monotonic() >= deadline:
                    raise
            else:
                if response.status_code not in (404, 503) or time.monotonic() >= deadline:
                    response.raise_for_status()
                    break
            time.sleep(0.5)
        snapshot = response.json()
        revision = snapshot["active_revision"]
        plan = submit(
            client,
            "updates/plan",
            {"target": TP_TARGET, "candidate": {"tp": args.tp}, "expected_revision": revision},
            "planned",
            args.timeout,
        )
        update = submit(
            client, "updates", {"plan_id": plan["id"], "expected_revision": revision}, "applied", args.timeout
        )
        if {group["tp"] for group in update["layout"]} != {args.tp}:
            raise RuntimeError(f"Unexpected rollout layout {update['layout']}")
        sys.stdout.write(json.dumps(update, indent=2) + "\n")
        sys.stdout.flush()
        if args.rollback:
            restored = submit(
                client,
                f"updates/{update['id']}/rollback",
                {"expected_revision": update["active_revision"]},
                "rolled_back",
                args.timeout,
            )
            if restored["layout"] != snapshot["layout"]:
                raise RuntimeError(f"Unexpected restored layout {restored['layout']}")
            sys.stdout.write(json.dumps(restored, indent=2) + "\n")


if __name__ == "__main__":
    main()
