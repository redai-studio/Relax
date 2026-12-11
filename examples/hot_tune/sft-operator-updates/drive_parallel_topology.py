# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run repeated Megatron parallel topology trials through the existing SFT
update API."""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from relax.hot_tune.sft.state import RESIDENT_CP_TARGET, RESIDENT_EP_TARGET, TOPOLOGY_TARGET


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path, help="Job update-control directory")
    layout_options = parser.add_mutually_exclusive_group(required=True)
    layout_options.add_argument("--layout", nargs=2, type=int, action="append", metavar=("TP", "DP"))
    layout_options.add_argument("--candidate", type=json.loads, action="append", help="Topology object as JSON")
    layout_options.add_argument(
        "--resident-cp", type=int, choices=(1, 2), action="append", help="Effective resident CP"
    )
    layout_options.add_argument(
        "--resident-ep", type=json.loads, action="append", help="EP size or a combined CP and EP object as JSON"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000/actor/sft")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--profile", action="store_true", help="Capture one straggler step after the final update")
    args = parser.parse_args()

    deadline = time.monotonic() + args.timeout

    def wait(probe):
        while time.monotonic() < deadline:
            try:
                result = probe()
            except (FileNotFoundError, ConnectionError, urllib.error.URLError) as error:
                if isinstance(error, urllib.error.HTTPError) and error.code not in (404, 503):
                    raise
                result = None
            if result is not None:
                return result
            time.sleep(0.5)
        raise TimeoutError("Parallel topology trial exceeded its deadline")

    def read_control(name: str) -> dict:
        return json.loads((args.control / name).read_text())

    token = wait(lambda: read_control("http-token.json"))["token"]

    def call(route: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            args.url.rstrip("/") + route,
            None if body is None else json.dumps(body).encode(),
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    def submit(route: str, status_route: str, body: dict, expected: str) -> dict:
        identifier = call(route, body)["id"]

        def status():
            receipt = call(f"{status_route}/{identifier}")
            if receipt["phase"] not in {"queued", "switching", "awaiting_execution", "running"}:
                return receipt
            if read_control("state.json").get("closed"):
                raise RuntimeError(f"Training ended before request {identifier} finished")
            return None

        receipt = wait(status)
        print(json.dumps(receipt), flush=True)
        if receipt["phase"] != expected:
            raise RuntimeError(f"Request {identifier} finished as {receipt['phase']}, expected {expected}")
        return receipt

    wait(lambda: call("/call-sites"))
    revision = wait(lambda: read_control("state.json"))["active_revision"]
    if args.resident_cp:
        target, candidates = RESIDENT_CP_TARGET, args.resident_cp
    elif args.resident_ep:
        target, candidates = RESIDENT_EP_TARGET, args.resident_ep
    else:
        target = TOPOLOGY_TARGET
        candidates = args.candidate or [{"tp": tp, "dp": dp} for tp, dp in args.layout]
    for candidate in candidates:
        planned = submit(
            "/updates/plan",
            "/updates",
            {"target": target, "candidate": candidate, "expected_revision": revision},
            "planned",
        )
        applied = submit("/updates", "/updates", {"plan_id": planned["id"], "expected_revision": revision}, "verified")
        revision = applied["active_revision"]
    if args.profile:
        submit("/profiles", "/profiles", {"profiler": "straggler", "num_steps": 1}, "completed")


if __name__ == "__main__":
    main()
