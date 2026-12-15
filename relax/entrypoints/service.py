# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Control a running job from a trusted client on the same Ray cluster."""

import argparse
import math
import time
from typing import Any

import ray

from relax.components.recovery import MAINTENANCE_NAMESPACE, MAINTENANCE_ROLES
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def control_rollout(state: Any, action: str, timeout: float) -> dict:
    return control_role(state, "rollout", action, timeout)


def control_role(state: Any, role: str, action: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    status = ray.get(state.control.remote(role, action), timeout=timeout)
    pending = {"stop": "draining", "start": "starting"}.get(action)
    while status["phase"] == pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"{role} is still {pending}. Check status before retrying.")
        time.sleep(min(0.5, remaining))
        status = ray.get(state.control.remote(role), timeout=max(0, deadline - time.monotonic()))
    if action == "start" and status["phase"] not in ("running", "finishing"):
        raise RuntimeError(f"{role} did not start: {status}")
    if action == "stop" and status["phase"] != "stopped":
        raise RuntimeError(f"{role} did not stop: {status}")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stop", "start", "status"))
    parser.add_argument("role", choices=MAINTENANCE_ROLES)
    parser.add_argument("--job", required=True, help="RELAX_ROLLOUT_MAINTENANCE_ID of the training job")
    parser.add_argument("--address", default="auto", help="Existing Ray cluster address")
    parser.add_argument("--timeout", type=float, default=600, help="Client wait in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    ray.init(address=args.address, log_to_driver=False)
    try:
        state = ray.get_actor(args.job, namespace=MAINTENANCE_NAMESPACE)
        logger.info("%s %s: %s", args.role, args.job, control_role(state, args.role, args.action, args.timeout))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
