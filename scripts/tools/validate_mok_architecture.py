# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the SM103-only MoK image against the existing Ray GPU nodes."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import urlsplit


@contextmanager
def _environment_value(name: str, value: str | None) -> Iterator[None]:
    original = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


def connect_existing_cluster() -> None:
    import ray
    from ray.dashboard.utils import get_address_for_submission_client
    from ray.util.state import get_node

    address = os.environ.get("RAY_ADDRESS")
    if address == "local":
        raise RuntimeError("MoK/FSDP preflight requires an existing Ray cluster")
    # Match the Jobs CLI's resolver, including RAY_API_SERVER_ADDRESS priority.
    dashboard = get_address_for_submission_client(None)
    # HTTP identifies the Jobs endpoint, not a Core/Client address. Discover an
    # existing local Core only in that case, then verify its cluster membership.
    core_address = None if address and urlsplit(address).scheme in {"http", "https"} else address
    with _environment_value("RAY_ADDRESS", core_address):
        ray.init(address="auto", log_to_driver=False)
    with _environment_value("RAY_API_SERVER_ADDRESS", dashboard):
        node = get_node(ray.get_runtime_context().get_node_id(), address=dashboard, timeout=10)
    if node is None or node.state != "ALIVE":
        raise RuntimeError(
            "Ray Core does not belong to the selected Jobs endpoint; "
            "set RAY_ADDRESS to its explicit GCS or ray:// address"
        )


def validate_capabilities(node: str, capabilities: list[str]) -> None:
    if not capabilities or any(capability.strip() != "10.3" for capability in capabilities):
        raise ValueError(
            f"This MoK/FSDP recipe supports only SM103 GPUs; {node} reports {capabilities}. "
            "Installing another MoK build does not change this recipe restriction. "
            "Qwen3.8 can use the native profile; Qwen4 has no native profile."
        )


def probe_capabilities() -> list[str]:
    import subprocess

    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return result.stdout.splitlines()


def main() -> None:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    try:
        connect_existing_cluster()
        nodes = [node for node in ray.nodes() if node["Alive"] and node["Resources"].get("GPU", 0)]
        if not nodes:
            raise RuntimeError("MoK/FSDP preflight found no live GPU nodes in the existing Ray cluster")
        probe = ray.remote(num_cpus=0)(probe_capabilities)
        refs = [
            probe.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)).remote()
            for node in nodes
        ]
        for node, capabilities in zip(nodes, ray.get(refs, timeout=30), strict=True):
            validate_capabilities(node["NodeManagerAddress"], capabilities)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
