# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the SM103-only MoK image against the existing Ray GPU nodes."""


def validate_capabilities(node: str, capabilities: list[str]) -> None:
    if not capabilities or any(capability.strip() != "10.3" for capability in capabilities):
        raise ValueError(
            f"MoK/FSDP in the supplied image requires SM103 GPUs; {node} reports {capabilities}. "
            "SM100 devices require a compatible MoK build or the native profile."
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

    ray.init(address="auto", log_to_driver=False)
    try:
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
