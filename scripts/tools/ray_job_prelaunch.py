#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Consolidated fast pre-launch helper for scripts/entrypoint/ray-job.sh.

Replaces 5+ serial Python/Ray CLI invocations (each doing its own import ray +
ray.init) with a single Ray connection that runs per-node worker cleanup and
port reservation in one parallel round-trip while resolving head/router IPs.

CRITICAL: Never kills Ray daemons (raylet/gcs_server/dashboard/ray start) and
never stops non-Relax placeholder Ray jobs. Uses the existing whitelist script
``kill_for_ray.sh`` and filters stale jobs strictly on
``relax.entrypoints.train``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import ray
from ray.util.placement_group import PlacementGroup, placement_group_table, remove_placement_group
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


RESERVED_PORTS = "15000-20000,30000-32768,41955,65001-65500"


@ray.remote(num_cpus=0)
def _node_cleanup_and_reserve(kill_script_content: str, reserve_ports: str) -> dict:
    import socket

    hostname = socket.gethostname()
    result = {"hostname": hostname, "kill_rc": 0, "sysctl_rc": 0, "stdout": "", "stderr": ""}
    try:
        proc = subprocess.run(
            ["bash", "-s"],
            input=kill_script_content,
            text=True,
            capture_output=True,
            timeout=120,
        )
        result["kill_rc"] = proc.returncode
        result["stdout"] += proc.stdout
        if proc.stderr:
            result["stderr"] += proc.stderr
    except Exception as exc:
        result["kill_rc"] = 1
        result["stderr"] += f"kill_for_ray error: {exc}\n"

    try:
        proc2 = subprocess.run(
            ["sysctl", "-w", f"net.ipv4.ip_local_reserved_ports={reserve_ports}"],
            text=True,
            capture_output=True,
            timeout=30,
        )
        result["sysctl_rc"] = proc2.returncode
        if proc2.stdout:
            result["stdout"] += proc2.stdout
    except Exception as exc:
        result["sysctl_rc"] = 1
        result["stderr"] += f"sysctl error: {exc}\n"
    return result


def _resolve_addresses(nodes: list[dict], stable_group: str, elastic_group: str) -> tuple[str, str]:
    alive = [n for n in nodes if n.get("Alive")]
    head_ip = ""
    for n in alive:
        res = n.get("Resources", {})
        if "node:__internal_head__" in res:
            head_ip = n.get("NodeManagerAddress", "")
            break
    if not head_ip and alive:
        head_ip = alive[0].get("NodeManagerAddress", "")

    stable_res = f"{stable_group}_cpu"
    elastic_res = f"{elastic_group}_cpu"

    def is_head(n: dict) -> bool:
        return "node:__internal_head__" in n.get("Resources", {})

    def gpu(n: dict) -> float:
        return float(n.get("Resources", {}).get("GPU", 0.0))

    def cpu(n: dict) -> float:
        return float(n.get("Resources", {}).get("CPU", 0.0))

    stable_nodes = [n for n in alive if float(n.get("Resources", {}).get(stable_res, 0.0)) > 0]
    stable_nodes.sort(
        key=lambda n: (cpu(n) == 0, not is_head(n), gpu(n) == 0, -gpu(n), -cpu(n), n.get("NodeManagerAddress", ""))
    )

    schedulable = [n for n in alive if cpu(n) > 0 and (is_head(n) or gpu(n) > 0)]
    schedulable.sort(
        key=lambda n: (
            not is_head(n),
            float(n.get("Resources", {}).get(elastic_res, 0.0)) > 0,
            -gpu(n),
            -cpu(n),
            n.get("NodeManagerAddress", ""),
        )
    )

    if stable_nodes:
        router_ip = stable_nodes[0].get("NodeManagerAddress", "")
    elif schedulable:
        router_ip = schedulable[0].get("NodeManagerAddress", "")
    else:
        router_ip = head_ip

    return head_ip, router_ip


def _stop_stale_jobs_and_serve(dashboard_addr: str, self_sub_id: str) -> None:
    try:
        from ray.job_submission import JobSubmissionClient

        client = JobSubmissionClient(dashboard_addr)
        jobs = client.list_jobs()
        for job in jobs:
            status = str(getattr(job, "status", ""))
            entrypoint = getattr(job, "entrypoint", "") or ""
            sub_id = getattr(job, "submission_id", "") or ""
            if "RUNNING" in status and "relax.entrypoints.train" in entrypoint and sub_id and sub_id != self_sub_id:
                print(f"=== Stopping stale relax job: {sub_id} ===", file=sys.stderr)
                try:
                    client.stop_job(sub_id)
                except Exception as exc:
                    print(f"  stop_job {sub_id} failed: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"=== Stale job check skipped/failed: {exc} ===", file=sys.stderr)

    try:
        ray.get_actor("SERVE_CONTROLLER_ACTOR", namespace="serve")
        serve_running = True
    except ValueError:
        serve_running = False
    except Exception:
        serve_running = True

    if serve_running:
        try:
            from ray import serve

            serve.shutdown()
            print("=== Ray Serve shut down ===", file=sys.stderr)
        except Exception as exc:
            print(f"=== Ray Serve shutdown note: {exc} ===", file=sys.stderr)
    else:
        print("=== No active Ray Serve instance (skipped shutdown) ===", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kill-script", required=True)
    parser.add_argument("--skip-cleanup", action="store_true")
    parser.add_argument("--self-sub-id", default="")
    parser.add_argument("--stable-group", default="stable")
    parser.add_argument("--elastic-group", default="elastic")
    parser.add_argument("--dashboard-address", default="http://127.0.0.1:8265")
    args = parser.parse_args()

    ray.init(address="auto", log_to_driver=False)
    try:
        nodes = ray.nodes()
        master_addr, router_addr = _resolve_addresses(nodes, args.stable_group, args.elastic_group)

        if not args.skip_cleanup:
            kill_content = Path(args.kill_script).read_text(encoding="utf-8")
            gpu_nodes = [n for n in nodes if n.get("Alive") and float(n.get("Resources", {}).get("GPU", 0.0)) > 0]
            node_refs = [
                (
                    n.get("NodeManagerAddress", n["NodeID"]),
                    _node_cleanup_and_reserve.options(
                        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)
                    ).remote(kill_content, RESERVED_PORTS),
                )
                for n in gpu_nodes
            ]

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                job_fut = pool.submit(_stop_stale_jobs_and_serve, args.dashboard_address, args.self_sub_id)
                for ip, ref in node_refs:
                    try:
                        res = ray.get(ref, timeout=150)
                        print(
                            f"  [{ip}] kill_rc={res['kill_rc']} sysctl_rc={res['sysctl_rc']}",
                            file=sys.stderr,
                        )
                    except Exception as exc:
                        print(f"  [{ip}] cleanup failed (non-fatal): {exc}", file=sys.stderr)
                job_fut.result()

            removed = 0
            for pg_id, info in placement_group_table().items():
                if info.get("state") == "CREATED":
                    try:
                        remove_placement_group(PlacementGroup(ray._raylet.PlacementGroupID(bytes.fromhex(pg_id))))
                        removed += 1
                    except Exception as exc:
                        print(f"  failed to remove PG {pg_id}: {exc!r}", file=sys.stderr)
            print(f"=== Removed {removed} orphan placement group(s) ===", file=sys.stderr)

        print(json.dumps({"master_addr": master_addr, "router_addr": router_addr}))
        return 0
    finally:
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
