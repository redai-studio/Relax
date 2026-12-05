# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Build an opt-in P-only Mooncake recipe and a private control credential."""

from __future__ import annotations

import argparse
import copy
import json
import os
import secrets
import uuid
from pathlib import Path

import yaml


def build_config(base: dict, storage: dict, namespace: str) -> dict:
    if not namespace or not storage.get("master_server_address"):
        raise ValueError("Mooncake requires a run namespace and master_server_address")
    if storage.get("global_segment_size", 0) not in (0, "0"):
        raise ValueError("P clients must contribute zero memory; use dedicated Store providers")
    if storage.get("standalone_storage", False):
        raise ValueError("This recipe uses ordinary clients with dedicated remote Store providers")
    config = copy.deepcopy(base)
    extra = copy.deepcopy(storage)
    extra["global_segment_size"] = 0
    extra.setdefault("protocol", "rdma")
    extra["relax_weight_versioned_cache"] = True
    extra["extra_backend_tag"] = f"{namespace}/{uuid.uuid4().hex}/qwen38-tp8-dp2-page64-fp8e4m3-ple-slot-v1"
    prefill = 0
    for engine in config["sglang"]:
        for group in engine["engine_groups"]:
            if group["worker_type"] == "prefill":
                prefill += 1
                overrides = group.setdefault("overrides", {})
                overrides["hicache_storage_backend"] = "mooncake"
                overrides["hicache_storage_prefetch_policy"] = "timeout"
                overrides["hicache_storage_backend_extra_config"] = json.dumps(extra)
            elif group.get("overrides", {}).get("hicache_storage_backend") is not None:
                raise ValueError("First-stage Mooncake L3 must be enabled on P only")
    if prefill == 0:
        raise ValueError("No prefill engine group was found")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--storage-config", type=Path, required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--admin-key-file", type=Path, required=True)
    args = parser.parse_args()
    config = build_config(
        yaml.safe_load(args.base_config.read_text()),
        json.loads(args.storage_config.read_text()),
        args.namespace,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.admin_key_file.parent.mkdir(parents=True, exist_ok=True)
    # A new launch never silently reuses a previous run's control credential.
    fd = os.open(args.admin_key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(secrets.token_urlsafe(32) + "\n")
    with args.output.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)


if __name__ == "__main__":
    main()
