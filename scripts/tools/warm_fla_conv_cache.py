#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Warm, pack, or independently verify the Qwen4 TP4/CP2 convolution cache.

This optional offline tool is not called by training recipes. The warm and
verify phases require 32 Hopper GPUs and the patched FLA 0.5.2 convolution
runtime; pack only reads and writes cache files. Each worker uses its own
writable cache without importing Relax's training cache initializer.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import shutil
import tempfile
import time
from collections import defaultdict
from datetime import timedelta
from hashlib import sha256
from pathlib import Path


WORLD_SIZE = 32
PAIR_SIZE = 2
CHANNELS = 2048
WIDTH = 4
BUCKET_WIDTH = 1024
BUCKETS = range(1, 31)
TARGETS = ("causal_conv1d_fwd_kernel", "causal_conv1d_bwd_kernel")


def bucket_assignment(pair: int, pairs: int) -> list[int]:
    return list(BUCKETS)[pair::pairs]


def case_inputs(bucket: int, phase: str) -> list[tuple[str, int, list[int]]]:
    """Warm and verify with disjoint lengths and distinct packed boundaries."""
    upper = bucket * BUCKET_WIDTH
    if phase == "warm":
        length = upper - 64
        return [("crossing", length, [0, length // 4, length + length // 2, length * 2])]
    length = upper - 1000
    return [
        ("crossing", length, [0, length // 2, length + length // 4, length * 2]),
        ("aligned", upper, [0, upper // 2, upper, upper + upper // 4, upper * 2]),
    ]


def copy_cache(source: Path, staging: Path, destination: Path, *, base: Path | None = None) -> None:
    """Copy complete digest directories, rebasing Triton's absolute group
    members."""
    for source_key in sorted(source.iterdir()):
        if not source_key.is_dir() or source_key.name.startswith("tmp."):
            continue
        target_key = staging / source_key.name
        if target_key.exists() or (base is not None and (base / source_key.name).exists()):
            continue
        target_key.mkdir()
        for path in sorted(source_key.iterdir()):
            target = target_key / path.name
            if path.name.startswith("__grp__"):
                value = json.loads(path.read_text())
                children = value["child_paths"]
                for name, child in children.items():
                    if Path(child) != source_key / name or not (source_key / name).is_file():
                        raise ValueError(f"Incomplete compile group {source_key.name}/{path.name}")
                value["child_paths"] = {name: str(destination / source_key.name / name) for name in children}
                target.write_text(json.dumps(value))
            elif path.is_file():
                shutil.copyfile(path, target)


def publish_cache(base: Path, shards: list[Path], destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        for source in [base, *shards]:
            copy_cache(source, staging, destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


class CacheAudit:
    def __init__(self, tuner, autotuner, name: str, phase: str, seed: Path, cache: Path) -> None:
        self.name = name
        self.candidate_calls = 0
        self.lookups = []
        if not tuner.cache_results or tuner.cache or tuner.keys != ["D", "W", "NB"] or tuner.kernel_name != name:
            raise RuntimeError(f"Expected fresh disk-cached original FLA tuner for {name}")
        original_bench, original_disk = tuner._bench, tuner.check_disk_cache
        manager_factory = autotuner.get_cache_manager

        def bench(*args, **kwargs):
            self.candidate_calls += 1
            if phase == "verify":
                raise RuntimeError(f"{name} verification entered a candidate benchmark")
            return original_bench(*args, **kwargs)

        def check(tuning_key, configs, bench_fn):
            managers = []

            def observe_manager(key):
                manager = manager_factory(key)
                managers.append(manager)
                return manager

            autotuner.get_cache_manager = observe_manager
            try:
                hit = original_disk(tuning_key, configs, bench_fn)
            finally:
                autotuner.get_cache_manager = manager_factory
            if len(managers) != 1:
                raise RuntimeError(f"Expected one native Triton disk lookup for {name}")
            path = managers[0].get_file(f"{name}.autotune.json")
            if path is None:
                raise RuntimeError(f"No disk manifest for {name}")
            path = Path(path)
            data = path.read_bytes()
            manifest = json.loads(data)
            if manifest["key"] != list(tuning_key) or not any(
                timings and all(math.isfinite(t) for t in timings) for _, timings in manifest["configs_timings"]
            ):
                raise RuntimeError(f"Invalid disk manifest for {name}")
            relative = path.relative_to(cache)
            digest = sha256(data).hexdigest()
            if hit and sha256((seed / relative).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"{name} disk hit differs from the input seed")
            self.lookups.append(
                {"kernel": name, "key": list(tuning_key), "hit": hit, "path": str(relative), "sha256": digest}
            )
            return hit

        tuner._bench = bench
        tuner.check_disk_cache = check


class Worker:
    def location(self):
        import ray
        from ray.util import get_node_ip_address

        (gpu,) = ray.get_gpu_ids()
        return ray.get_runtime_context().get_node_id(), gpu, get_node_ip_address()

    def configure(self, seed: Path) -> Path:
        os.environ.update(
            CUDA_DEVICE_MAX_CONNECTIONS="1",
            FLA_TILELANG="0",
            FLA_CACHE_MODE="disabled",
            FLA_CACHE_RESULTS="1",
            TRITON_CACHE_AUTOTUNING="1",
            RELAX_FLA_CONV_NB_MODE="original",
            RELAX_QWEN38_FLA_CONV_CACHE_REUSE="0",
        )
        import triton

        cache = getattr(self, "_cache", None)
        if cache is None:
            if not seed_files(seed):
                raise ValueError("The convolution cache seed is empty")
            cache = Path(tempfile.mkdtemp(prefix="relax-fla-conv-cache-", dir="/tmp"))
            try:
                copy_cache(seed, cache, cache)
            except Exception:
                shutil.rmtree(cache)
                raise
            self._cache, self._cache_seed = cache, seed
        elif self._cache_seed != seed:
            raise ValueError("A cache worker cannot switch to a different seed")
        os.environ["TRITON_CACHE_DIR"] = str(cache)
        triton.knobs.cache.dir = str(cache)
        return cache

    def listen(self, seed: Path, timeout: int):
        self.configure(seed)
        import torch.distributed as dist

        address = self.location()[2]
        self.store = dist.TCPStore(address, 0, PAIR_SIZE, True, timedelta(seconds=timeout), wait_for_workers=False)
        return address, self.store.port

    def run(self, rank: int, address: str, port: int, phase: str, seed: Path, shard: Path, timeout: int) -> dict:
        cache = self.configure(seed)
        import torch
        import torch.distributed as dist
        import triton
        from fla.modules.conv.triton import ops
        from fla.modules.conv.triton.conv_policy import CONV_NB_MODE, conv_nb_kwargs
        from fla.modules.convolution import causal_conv1d
        from fla.ops.cp import build_cp_context
        from triton.runtime import autotuner

        if CONV_NB_MODE != "original" or conv_nb_kwargs(1, 1025) != {"NB": 2}:
            raise RuntimeError("FLA did not load the original per-length convolution policy")
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (9, 0):
            raise RuntimeError("Expected one Hopper GPU per worker")
        if Path(triton.knobs.cache.dir) != cache:
            raise RuntimeError("Triton did not select the worker's local cache clone")
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        torch.manual_seed(717 + rank)
        role = rank % PAIR_SIZE
        limit = timedelta(seconds=timeout)
        store = self.store if role == 0 else dist.TCPStore(address, port, PAIR_SIZE, False, limit)
        dist.init_process_group("nccl", store=store, rank=role, world_size=PAIR_SIZE, timeout=limit)
        group = dist.group.WORLD
        tuners = {name: getattr(ops, name).fn for name in TARGETS}  # The outer wrapper is Triton Heuristics.
        audits = [CacheAudit(tuner, autotuner, name, phase, seed, cache) for name, tuner in tuners.items()]
        cases = []
        try:
            for bucket in bucket_assignment(rank // PAIR_SIZE, WORLD_SIZE // PAIR_SIZE):
                for boundary, length, offsets in case_inputs(bucket, phase):
                    cu = torch.tensor(offsets, dtype=torch.int32)
                    context = build_cp_context(cu.cuda(), group=group, conv1d_kernel_size=WIDTH, cu_seqlens_cpu=cu)
                    if context.cu_seqlens_cpu[-1].item() != length:
                        raise RuntimeError("FLA produced the wrong CP-local sequence length")
                    with_state = boundary == "crossing" and role == 1
                    if (not context.is_first_rank) != with_state:
                        raise RuntimeError("Synthetic packed sequence did not exercise the selected CP boundary")
                    x = torch.randn((1, length, CHANNELS), device="cuda", dtype=torch.bfloat16).requires_grad_()
                    weight = torch.randn((CHANNELS, WIDTH), device="cuda", dtype=x.dtype).requires_grad_()
                    upstream = torch.randn_like(x)
                    torch.cuda.synchronize(0)
                    start = time.monotonic()
                    y, _ = causal_conv1d(
                        x=x,
                        weight=weight,
                        activation="silu",
                        cu_seqlens=context.cu_seqlens,
                        cp_context=context,
                    )
                    y.backward(upstream)
                    torch.cuda.synchronize(0)
                    seconds = time.monotonic() - start
                    tensors = (y, x.grad, weight.grad)
                    if not all(
                        t is not None and bool(torch.isfinite(t).all() & torch.count_nonzero(t).bool())
                        for t in tensors
                    ):
                        raise RuntimeError("Convolution output or gradients failed the finite/nonzero check")
                    cases.append({"nb": bucket, "length": length, "boundary": boundary, "seconds": seconds})
                    del x, weight, upstream, y, tensors
        finally:
            dist.destroy_process_group(group=group)
        if phase == "warm":
            shard.mkdir()
            copy_cache(cache, shard, shard, base=seed)
        return {
            "rank": rank,
            "cases": cases,
            "lookups": [entry for audit in audits for entry in audit.lookups],
            "candidate_calls": sum(audit.candidate_calls for audit in audits),
            "source_sha256": {
                name: sha256(Path(inspect.getfile(tuner.fn.fn)).read_bytes()).hexdigest()
                for name, tuner in tuners.items()
            },
            "triton": triton.__version__,
            "torch": torch.__version__,
            "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        }


def verify_coverage(results: list[dict], phase: str) -> None:
    """Require each real kernel to see both CP dtype signatures in all
    buckets."""
    if sorted(row["rank"] for row in results) != list(range(WORLD_SIZE)):
        raise RuntimeError("Probe did not complete on all 32 ranks")
    expected = {(name, bucket, state) for name in TARGETS for bucket in BUCKETS for state in (False, True)}
    actual = set()
    dtypes_without_state = dict(zip(TARGETS, (5, 8), strict=True))
    fingerprint = results[0]
    for row in results:
        if any(row[key] != fingerprint[key] for key in ("source_sha256", "triton", "torch", "sm_count")):
            raise RuntimeError("Convolution inputs must use the same kernel build and Hopper GPU profile")
        expected_cases = [
            (nb, boundary, length)
            for nb in bucket_assignment(row["rank"] // PAIR_SIZE, WORLD_SIZE // PAIR_SIZE)
            for boundary, length, _ in case_inputs(nb, phase)
        ]
        if [(case["nb"], case["boundary"], case["length"]) for case in row["cases"]] != expected_cases:
            raise RuntimeError("Packed boundary coverage is incomplete")
        for entry in row["lookups"]:
            channels, width, nb, *dtypes = entry["key"]
            kernel = entry["kernel"]
            dtype_count = dtypes_without_state[kernel]
            with_state = len(dtypes) > dtype_count
            expected_dtypes = ["torch.bfloat16"] * (3 if kernel == TARGETS[0] else 5)
            if kernel == TARGETS[0]:
                expected_dtypes += ["torch.int32", *(["torch.bfloat16"] if with_state else []), "torch.int32"]
            else:
                expected_dtypes += [
                    *(["torch.bfloat16"] if with_state else []),
                    "torch.float32",
                    "torch.int32",
                    "torch.int32",
                ]
            if (channels, width) != (CHANNELS, WIDTH) or dtypes != expected_dtypes:
                raise RuntimeError("Unexpected convolution key signature")
            actual.add((kernel, nb, with_state))
            if phase == "verify" and not entry["hit"]:
                raise RuntimeError("Fresh-process verification requires a native disk hit for every key")
        if phase == "verify" and row["candidate_calls"]:
            raise RuntimeError("Verification triggered a candidate benchmark")
    if actual != expected:
        raise RuntimeError(f"Missing or unexpected convolution signatures: {sorted(expected ^ actual)}")


def validated_probe_manifests(report: dict, phase: str, seed: Path) -> list[dict]:
    """Bind real probe coverage to the exact original Triton manifest files."""
    if report["phase"] != phase or Path(report["seed"]) != seed:
        raise ValueError(f"Wrong phase or cache path in {phase} probe report")
    ranks = report["ranks"]
    verify_coverage(ranks, phase)
    candidates = [row["candidate_calls"] for row in ranks]
    if any(type(count) is not int or count < 0 for count in candidates):
        raise ValueError(f"Invalid candidate counts in {phase} probe report")
    total = sum(candidates)
    if report["candidate_calls"] != total or (total == 0) != (phase == "verify"):
        raise ValueError(f"Unexpected candidate count in {phase} probe report")

    manifests = {}
    for row in ranks:
        for entry in row["lookups"]:
            kernel, key = entry["kernel"], entry["key"]
            relative = Path(entry["path"])
            path = seed / relative
            if (
                relative.is_absolute()
                or len(relative.parts) != 2
                or ".." in relative.parts
                or relative.name != f"{kernel}.autotune.json"
                or path.is_symlink()
                or path.resolve(strict=True) != path
            ):
                raise ValueError(f"Malformed manifest path in {phase} probe report: {relative}")
            if phase == "verify" and entry["hit"] is not True:
                raise ValueError(f"Verification did not record a native disk hit: {relative}")
            data = path.read_bytes()
            digest = sha256(data).hexdigest()
            manifest = json.loads(data)
            if (
                digest != entry["sha256"]
                or manifest["key"] != key
                or not any(
                    timings and all(math.isfinite(value) for value in timings)
                    for _, timings in manifest["configs_timings"]
                )
            ):
                raise ValueError(f"Invalid tuning manifest: {relative}")
            identity = {"kernel": kernel, "key": key, "path": str(relative), "sha256": digest, "bytes": len(data)}
            signature = (kernel, tuple(key))
            if manifests.setdefault(signature, identity) != identity:
                raise ValueError(f"Conflicting manifests for signature {signature}")

    if len({entry["path"] for entry in manifests.values()}) != len(TARGETS) * len(BUCKETS) * PAIR_SIZE:
        raise ValueError("Expected one unique manifest path for each of the 120 convolution signatures")
    return sorted(manifests.values(), key=lambda entry: entry["path"])


def seed_files(seed: Path) -> dict[Path, int]:
    files = {}
    for path in seed.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unsupported seed entry: {path}")
        if path.is_file():
            files[path.relative_to(seed)] = path.stat().st_size
    return files


def pack_cache(base: Path, warm_report: Path, destination: Path, report_path: Path) -> None:
    source_report = warm_report.read_bytes()
    warm = json.loads(source_report)
    heavy = Path(warm["seed"]).resolve(strict=True)
    if heavy == base or any(
        path.is_relative_to(source) for path in (destination, report_path) for source in (base, heavy)
    ):
        raise ValueError("Pack output paths must be outside the original cache seeds")
    manifests = validated_probe_manifests(warm, "warm", heavy)
    base_files = seed_files(base)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        copy_cache(base, staging, destination)
        if seed_files(staging).keys() != base_files.keys():
            raise ValueError("Packing did not preserve every base seed file")
        for entry in manifests:
            relative = Path(entry["path"])
            data = (heavy / relative).read_bytes()
            if sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Warm manifest changed during packing: {relative}")
            target = staging / relative
            target.parent.mkdir(exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
        files = seed_files(staging)
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    record = {
        "phase": "pack",
        "seed": str(destination),
        "base_seed": str(base),
        "source_seed": str(heavy),
        "source_report": str(warm_report),
        "source_report_sha256": sha256(source_report).hexdigest(),
        "base_file_count": len(base_files),
        "conv_manifest_count": len(manifests),
        "file_count": len(files),
        "bytes": sum(files.values()),
        "manifests": manifests,
    }
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("warm", "pack", "verify"), required=True)
    parser.add_argument("--seed", type=Path, required=True, help="base seed for warm/pack, published seed for verify")
    parser.add_argument("--output-seed", type=Path, help="new seed directory (warm or pack)")
    parser.add_argument("--warm-report", type=Path, help="path to the original warm report (pack only)")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if (args.phase in {"warm", "pack"}) != bool(args.output_seed) or args.timeout < 1:
        parser.error("--output-seed is required for warm or pack; --timeout must be positive")
    if (args.phase == "pack") != bool(args.warm_report):
        parser.error("--warm-report is required only for pack")
    seed = args.seed.resolve(strict=True)
    if not seed.is_dir() or not any(seed.glob("*/chunk_bwd_kernel_dqkwg.autotune.json")):
        parser.error("--seed must contain the existing GDN chunk cache")
    destination = args.output_seed.resolve() if args.output_seed else None
    report = args.report.resolve()
    if report.exists() or (destination is not None and destination.exists()):
        parser.error("Report and output seed must use new paths")
    if args.phase == "pack":
        pack_cache(seed, args.warm_report.resolve(strict=True), destination, report)
        return

    import ray
    from ray.util.placement_group import placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    start = time.monotonic()
    ray.init(address="auto")

    def get(ref):
        return ray.get(ref, timeout=max(0, args.timeout - (time.monotonic() - start)))

    placement = placement_group([{"CPU": 1, "GPU": 1}] * WORLD_SIZE, strategy="PACK")
    get(placement.ready())
    remote_worker = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0)(Worker)
    workers = [
        remote_worker.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=placement, placement_group_bundle_index=i
            )
        ).remote()
        for i in range(WORLD_SIZE)
    ]
    nodes = defaultdict(list)
    for worker, (node, gpu, _) in zip(workers, get([worker.location.remote() for worker in workers]), strict=True):
        nodes[node].append((gpu, worker))
    if len(nodes) != 4 or any(len({gpu for gpu, _ in ranks}) != 8 for ranks in nodes.values()):
        raise RuntimeError("Expected four nodes with eight distinct GPUs each")
    ordered = [worker for node in sorted(nodes) for _, worker in sorted(nodes[node])]
    stores = get([worker.listen.remote(seed, args.timeout) for worker in ordered[::PAIR_SIZE]])
    with tempfile.TemporaryDirectory(prefix=".fla-conv-ranks-", dir=report.parent) as scratch:
        shards = [Path(scratch) / str(rank) for rank in range(WORLD_SIZE)]
        results = get(
            [
                worker.run.remote(rank, *stores[rank // PAIR_SIZE], args.phase, seed, shards[rank], args.timeout)
                for rank, worker in enumerate(ordered)
            ]
        )
        verify_coverage(results, args.phase)
        if destination is not None:
            publish_cache(seed, shards, destination)
        with report.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "phase": args.phase,
                    "seed": str(destination or seed),
                    "elapsed_seconds": time.monotonic() - start,
                    "candidate_calls": sum(row["candidate_calls"] for row in results),
                    "ranks": results,
                },
                stream,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")


if __name__ == "__main__":
    main()
