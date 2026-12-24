# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Capture complete rendered requests on stage-owned, single-node TP
replicas."""

import json
import threading
from argparse import Namespace
from pathlib import Path

from examples.specforge.config import ServerConfig, SpecforgeWorkflowConfig
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _shards(source: Path, work: Path, count: int, report: dict) -> list[tuple[Path, int]]:
    """Contiguous, token-balanced shards.

    Keep the original feature indices.
    """
    count = min(count, report["samples"])
    if count == 1:
        return [(source, 0)]
    shards = []
    tokens = rows = 0
    with source.open(encoding="utf-8") as stream:
        output = None
        try:
            for line in stream:
                if rows == report["samples"]:
                    break
                if not line.strip():
                    continue
                if output is None or (len(shards) < count and tokens * count >= len(shards) * report["tokens"]):
                    if output:
                        output.close()
                    path = work / f"input-{len(shards)}.jsonl"
                    shards.append((path, rows))
                    output = path.open("w", encoding="utf-8")
                output.write(line)
                tokens += json.loads(line)["tokens"]
                rows += 1
        finally:
            if output:
                output.close()
    return shards


def capture_features(
    config: SpecforgeWorkflowConfig,
    source: Path,
    work: Path,
    output: Path,
    report: dict,
    model_type: str,
    node_group: str | None,
) -> None:
    import ray
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    from examples.specforge.data.capture.client import capture_preformatted
    from examples.specforge.data.capture.config import capture_engine_options
    from examples.specforge.data.capture.patch import run_scheduler_process_with_capture
    from examples.specforge.relax_adapter.target_pool import TargetEnginePool

    options = config.capture
    if options.replica_limit is not None and options.num_replicas > options.replica_limit:
        raise ValueError(
            f"capture needs {options.num_replicas} replicas x TP={options.tp_size}; job quota fits {options.replica_limit}"
        )
    shards = _shards(source, work, options.num_replicas, report)
    algorithm = config.draft.algorithm
    max_length = options.context_length or report["max_tokens"]
    inflight = work / "inflight"
    inflight.mkdir()
    server = ServerConfig(
        options.tp_size,
        node_group=node_group,
        num_replicas=len(shards),
        startup_timeout=options.startup_timeout,
        mem_fraction_static=options.mem_fraction_static,
        moe_runner_backend="marlin" if algorithm == "dspark" else "auto",
    )
    overrides = capture_engine_options(max_length, options.batch_size, options.prefill_tokens, algorithm=algorithm)
    if model_type == "kimi_k3":
        # Requests carry complete XTML token IDs. Keep the native K3 wrapper
        # for checkpoint loading, but bypass media processing and detokenization.
        overrides.update(enable_multimodal=False, skip_tokenizer_init=True)
    pool = TargetEnginePool(
        config.target.model_path,
        config.draft.seed,
        server,
        len(shards) * options.batch_size,
        threading.Event(),
        overrides={**overrides, "watchdog_timeout": 3600, "trust_remote_code": config.target.trust_remote_code},
        scheduler_entrypoint=run_scheduler_process_with_capture,
        env_vars={
            "RELAX_DSPARK_CAPTURE_DIR": str(inflight),
            "RELAX_DSPARK_CAPTURE_LAYER_IDS": ",".join(map(str, options.aux_layer_ids)),
            "RELAX_SPECFORGE_CAPTURE_MODEL_TYPE": model_type,
        },
    )
    pending = []
    parts = []
    try:
        pool.start()
        # The engine owns every GPU/CPU bundle; its CPU client runs beside it.
        worker = ray.remote(num_cpus=0, max_retries=0)(capture_preformatted)
        for rank, (path, first) in enumerate(shards):
            part = output if len(shards) == 1 else work / f"features-{rank}"
            part.mkdir(exist_ok=True)
            parts.append(part)
            args = Namespace(
                target_model_path=config.target.model_path,
                trust_remote_code=config.target.trust_remote_code,
                draft_model_config=config.draft.config_path,
                data_path=str(path),
                output_path=str(part),
                capture_dir=str(inflight),
                server_url=pool.urls[rank],
                max_length=max_length,
                num_samples=report["samples"] if len(shards) == 1 else None,
                batch_size=options.batch_size,
                file_group_size=2000,
                prefill_tokens=options.prefill_tokens,
                request_timeout=options.request_timeout,
                server_wait_timeout=options.startup_timeout,
            )
            placement = PlacementGroupSchedulingStrategy(placement_group=pool.pg, placement_group_bundle_index=rank)
            pending.append(worker.options(scheduling_strategy=placement).remote(args, first, pool.headers))
        while pending:
            ready, pending = ray.wait(pending, num_returns=1)
            ray.get(ready[0])
    finally:
        try:
            for ref in pending:
                try:
                    ray.cancel(ref, force=True)
                except Exception:
                    logger.exception("Could not cancel capture client")
            if pending:
                _, unfinished = ray.wait(pending, num_returns=len(pending), timeout=30)
                if unfinished:
                    raise RuntimeError("capture clients did not stop within 30 seconds")
        finally:
            pool.close()
    if len(parts) > 1:
        for part in parts:
            for path in part.glob("*/*.ckpt"):
                destination = output / path.relative_to(part)
                destination.parent.mkdir(exist_ok=True)
                path.rename(destination)
