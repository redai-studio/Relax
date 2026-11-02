# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Regenerate target-model responses between prepare_data and capture."""

from __future__ import annotations

import argparse
import asyncio
import signal
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Any

from examples.specforge.regen.adapter import ModelAdapter
from examples.specforge.regen.config import GenerationConfig
from examples.specforge.regen.managed import ServerConfig
from examples.specforge.regen.runner import regenerate
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def generation_limit(value: str) -> int | None:
    if value == "auto":
        return None
    try:
        limit = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected auto or a positive integer") from error
    if limit < 1:
        raise argparse.ArgumentTypeError("expected auto or a positive integer")
    return limit


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", required=True, choices=("qwen-dflash", "deepseek-v4-dspark"))
    parser.add_argument("--target-model-path", required=True, help="Local tokenizer/model snapshot used by capture")
    parser.add_argument(
        "--model-revision", required=True, help="Immutable target checkpoint revision, recorded for resume"
    )
    parser.add_argument(
        "--data-path",
        required=True,
        type=Path,
        help="Canonical JSONL; output is named <input_stem>_regen.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for generated data and regen_state/; defaults to the input file directory",
    )
    parser.add_argument("--sglang-tp-size", required=True, type=int, help="Total target tensor parallel size")
    parser.add_argument("--sglang-nnodes", type=int, default=1, help="Nodes per target engine; TP must divide evenly")
    parser.add_argument("--sglang-num-replicas", type=int, default=1, help="Independent target engines on Ray")
    parser.add_argument("--ray-address", default="local", help="local starts an owned runtime; otherwise Ray address")
    parser.add_argument("--sglang-startup-timeout", type=float, default=1800)
    parser.add_argument("--sglang-shutdown-timeout", type=float, default=30)
    parser.add_argument("--sglang-mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--sglang-chunked-prefill-size", type=int, default=4096)
    parser.add_argument(
        "--sglang-moe-runner-backend",
        help="Default: marlin for deepseek-v4-dspark, auto for qwen-dflash; explicit values override the profile",
    )
    parser.add_argument("--encoding-path", help="DSv4 encoding_dsv4.py; defaults to the target snapshot's encoding/")
    parser.add_argument("--reasoning", choices=("save", "disable"), default="save")
    parser.add_argument("--history-reasoning", choices=("drop", "preserve"), help="Default: Qwen drop, DSv4 preserve")
    parser.add_argument("--reasoning-effort", choices=("high", "max"), default="high", help="DSv4 encoder effort")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument(
        "--max-new-tokens",
        type=generation_limit,
        default=32768,
        help="Maximum new tokens (default: 32768); auto requires an explicit --max-length",
    )
    parser.add_argument(
        "--max-length",
        type=generation_limit,
        default=None,
        help="Optional full sequence budget; auto (default) uses the model context",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--concurrency", type=int, default=4, help="Total requests across all replicas; at least replicas"
    )
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-errors", action="store_true", help="With --resume, retry error events; keep successes/skips"
    )
    args = parser.parse_args(argv)
    if args.encoding_path and args.profile != "deepseek-v4-dspark":
        parser.error("--encoding-path is only supported with deepseek-v4-dspark")
    return args


async def run_with_signals(operation: Coroutine[Any, Any, dict]) -> int:
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    received = None

    def interrupt(signum: int) -> None:
        nonlocal received
        if received is None:
            received = signum
            task.cancel()

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        loop.add_signal_handler(sig, interrupt, sig)
    try:
        report = await operation
        return 2 if report["error"] or report["success"] == 0 else 0
    except asyncio.CancelledError:
        if received is None:
            raise
        logger.info(f"Stopped by signal {received}; use --resume to continue")
        return 128 + received
    finally:
        for sig, handler in previous.items():
            loop.remove_signal_handler(sig)
            signal.signal(sig, handler)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = GenerationConfig(**{key: getattr(args, key) for key in GenerationConfig.__dataclass_fields__})
    server_config = ServerConfig(
        **{
            key: getattr(args, key if key == "ray_address" else f"sglang_{key}")
            for key in ServerConfig.__dataclass_fields__
        }
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path, trust_remote_code=True, local_files_only=True)
    adapter = ModelAdapter(config, tokenizer, args.encoding_path)
    return asyncio.run(
        run_with_signals(
            regenerate(
                config,
                adapter,
                args.data_path,
                args.output_dir,
                server_config,
                concurrency=args.concurrency,
                timeout=args.request_timeout,
                max_attempts=args.max_attempts,
                resume=args.resume,
                retry_errors=args.retry_errors,
            )
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
