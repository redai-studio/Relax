# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check evidence from a blocking Qwen3.5 Megatron smoke run.

Never load checkpoint pickles.
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(line: str) -> str:
    return ANSI_SGR_RE.sub("", line)


def check_transfers(log: Path, last_step: int, start_step: int = 0) -> None:
    """Training partitions and JSONL dump boundaries can differ with partial
    rollout."""
    counts = defaultdict(int)
    pattern = re.compile(r"Batch (\d+) transferred successfully for rollout_id: (\d+)")
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            if match := pattern.search(strip_ansi(line)):
                counts[int(match[2])] += int(match[1])
    if counts != dict.fromkeys(range(start_step, last_step + 1), 8):
        raise ValueError(f"expected 8 groups transferred to each training partition, got {dict(counts)}")


def check_rewards(root: Path, step: int, response_limit: int | None, fully_async: bool) -> dict:
    folder = root / "rollout_result/train"
    # The last generation may backfill a previous training partition. One dump
    # can cover several partitions and an empty generation produces no file.
    dumps = range(step + 2) if fully_async else [step]
    rows = []
    for dump in dumps:
        path = folder / f"{dump}.jsonl"
        if fully_async and not path.exists():
            continue
        with path.open(encoding="utf-8") as file:
            batch = [json.loads(line) for line in file]
        if any(row["rollout_id"] != dump for row in batch):
            raise ValueError(f"wrong rollout in {path}")
        if {row["sample_index"] for row in batch} != set(range(len(batch))):
            raise ValueError(f"missing or duplicated sample index in {path}")
        rows.extend(batch)
    expected = 8 * (step + 1 if fully_async else 1)
    if len(rows) != 4 * expected:
        raise ValueError(f"expected {4 * expected} distinct samples, got {len(rows)}")
    groups = defaultdict(list)
    scored = defaultdict(set)
    truncated = 0
    for row in rows:
        if row["status"] == "truncated":
            if not response_limit or row["response_token_count"] != response_limit:
                raise ValueError("unexpected truncation; verify the configured response limit")
            truncated += 1
        elif row["status"] != "completed":
            raise ValueError(f"unfinished sample: {row['status']}")
        score = row["reward"]["score"]
        if score not in (-1, 1):
            raise ValueError("expected DAPO scores of -1 or 1")
        groups[row["group_index"]].append(score)
        if row["status"] == "completed" and row["reward"]["pred"] != "[INVALID]":
            scored[row["group_index"]].add(score)
    if len(groups) != expected or any(len(scores) != 4 for scores in groups.values()):
        raise ValueError(f"expected {expected} groups of 4 samples")
    # Truncation and format errors alone must not create the evidence of learning.
    mixed = sum(len(scores) > 1 for scores in scored.values())
    invalid = sum(row["reward"].get("pred") == "[INVALID]" for row in rows)
    if not mixed:
        raise ValueError(
            f"no mixed valid answers within a group ({invalid} invalid predictions); check Answer: format"
        )
    return {"samples": len(rows), "mixed_valid_groups": mixed, "truncated": truncated, "invalid_predictions": invalid}


def check_step(log: Path, step: int, task: str) -> dict:
    batch = 32 if task == "grpo" else 8
    record = None
    step_pattern = re.compile(rf"(?:^|\s|=>\s*)step {step}:\s")
    with log.open(encoding="utf-8", errors="replace") as lines:
        for raw_line in lines:
            line = strip_ansi(raw_line)
            if step_pattern.search(line) and "'train/grad_norm'" in line:
                record = line
    if not record:
        raise ValueError(f"no actor metrics for step {step}")
    raw = dict(re.findall(r"'train/(grad_norm|loss|global_batch_size|mtp_loss)': ([^,}]+)", record))
    metrics = {name: float(raw[name]) for name in ("loss", "grad_norm", "global_batch_size")}
    if task == "mtp":
        metrics["mtp_loss"] = float(raw["mtp_loss"])
        if metrics["mtp_loss"] <= 0:
            raise ValueError("expected a positive MTP loss")
    if not all(math.isfinite(value) for value in metrics.values()) or metrics["grad_norm"] <= 0:
        raise ValueError(f"expected finite training metrics with a positive gradient norm, got {metrics}")
    if metrics["global_batch_size"] != batch:
        raise ValueError(f"expected a smoke batch of {batch}, got {metrics['global_batch_size']}")
    return metrics


def check_files(root: Path, step: int) -> int:
    tracker = root / "latest_checkpointed_iteration.txt"
    if int(tracker.read_text(encoding="utf-8")) != step:
        raise ValueError(f"checkpoint tracker does not point to iteration {step}")
    iteration = root / f"iter_{step:07d}"
    shards = list(iteration.glob("*.distcp"))
    if not shards:
        raise ValueError(f"no distributed checkpoint shards in {iteration}")
    for path in (iteration / "common.pt", iteration / ".metadata", *shards):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty checkpoint file: {path}")
    return len(shards)


def check_sft_resume(log: Path) -> None:
    """Verify the one-step to two-step extension on the 64-example SFT smoke
    dataset."""
    loaded = restored = advanced = False
    step0_pattern = re.compile(r"(?:^|\s|=>\s*)step 0:\s")
    with log.open(encoding="utf-8", errors="replace") as lines:
        for raw_line in lines:
            line = strip_ansi(raw_line)
            if "successfully loaded checkpoint" in line and re.search(r"at iteration\s+0\b", line):
                loaded = True
            if "Restored SFT data boundary step=1 epoch=0 position=8" in line:
                restored = True
            if "Saved SFT data boundary next_step=2 epoch=0 position=16" in line:
                advanced = True
            if step0_pattern.search(line) and "'train/grad_norm'" in line:
                raise ValueError("the resume log includes a repeated first step")
    if not (loaded and restored and advanced):
        raise ValueError("missing checkpoint restore or SFT data positions 8 → 16")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["grpo", "sft", "mtp"])
    cli.add_argument("log", type=Path, help="log of a successful blocking submission")
    cli.add_argument("checkpoint", type=Path, help="the experiment directory with the -smoke suffix")
    cli.add_argument("--step", type=int, default=0, help="zero-based rollout and checkpoint iteration")
    cli.add_argument(
        "--start-step",
        type=int,
        default=0,
        help="first zero-based iteration expected in this log (use with --fully-async on separate resume logs)",
    )
    cli.add_argument("--fully-async", action="store_true", help="verify GRPO transfers and steps from --start-step")
    cli.add_argument("--response-limit", type=int, help="allow truncation only at this exact token limit")
    cli.add_argument("--sft-resume", action="store_true", help="verify a second SFT step restored from step 0")
    args = cli.parse_args()
    try:
        root, step = args.checkpoint, args.step
        result = {"task": args.task, "iteration": step}
        if args.sft_resume:
            if step != 1 or args.task == "grpo":
                raise ValueError("--sft-resume requires sft or mtp with --step 1")
            check_sft_resume(args.log)
            result["restored_iteration"] = 0
        if step < 0 or args.start_step < 0 or args.start_step > step:
            raise ValueError("expected 0 <= --start-step <= --step")
        if args.fully_async:
            if args.task != "grpo":
                raise ValueError("--fully-async requires grpo")
            check_transfers(args.log, step, args.start_step)
        if args.task == "grpo":
            result.update(check_rewards(root, step, args.response_limit, args.fully_async))
        if args.fully_async:
            result["steps"] = [
                {"iteration": idx, **check_step(args.log, idx, args.task)} for idx in range(args.start_step, step + 1)
            ]
        else:
            result.update(check_step(args.log, step, args.task))
        result["checkpoint_shards"] = check_files(root, step)
        print(json.dumps(result))
    except (ValueError, TypeError, KeyError, OSError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
