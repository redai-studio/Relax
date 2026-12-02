# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Summarize single-node GPU activity with and without Hybrid phase markers."""

import argparse
import json
import re
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from pathlib import Path


LOG_TIME = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PHASE = re.compile(r"Hybrid GPU phase step=(\d+) phase=(\w+)")
PHASE_ORDER = {
    phase: index
    for index, phase in enumerate(
        (
            "rollout_resume",
            "rollout_serving",
            "rollout_park",
            "actor_training",
            "publication_wait",
            "actor_park",
            "publication",
            "parked",
            "actor_resident",
        )
    )
}
ACTOR_DEVICES = re.compile(r"\[actor\] Placement group initialized: .*?, \[[^\]]*\], \[([0-9, ]+)\]\)")


def read_phases(path: Path) -> tuple[list[datetime], list[str], bool, datetime | None, datetime | None]:
    explicit = []
    inferred = []
    rank_zero_pid = None
    rollout_start = training_end = None
    for raw in path.open(errors="replace"):
        line = ANSI.sub("", raw)
        if (clock := LOG_TIME.search(line)) is None:
            continue
        timestamp = datetime.fromisoformat(clock.group())
        if "Starting rollout step 0:" in line:
            rollout_start = timestamp
        elif "All training steps finished" in line:
            training_end = timestamp
        if marker := PHASE.search(line):
            explicit.append((timestamp, int(marker[1]), marker[2]))
        if re.search(r"\b(?:Hybrid \w+|Dyna Hybrid) admitted version\b", line):
            inferred.append((timestamp, "rollout_serving"))
        elif re.search(r"\b(?:Hybrid \w+|Dyna Hybrid) (?:parked before|stays parked because) train_", line):
            inferred.append((timestamp, "actor_wake"))
        if "[Rank 0] Memory-Usage" in line and (match := re.search(r"MegatronTrainRayActor pid=(\d+)", line)):
            rank_zero_pid = match[1]
        if "MegatronTrainRayActor" in line and "data from transfer queue for train_hybrid" in line:
            inferred.append((timestamp, "actor_training"))
        if rank_zero_pid and f"MegatronTrainRayActor pid={rank_zero_pid}" in line:
            if "relax.utils.training.train_metric_utils:" in line and "perf/actor_train_compute_time" in line:
                inferred.append((timestamp, "post_train_publication_wait"))
            elif "Pausing generation on all rollout nodes" in line:
                inferred.append((timestamp, "publication"))
    if explicit:
        # Rollout and Actor logs travel independently. Order events recorded
        # in the same second by the handoff that generated them.
        explicit.sort(key=lambda row: (row[0], row[1], PHASE_ORDER.get(row[2], 0)))
        changes = [(timestamp, phase) for timestamp, _, phase in explicit]
    else:
        changes = sorted(inferred, key=lambda row: row[0])
    return [row[0] for row in changes], [row[1] for row in changes], bool(explicit), rollout_start, training_end


def summarize_nvml(path: Path, driver: Path, training_gpus: set[int], cadence: float = 1.0) -> dict:
    phase_times, phase_names, explicit, rollout_start, training_end = read_phases(driver)
    samples = defaultdict(list)
    for line in path.open():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("gpu") in training_gpus:
            timestamp = datetime.strptime(item["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            samples[item["gpu"]].append((timestamp, item["utilization"]))

    totals = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for gpu, series in samples.items():
        for (when, usage), (next_when, _) in zip(series, series[1:]):
            span = (next_when - when).total_seconds()
            if not 0 < span <= 2.5 * cadence:
                continue
            phase_index = bisect_right(phase_times, when) - 1
            cuts = [when, next_when]
            cuts.extend(phase_times[phase_index + 1 : bisect_right(phase_times, next_when)])
            cuts.extend(bound for bound in (rollout_start, training_end) if bound and when < bound < next_when)
            boundaries = sorted(set(cuts))
            for left, right in zip(boundaries, boundaries[1:]):
                phase_index = bisect_right(phase_times, left) - 1
                phase = phase_names[phase_index] if phase_index >= 0 else "startup"
                buckets = ["overall", f"gpu_{gpu}", phase]
                if (
                    rollout_start is not None
                    and rollout_start <= left
                    and (training_end is None or left < training_end)
                ):
                    buckets.extend(("training_window", f"training_window_gpu_{gpu}", f"training_window_phase_{phase}"))
                interval = (right - left).total_seconds()
                for bucket in buckets:
                    record = totals[bucket]
                    record[0] += interval
                    record[1] += interval * (usage == 0)
                    record[2] += interval * (usage <= 5)
                    record[3] += interval * usage

    def report(item):
        duration, zero, low, utilization = item
        return {
            "gpu_seconds": round(duration, 2),
            "zero_gpu_seconds": round(zero, 2),
            "zero_percent": round(100 * zero / duration, 2),
            "at_most_five_percent": round(100 * low / duration, 2),
            "mean_gpu_utilization": round(utilization / duration, 2),
        }

    return {
        "phase_source": "explicit" if explicit else "inferred",
        "training_gpus": sorted(samples),
        "rollout_start": rollout_start,
        "training_end": training_end,
        "sample_start": min((rows[0][0] for rows in samples.values()), default=None),
        "sample_end": max((rows[-1][0] for rows in samples.values()), default=None),
        "duty": {name: report(metrics) for name, metrics in totals.items()},
    }


def training_devices(path: Path) -> set[int]:
    with path.open(errors="replace") as stream:
        for line in stream:
            if match := ACTOR_DEVICES.search(ANSI.sub("", line)):
                return {int(value) for value in match[1].split(",")}
    raise ValueError("The driver log has no Actor placement group. Supply --training-gpus explicitly.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvml", type=Path)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--training-gpus", nargs="+", type=int)
    args = parser.parse_args()
    devices = set(args.training_gpus) if args.training_gpus else training_devices(args.driver)
    result = summarize_nvml(args.nvml, args.driver, devices)
    print(json.dumps(result, default=str, indent=2))


if __name__ == "__main__":
    main()
