# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Aggregate one HY4 calibration step.

The launcher only needs Python.
"""

import fcntl
import json
import os
import sys
from pathlib import Path


def write_counts(root: str, routes: dict, cp, width: int) -> None:
    import torch
    import torch.distributed as dist

    # The stage calls this once per microbatch, outside the checkpointed
    # layers. Count physical assignments, including padding, exactly once.
    ids = torch.stack([t.flatten() for t in routes.values()])
    counts = ids.new_zeros((len(routes), width))
    counts.scatter_add_(1, ids, torch.ones_like(ids))
    dist.all_reduce(counts, group=cp)
    if cp.rank() == 0:
        path = Path(root)
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"stage-{min(map(int, routes))}.jsonl").open("a") as out:
            fcntl.flock(out.fileno(), fcntl.LOCK_EX)
            try:
                print(json.dumps(dict(zip(routes, counts.tolist(), strict=True))), file=out, flush=True)
            finally:
                fcntl.flock(out.fileno(), fcntl.LOCK_UN)


def aggregate(root: Path, max_tokens: int = 262144) -> dict[str, list[int]]:
    result = {}
    batches = set()
    for first, stop in ((1, 21), (21, 42)):
        layers = {str(i) for i in range(first, stop)}
        lines = (root / f"stage-{first}.jsonl").read_text().splitlines()
        batches.add(len(lines))
        for line in lines:
            part = json.loads(line)
            if set(part) != layers:
                raise ValueError("Incomplete HY4 calibration stage")
            for key, counts in part.items():
                if len(counts) != 512 or any(type(x) is not int or x < 0 for x in counts):
                    raise ValueError("Invalid HY4 routing counts")
                if not 0 < sum(counts) <= max_tokens * 16:
                    raise ValueError("Invalid HY4 pack size")
                total = result.setdefault(key, [0] * 512)
                result[key] = [a + b for a, b in zip(total, counts, strict=True)]
    if len(batches) != 1 or 0 in batches or len({sum(v) for v in result.values()}) != 1:
        raise ValueError("HY4 calibration stages disagree")
    return result


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    data = aggregate(directory, int(os.environ.get("SEQ_LENGTH", "262144")))
    with (directory / "loads.json").open("x") as f:
        json.dump(data, f)
