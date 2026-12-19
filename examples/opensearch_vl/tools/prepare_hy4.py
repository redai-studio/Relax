# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Create a separate OpenSearch-VL tree with a shorter training system
message."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    args = argparse.ArgumentParser()
    args.add_argument("source", type=Path)
    args.add_argument("target", type=Path)
    opt = args.parse_args()
    source = opt.source.resolve(strict=True)
    target = opt.target.resolve()
    if source in target.parents or target.exists():
        raise ValueError("Use a new directory outside the source")
    system = 'You are an advanced **Visual Investigation Agent**. Your goal is to answer user questions with maximum precision by proactively using a suite of powerful image processing and retrieval tools.\n\n## Output rules\n1.  **Single Action Per Turn**: Output only ONE `<tool_call>` per turn. Wait for the result before proceeding.\n2.  **Tool Call Format**: Always use `<tool_call>` XML tag with JSON format: `<tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>`\n3.  **Image References**: Start with `img_1`. Results from tools become `img_2`, `img_3`, etc. Always operate on the *latest* best version of the image.\n4.  **Final Answer**: When you have sufficient information, output the final answer in <response>...</response>.'

    def sha(s: str) -> str:
        return hashlib.sha256(s.encode()).hexdigest()

    if sha(system) != "a287199df0f06806dca805871a5bead0ea941c485e392d198592937871e40fe7":
        raise ValueError("Changed short instruction")
    ids = set()
    target.mkdir(parents=True)
    new = hashlib.sha256()
    with (source / "train.jsonl").open() as f, (target / "train.part").open("xb") as out:
        for line in f:
            row = json.loads(line)
            if row["id"] in ids:
                raise ValueError("Duplicate id")
            ids.add(row["id"])
            m = row["messages"][0]
            if (
                m["role"] != "system"
                or sha(m["content"]) != "c487fefcf152f70a86bb1d72e879640e5a4d1f9e922e2b5cf681a76a5f30c71e"
            ):
                raise ValueError("Unexpected original instruction")
            m["content"] = system
            b = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
            out.write(b)
            new.update(b)
    if len(ids) != 34607:
        raise ValueError("Unexpected number of training rows")
    for name in ("images", "val.jsonl", "test.jsonl"):
        (target / name).symlink_to((source / name).resolve(strict=True))
    os.rename(target / "train.part", target / "train.jsonl")
    print(len(ids), new.hexdigest())


if __name__ == "__main__":
    main()
