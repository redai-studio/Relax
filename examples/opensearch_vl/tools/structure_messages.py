# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Convert prepared OpenSearch-VL trajectories to structured assistant
messages."""

import argparse
import json
import re
from pathlib import Path

from common import extract_calls


def structure_messages(messages: list[dict]) -> None:
    for message in messages:
        if message["role"] != "assistant":
            continue
        content = message["content"]
        calls = extract_calls(content)
        if calls:
            message["tool_calls"] = [{"type": "function", "function": call} for call in calls]
            content = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL)
        # A few answers have a visible preamble before the reasoning block.
        thought = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
        if thought:
            message["reasoning_content"] = thought[1].strip()
            content = content[: thought.start()] + content[thought.end() :]
        message["content"] = content.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Output directory of prepare_data.py")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the structured JSONL splits")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val", "test"):
        name = f"{split}.jsonl"
        with (args.source / name).open() as source, (args.output / name).open("x") as output:
            for line in source:
                row = json.loads(line)
                structure_messages(row["messages"])
                output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
