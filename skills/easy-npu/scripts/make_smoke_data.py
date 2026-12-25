# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Create small deterministic arithmetic examples for isolated NPU training
checks."""

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data_dir", type=Path, help="new directory for grpo.jsonl and sft.jsonl")
    output = cli.parse_args().data_dir
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(1234)
    with (
        (output / "grpo.jsonl").open("x", encoding="utf-8") as rl,
        (output / "sft.jsonl").open("x", encoding="utf-8") as sft,
    ):
        for _ in range(64):
            # Large products tend to be uniformly wrong and small ones uniformly correct.
            # Use an exact digit question with a bounded answer space instead.
            a, b = rng.randrange(10000, 99999), rng.randrange(10000, 99999)
            answer = str((a * b // 1000) % 2)
            question = (
                f"Consider the decimal product of {a} and {b}. Is its thousands digit odd? "
                "Give 1 for odd and 0 for even. Do not show the calculation. "
                + r"Reply in the exact format Answer: \boxed{integer}"
            )
            prompt = [{"role": "user", "content": question}]
            reply = {"role": "assistant", "content": r"Answer: \boxed{" + answer + "}"}
            print(json.dumps({"prompt": prompt, "label": answer}, ensure_ascii=False), file=rl)
            print(json.dumps({"messages": [*prompt, reply]}, ensure_ascii=False), file=sft)


if __name__ == "__main__":
    main()
