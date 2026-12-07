#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Prepare boxed-answer DAPO Math prompts with Qwen4's native chat-template
token IDs."""

import argparse
import hashlib
import json
from pathlib import Path


def boxed_messages(messages: list[dict]) -> list[dict]:
    """Replace the known DAPO Answer wrapper, leaving the problem text
    unchanged."""
    prefix = (
        "Solve the following math problem step by step. The last line of your response should be of the form "
        "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
    )
    suffix = '\n\nRemember to put your answer on its own line after "Answer:".'
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ValueError("expected the single-user-message DAPO Math dataset")
    content = messages[0]["content"]
    if not isinstance(content, str) or not content.startswith(prefix) or not content.endswith(suffix):
        raise ValueError("unrecognized DAPO answer wrapper; inspect the dataset before changing instructions")
    # Match the boxed Answer instruction in Miles' zhuzilin/dapo-math-17k data.
    boxed_prefix = prefix.replace("Answer: $Answer", "Answer: \\boxed{$Answer}")
    return [{"role": "user", "content": boxed_prefix + content[len(prefix) :]}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Checkpoint containing the native tokenizer")
    parser.add_argument("--source", type=Path, required=True, help="Original DAPO Math parquet")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file; existing files are never replaced")
    parser.add_argument("--limit", type=int, default=0, help="Limit eligible prompts; 0 keeps all (default)")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    if args.output.exists():
        parser.error("--output already exists; use the existing prepared data or choose a new file")

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    source = pq.ParquetFile(args.source)
    unique: dict[str, tuple[list[dict], str]] = {}
    conflicting: set[str] = set()
    scanned = 0
    # Scan the full source before limiting output because conflicting labels can appear later.
    for batch in source.iter_batches(batch_size=8192, columns=["prompt", "reward_model"]):
        for row in batch.to_pylist():
            scanned += 1
            messages = row["prompt"]
            key = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            label = row["reward_model"]["ground_truth"]
            if not isinstance(label, str) or not label.strip():
                raise ValueError("DAPO Math ground_truth must be a nonempty string")
            if key in unique:
                if unique[key][1] != label:
                    conflicting.add(key)
            else:
                unique[key] = (messages, label)

    rows: list[dict] = []
    for key, (messages, label) in unique.items():
        if key in conflicting:
            continue
        ids = tokenizer.apply_chat_template(
            boxed_messages(messages),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
            return_dict=False,
        )
        if not isinstance(ids, list) or any(type(token_id) is not int or token_id < 0 for token_id in ids):
            raise ValueError("native chat template must return a list of non-negative integer token IDs")
        if not 0 < len(ids) <= 2048:
            continue
        rows.append(
            {
                # Display only: the actor and rollout both consume metadata IDs.
                "prompt": tokenizer.decode(ids, skip_special_tokens=False),
                "label": label,
                "metadata": {
                    "prompt_token_ids": ids,
                    "source_prompt_sha256": key,
                    "answer_format": "boxed",
                },
            }
        )
        if args.limit and len(rows) >= args.limit:
            break
    if not rows or len(rows) < args.limit:
        raise ValueError(f"only {len(rows)} distinct eligible prompts; expected {args.limit}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "source_rows": source.metadata.num_rows,
                "scanned_rows": scanned,
                "unique_prompts": len(unique),
                "excluded_label_conflicts": len(conflicting),
                "prepared_prompts": len(rows),
                "answer_format": "boxed",
                "tokenizer": type(tokenizer).__name__,
                "model": str(args.model.resolve()),
                "output": str(args.output.resolve()),
                "max_prompt_tokens": max((len(row["metadata"]["prompt_token_ids"]) for row in rows), default=0),
            }
        )
    )


if __name__ == "__main__":
    main()
