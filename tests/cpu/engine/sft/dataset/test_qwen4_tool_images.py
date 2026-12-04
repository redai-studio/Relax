# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Offline regression for the checkpoint's parallel tool result ordering."""

import json
import os

import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer

from relax.engine.sft.dataset.streaming import SFTStreamingDataset
from relax.utils.data.processor_pool import ProcessorPool


def test_qwen4_tool_reply_order_keeps_pixels_with_their_calls(tmp_path):
    model = os.getenv("QWEN4_SOURCE_DIR")
    if not model:
        pytest.skip("Set QWEN4_SOURCE_DIR to a local checkpoint with Qwen4's processor and tokenizer.")

    colors = ["red", "blue"]
    paths = {color: str(tmp_path / f"{color}.png") for color in colors}
    for color, path in paths.items():
        Image.new("RGB", (256, 256), color=color).save(path)
    calls = [{"id": c, "type": "function", "function": {"name": "look", "arguments": {"color": c}}} for c in colors]
    answer = "The first square is red."

    def row(order):
        return {
            "messages": [
                {"role": "user", "content": "Look at both squares."},
                {"role": "assistant", "content": "", "tool_calls": calls, "learn": False},
                *[{"role": "tool", "tool_call_id": c, "content": f"Result for {c}: <image>"} for c in order],
                {"role": "assistant", "content": answer},
            ],
            "images": [paths[c] for c in order],
        }

    data = tmp_path / "tool_replies.jsonl"
    data.write_text("\n".join(json.dumps(row(order)) for order in (colors, colors[::-1])) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    pool = ProcessorPool(model, pool_size=1)
    try:
        dataset = SFTStreamingDataset(
            str(data),
            tokenizer=tokenizer,
            processor_pool=pool,
            prompt_key="messages",
            multimodal_keys={"image": "images"},
            pad_token_ids={image_pad},
            prefetch_max_cached=0,
        )
        ordered, reversed_results = dataset.get_batch_by_indices([0, 1])
    finally:
        pool.shutdown()

    assert torch.equal(ordered.tokens, reversed_results.tokens)
    assert torch.equal(ordered.loss_mask, reversed_results.loss_mask)
    pad_positions = ordered.tokens == image_pad
    assert pad_positions.any() and not ordered.loss_mask[pad_positions].any()
    learned = tokenizer.decode(ordered.tokens[ordered.loss_mask.bool()].tolist())
    assert answer in learned and "Result for" not in learned
    first, second = ordered.multimodal_train_inputs["pixel_values"].chunk(2)
    assert not torch.equal(first, second)  # Equal grids must still distinguish the two images.
    for key in ("image_grid_thw", "pixel_values"):
        assert torch.equal(ordered.multimodal_train_inputs[key], reversed_results.multimodal_train_inputs[key]), key
