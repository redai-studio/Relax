# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPT must retain media while supervising text from every conversation
role."""

import json
import os
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from relax.engine.sft.dataset.streaming import SFTStreamingDataset


class Tokenizer:
    unk_token_id = -1
    eos_token_id = 9
    pad_token_id = 9
    chat_template = "test"

    def convert_tokens_to_ids(self, token):
        return {"<|image_pad|>": 3, "<|vision_start|>": 2, "<|vision_end|>": 4}.get(token, -1)

    def encode(self, text, add_special_tokens=False):
        assert text == "rendered"
        assert not add_special_tokens
        return [1, 2, 3, 4, 5, 9]


def dataset(tmp_path, **kwargs):
    path = tmp_path / "data.jsonl"
    path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "<image>question", "loss": False},
                    {"role": "assistant", "content": "answer", "loss": False},
                ],
                "images": ["image.png"],
            }
        )
        + "\n"
    )
    return SFTStreamingDataset(
        str(path),
        tokenizer=Tokenizer(),
        prompt_key="messages",
        training_mode="cpt",
        cpt_template="multimodal",
        multimodal_keys={"image": "images"},
        pad_token_ids=[3],
        prefetch_max_cached=0,
        **kwargs,
    )


def test_all_text_is_supervised_and_expanded_media_is_masked(tmp_path):
    ds = dataset(tmp_path)
    with patch("relax.engine.sft.dataset.streaming.render_to_text", return_value="rendered") as render:
        sample = ds._render_one(0)
    render.assert_called_once()
    assert sample.sample.images == ["image.png"]
    assert sample.rendered_text == "rendered"
    assert sample.short_mask.tolist() == [1, 0, 0, 0, 1, 1]
    media = {"pixel_values": torch.ones(1), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    processed = ds._build_processed(sample, [1, 2, 3, 3, 3, 4, 5, 9], media)
    assert processed.loss_mask.tolist() == [1, 0, 0, 0, 0, 0, 1, 1]
    assert processed.multimodal_train_inputs is media


def test_cpt_rejects_generation_only_prefix(tmp_path):
    ds = dataset(tmp_path, apply_chat_template_kwargs={"add_generation_prompt": True})
    with pytest.raises(ValueError, match="generation prompts"):
        ds._render_one(0)


def test_expanded_multimodal_cpt_cannot_be_truncated(tmp_path):
    ds = dataset(tmp_path, capacity=7, oversize_strategy="truncate_right")
    with patch("relax.engine.sft.dataset.streaming.render_to_text", return_value="rendered"):
        sample = ds._render_one(0)
    with pytest.raises(ValueError, match="misalign"):
        ds._build_processed(sample, [1, 2, 3, 3, 3, 4, 5, 9], {"pixel_values": torch.ones(1)})


def test_cpt_video_inserted_timestamps_skip_sft_alignment(tmp_path):
    ds = dataset(tmp_path)
    with patch("relax.engine.sft.dataset.streaming.render_to_text", return_value="rendered"):
        sample = ds._render_one(0)
    # A processor may add a timestamp before each expanded video frame.
    expanded = [1, 77, 2, 3, 3, 4, 78, 2, 3, 4, 5, 9]
    with patch("relax.engine.sft.dataset.streaming._expand_loss_mask_via_alignment") as align:
        processed = ds._build_processed(sample, expanded, {"pixel_values": torch.ones(1)})
    align.assert_not_called()
    assert processed.tokens.tolist() == expanded
    assert processed.loss_mask.tolist() == [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1]


def test_qwen4_cpt_preserves_native_tools_and_literal_tokens(tmp_path):
    model = os.environ.get("QWEN4_TEST_MODEL_DIR")
    if not model:
        pytest.skip("Set QWEN4_TEST_MODEL_DIR to a local Qwen4 checkpoint")
    from PIL import Image

    from relax.utils.data.processing_utils import load_processor, load_tokenizer
    from relax.utils.data.processor_pool import ProcessorPool
    from relax.utils.data.qwen4 import qwen4_chat_encoder

    image = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "white").save(image)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "The literal <|image_pad|> is text.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    messages = [
        {"role": "system", "content": "Follow the rule twice: rule, rule."},
        {"role": "user", "content": "Inspect <image>"},
        {"role": "assistant", "content": "<think>Check the evidence.</think>"},
        {"role": "tool_call", "content": json.dumps({"name": "lookup", "arguments": {}})},
        {"role": "tool_response", "content": "404 unavailable"},
        {"role": "assistant", "content": "<think>Keep this analysis.</think>Record found."},
    ]
    path = tmp_path / "tools.jsonl"
    path.write_text(
        json.dumps(
            {
                "messages": messages,
                "images": [str(image)],
                "tools": json.dumps(tools),
                "metadata": {"label": "No record."},
            }
        )
        + "\n"
    )
    tokenizer = load_tokenizer(model, trust_remote_code=True)
    # Independent reference: the checkpoint encoder receives explicit canonical messages.
    native_messages = [
        messages[0],
        {
            "role": "user",
            "content": [{"type": "text", "text": "Inspect "}, {"type": "image", "image": str(image)}],
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Check the evidence.",
            "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {}}}],
        },
        {"role": "tool", "content": "404 unavailable"},
        {"role": "assistant", "content": "Record found.", "reasoning_content": "Keep this analysis."},
    ]
    encoder = qwen4_chat_encoder(tokenizer)(tokenizer)
    native_ids, _ = encoder.to_tokens_and_labels(encoder.encode(native_messages, tools=tools, preserve_thinking=True))
    processor = load_processor(model, trust_remote_code=True)
    expected = processor(
        input_ids=native_ids, images=[Image.open(image)], return_tensors="pt", return_mm_token_type_ids=False
    )["input_ids"][0]
    pool = ProcessorPool(model, pool_size=1)
    try:
        ds = SFTStreamingDataset(
            str(path),
            tokenizer=tokenizer,
            processor_pool=pool,
            prompt_key="messages",
            tool_key="tools",
            multimodal_keys={"image": "images"},
            training_mode="cpt",
            cpt_template="multimodal",
            apply_chat_template_kwargs={"preserve_thinking": True},
            prefetch_max_cached=0,
        )
        sample = ds._process_one(0)
        assert torch.equal(sample.tokens, expected)
        visual_ids = [
            tokenizer.convert_tokens_to_ids(t) for t in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")
        ]
        expected_mask = torch.tensor([int(t not in visual_ids) for t in expected.tolist()])
        assert torch.equal(sample.loss_mask, expected_mask)
        assert sample.multimodal_train_inputs["image_grid_thw"].shape == (1, 3)

        def configured(mask):
            from relax.components.sft import _create_sft_train_dataset

            config = SimpleNamespace(
                prompt_data=str(path),
                input_key="messages",
                label_key=None,
                metadata_key="",
                tool_key="tools",
                system_prompt=None,
                multimodal_keys={"image": "images"},
                sft_training_mode="cpt",
                sft_cpt_template="multimodal",
                sft_cpt_loss_mask=mask,
                apply_chat_template_kwargs={"preserve_thinking": True},
                loss_type="sft",
            )
            return _create_sft_train_dataset(
                config,
                tokenizer=tokenizer,
                processor_pool=pool,
                capacity=40960,
                prefetch_buffer_size=0,
                prefetch_chunk_size=1,
                prefetch_num_workers=1,
                pad_token_ids=frozenset(),
                oversize_strategy="skip",
                oversize_custom_fn=None,
                invalid_multimodal_strategy="error",
                task_type="causal_lm",
                classification_sentinel_token_id=None,
            )._process_one(0)

        def check_text(processed, text, value):
            decoded, offsets = tokenizer.model.decode_with_offsets(processed.tokens.tolist())
            matches = list(re.finditer(re.escape(text), decoded))
            assert matches, text
            for match in matches:
                positions = [i for i, start in enumerate(offsets) if match.start() <= start < match.end()]
                assert positions
                assert processed.loss_mask[positions].tolist() == [value] * len(positions)

        default = configured({})
        assert torch.equal(default.tokens, expected)
        assert torch.equal(default.loss_mask, expected_mask)
        all_on = configured({"image": 1})
        assert torch.equal(all_on.tokens, expected)
        assert torch.equal(all_on.loss_mask, torch.ones_like(expected))
        from relax.utils.sft_utils import align_loss_mask_for_sft

        shifted = align_loss_mask_for_sft(all_on.loss_mask)
        assert shifted[:-1].tolist() == [1] * (len(expected) - 1)
        assert shifted[-1] == 0  # Packing still excludes the nonexistent next target.

        for system, tools_on, user, assistant, call, reply in [(0, 1, 0, 1, 0, 1), (1, 0, 1, 0, 1, 0)]:
            processed = configured(
                {
                    "system": system,
                    "tools": tools_on,
                    "user": user,
                    "assistant": assistant,
                    "tool_call": call,
                    "tool_response": reply,
                    "image": 1,
                }
            )
            assert torch.equal(processed.tokens, expected)
            check_text(processed, "Follow the rule twice: rule, rule.", system)
            check_text(processed, "Inspect ", user)
            check_text(processed, "Check the evidence.", assistant)
            check_text(processed, "Keep this analysis.", assistant)
            check_text(processed, "Record found.", assistant)
            check_text(processed, "<function=lookup>\n", call)
            check_text(processed, "404 unavailable", reply)
            check_text(processed, "The literal <|image_pad|> is text.", tools_on)
            assert processed.loss_mask[torch.isin(expected, torch.tensor(visual_ids))].unique().tolist() == [user]

        all_off = configured(
            {key: 0 for key in ("system", "tools", "user", "assistant", "tool_call", "tool_response", "image")}
        )
        assert torch.equal(all_off.loss_mask, torch.zeros_like(expected))
    finally:
        pool.shutdown()
