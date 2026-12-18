# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pickle
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from relax.models.deepseekv41 import sft
from relax.utils.chat_template import encode_generation_ids
from relax.utils.data.data_utils import check_sample_length, process_raw_sample


def test_sft_preserves_literal_tokens_and_supervision_across_processor_ipc(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the template's two delimiters are controls. The same spelling occurs in both messages.
    literal = Tokenizer(BPE(vocab={"<": 0, "x": 1, ">": 2, "答": 3}, merges=[]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=literal)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<x>"]})
    control = tokenizer.convert_tokens_to_ids("<x>")
    tokenizer.relax_sft_adapter = SimpleNamespace(model_dir="test")
    reference = SimpleNamespace(_literal_tokenizer=lambda *_: (literal, {"<x>": control}))
    monkeypatch.setattr(sft, "_reference", lambda *_: reference)

    text = sft._AnnotatedPrompt("<x><x>答<x><x>")
    text.special_spans = ((3, 6), (10, 13))
    ids, mask = sft.compact_ids_and_mask(tokenizer, pickle.loads(pickle.dumps(text)), [(6, 13)])
    assert ids.tolist() == [0, 1, 2, control, 3, 0, 1, 2, control]
    assert mask.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_generation_preserves_literal_ids_for_rollout_and_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    literal = Tokenizer(BPE(vocab={"<": 0, "x": 1, ">": 2}, merges=[]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=literal, chat_template="{{ messages[0].content }}<x>")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<x>"]})
    control = tokenizer.convert_tokens_to_ids("<x>")
    tokenizer.relax_generation_encoder = partial(sft._encode_generation_prompt, "test")
    messages = [{"role": "user", "content": "<x>"}]
    # Only the checkpoint knows that the second occurrence is the assistant opener.
    prompt = sft._AnnotatedPrompt("<x><x>")
    reference = SimpleNamespace(encode_messages=lambda *args, **kwargs: (prompt, {"images": []}))
    monkeypatch.setattr(sft, "_reference", lambda *_: reference)
    assert encode_generation_ids(tokenizer, messages) == [control, control]  # 1017 fallback

    def tokenize_prompt(rendered: str, tokenizer: PreTrainedTokenizerFast) -> list[int]:
        assert rendered is prompt
        return literal.encode("<x>").ids + [tokenizer.convert_tokens_to_ids("<x>")]

    reference.tokenize_prompt = tokenize_prompt
    assert encode_generation_ids(tokenizer, messages, chat_template="{{ messages[0].content }}") == [control]
    sample = process_raw_sample({"text": messages}, tokenizer, None, apply_chat_template=True)
    assert sample.prompt == "<x><x>"
    assert sample.prompt_token_ids == encode_generation_ids(tokenizer, messages) == [0, 1, 2, control]
    assert not check_sample_length(sample, tokenizer, None, max_length=3)


@pytest.mark.parametrize(
    ("options", "mode", "drop"),
    [
        ({"thinking_mode": None}, "thinking", True),
        ({"thinking_mode": "disabled"}, "chat", True),
        ({"thinking_mode": "enabled", "preserve_thinking": True}, "thinking", False),
        ({"preserve_thinking": True, "drop_thinking": True}, "thinking", True),
    ],
)
def test_generation_normalizes_judge_options(
    monkeypatch: pytest.MonkeyPatch, options: dict, mode: str, drop: bool
) -> None:
    tokenizer = SimpleNamespace(
        chat_template="{{ thinking_mode == 'chat' }}",
        relax_generation_encoder=partial(sft._encode_generation_prompt, "test"),
    )
    encode = Mock(return_value=("prompt", {"images": []}))
    reference = SimpleNamespace(encode_messages=encode, tokenize_prompt=lambda *_: [1])
    monkeypatch.setattr(sft, "_reference", lambda *_: reference)
    messages = [
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "why?"},
        {"role": "assistant", "content": "second", "thinking": "reason"},
        {"role": "user", "content": "score"},
    ]
    encode_generation_ids(tokenizer, messages, **options)
    history = encode.call_args.args[0]
    assert "reasoning_content" not in history[0]
    assert history[2]["reasoning_content"] == "reason"
    assert encode.call_args.kwargs["thinking_mode"] == mode
    assert encode.call_args.kwargs["drop_thinking"] is drop


def test_generation_reorders_images_and_expands_native_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    # The checkpoint can reorder parallel tool results. Media must follow the rendered slots.
    media = {"images": [{"url": "1"}, {"url": "0"}]}
    encode = Mock(return_value=("prompt", media))
    reference = SimpleNamespace(
        encode_messages=encode,
        tokenize_prompt=lambda *_: [4, 9, 5, 9, 6],
        load_image=lambda *_: (torch.zeros(1, 1), 1, 2, 1, 2),
        num_image_tokens=lambda *_: 2,
    )
    monkeypatch.setattr(sft, "_reference", lambda *_: reference)
    tokenizer = SimpleNamespace(
        relax_generation_encoder=partial(sft._encode_generation_prompt, "test"),
        relax_sft_adapter=SimpleNamespace(model_dir="test"),
    )
    vision = {"patch_size": 14, "downsample_ratio": 2, "min_pixels": 784, "max_image_tokens": 256}
    processor = sft.DeepSeekV41Processor(tokenizer, {"image_token_id": 9, "vision_config": vision})
    images = [Image.new("RGB", (112, 112), color) for color in ("red", "blue")]
    row = {"text": "<image> or <image>?", "image": images}
    options = {"system_prompt": "Compare", "multimodal_keys": {"image": "image"}, "apply_chat_template": True}

    sample = process_raw_sample(row, tokenizer, processor, **options)
    assert encode.call_args.args[0][0] == {"role": "system", "content": [{"type": "text", "text": "Compare"}]}
    ordered = sample.multimodal_inputs["images"]
    assert [image.getpixel((0, 0)) for image in ordered] == [(0, 0, 255), (255, 0, 0)]
    result = processor(text=None, images=ordered, input_ids=sample.prompt_token_ids)
    assert result["input_ids"].tolist() == [[4, 9, 9, 5, 9, 9, 6]]
    assert result["image_spans"].tolist() == [[1, 2], [4, 2]]

    for invalid in ([{"url": "0"}], [{"url": "0"}, {"url": "0"}]):
        media["images"] = invalid
        with pytest.raises(ValueError, match="Rendered image references"):
            process_raw_sample(row, tokenizer, processor, **options)
