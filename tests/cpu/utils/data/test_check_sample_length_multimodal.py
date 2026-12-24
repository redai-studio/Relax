# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
from PIL import Image

from relax.utils.data.data_utils import check_sample_length
from relax.utils.types import Sample


IMAGE_PROMPT = "<|vision_start|><|image_pad|><|vision_end|> Describe"


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"<unk>": 0, "Describe": 1, "this": 2, "image": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        additional_special_tokens=["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"],
    )


@pytest.fixture(scope="module")
def qwen3_vl_processor(tokenizer):
    from transformers import Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    return Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
    )


def _image_sample(side: int) -> Sample:
    image = Image.new("RGB", (side, side), (32, 96, 160))
    return Sample(prompt=IMAGE_PROMPT, multimodal_inputs={"images": [image]})


def test_multimodal_processor_expands_image_tokens(tokenizer, qwen3_vl_processor):
    sample = _image_sample(224)
    text_length = len(tokenizer(sample.prompt, add_special_tokens=False)["input_ids"])
    assert check_sample_length(sample, tokenizer, processor=None, max_length=text_length)
    assert not check_sample_length(sample, tokenizer, qwen3_vl_processor, max_length=text_length)


def test_multimodal_length_boundary_is_inclusive(tokenizer, qwen3_vl_processor):
    sample = _image_sample(224)
    # 16px patches merged in 2x2 groups give 7x7 image tokens, plus two vision delimiters and one word.
    length = 7 * 7 + 3
    assert check_sample_length(sample, tokenizer, qwen3_vl_processor, max_length=length)
    assert not check_sample_length(sample, tokenizer, qwen3_vl_processor, max_length=length - 1)


def test_larger_image_resolution_produces_more_tokens(tokenizer, qwen3_vl_processor):
    # The same prompt fits with a 7x7 image grid but not with a 14x14 grid.
    assert check_sample_length(_image_sample(224), tokenizer, qwen3_vl_processor, max_length=100)
    assert not check_sample_length(_image_sample(448), tokenizer, qwen3_vl_processor, max_length=100)


def test_text_prompt_length_boundary_without_processor(tokenizer):
    sample = Sample(prompt="Describe this image")
    assert check_sample_length(sample, tokenizer, processor=None, max_length=3)
    assert not check_sample_length(sample, tokenizer, processor=None, max_length=2)
