# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MiniMax's processor expands each image placeholder into framed patch
tokens."""

from typing import Any


IMAGE_TOKEN = "]<]image[>["
_VISION_START = "]<]start of image[>["
_VISION_END = "]<]end of image[>["


def is_minimax_processor(processor: Any) -> bool:
    return IMAGE_TOKEN in (getattr(processor, "IMAGE_TOKEN", None), getattr(processor, "image_token", None))


def minimax_image_token_wrappers(tokenizer: Any) -> dict[int, tuple[int, int]]:
    get_vocab = getattr(tokenizer, "get_added_vocab", None)
    if not callable(get_vocab):
        return {}
    vocab = get_vocab()
    if all(name in vocab for name in (IMAGE_TOKEN, _VISION_START, _VISION_END)):
        return {vocab[IMAGE_TOKEN]: (vocab[_VISION_START], vocab[_VISION_END])}
    return {}
