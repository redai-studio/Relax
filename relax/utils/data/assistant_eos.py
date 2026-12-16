# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any


def response_token_ids(tokenizer: Any, token_ids: list[int]) -> list[int]:
    """Hide a trailing message delimiter from the parser, preserving EOS-only
    replies."""
    return token_ids[:-1] if len(token_ids) > 1 and token_ids[-1] == tokenizer.eos_token_id else token_ids
