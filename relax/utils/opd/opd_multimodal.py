# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio

from relax.utils.data.image_capture import (
    get_image_token_id,
    image_inputs,
    validate_image_input_ids,
    validate_prompt_token_ids,
)


__all__ = [
    "encode_image_inputs",
    "get_image_token_id",
    "image_inputs",
    "validate_image_input_ids",
    "validate_prompt_token_ids",
]


async def encode_image_inputs(multimodal_inputs: dict | None) -> dict[str, list[str]] | None:
    images = image_inputs(multimodal_inputs)
    if not images:
        return None
    # Samples may be copied or serialized while another coroutine encodes the
    # shared media. Only cache completed strings; Futures are not serializable.
    key = "_opd_image_b64_cache"
    cached = multimodal_inputs.get(key)
    if cached is None:
        from relax.utils.data.processing_utils import async_encode_image_for_rollout_engine

        cached = await asyncio.gather(*(async_encode_image_for_rollout_engine(img) for img in images))
        multimodal_inputs[key] = cached
    return {"image_data": list(cached)}
