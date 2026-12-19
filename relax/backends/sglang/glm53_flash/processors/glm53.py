# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Keep GLM-5.3 image positions aligned with the policy's exact prompt
tokens."""

from typing import Any

from sglang.srt.environ import envs
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor


class Glm53ImageProcessor(Glm4vImageProcessor):
    models = [Glm5NextForConditionalGeneration]

    async def process_and_combine_mm_data_async(self, base_output: Any, mm_tokens: Any, **kwargs: Any) -> Any:
        items, ids, features = await super().process_and_combine_mm_data_async(base_output, mm_tokens, **kwargs)
        mask = getattr(features, "attention_mask", None)
        if (
            envs.SGLANG_MM_AVOID_RETOKENIZE.get()
            and not self.preserve_processor_input_ids
            and isinstance(base_output.input_ids, list)
            and base_output.images
            and not base_output.videos
            and not base_output.audios
            and mask is not None
            and mask.ndim == 2
            and mask.shape[0] == 1
            and ids.ndim == 1
            and mask.shape[1] != ids.numel()
        ):
            # SGLang expanded the original token IDs but kept the HF
            # retokenization mask. This serving path handles one unpadded prompt.
            if not bool((mask == 1).all()):
                raise ValueError("GLM image prompt has a misaligned padded attention mask")
            features["attention_mask"] = mask.new_ones((1, ids.numel()))
        return items, ids, features
