# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Register the native dots.mocr image processor for the Relax external
model."""

from sglang.srt.multimodal.processors.dots_vlm import DotsVLMImageProcessor

from relax.models.dots_ocr.sglang.model import DotsOCRForCausalLM


class DotsOCRImageProcessor(DotsVLMImageProcessor):
    models = [DotsOCRForCausalLM]
