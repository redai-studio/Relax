# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the spawned worker's config-first discovery order in a fresh process."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def test_external_sglang_registration(tmp_path):
    package = "relax.models.hy_v4_flash.sglang"
    arch = "HYV4FlashForConditionalGeneration"
    config = {"model_type": "hy_v4_flash", "architectures": [arch], "text_config": {}, "vision_config": {}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(sys.path),
        SGLANG_EXTERNAL_MODEL_PACKAGE=package,
        SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=package,
        SGLANG_EXTERNAL_MM_MODEL_ARCH=arch,
    )
    subprocess.run([sys.executable, __file__, str(tmp_path)], env=env, check=True)


def _check_worker(path):
    from sglang.srt.hf_transformers.config import get_config

    config = get_config(path, trust_remote_code=False)
    assert config.text_config.model_type == "hy_v4_flash_text"
    assert config.vision_config.model_type == "hy_v4_vl_vision"

    from sglang.srt.managers import multimodal_processor as mm
    from sglang.srt.managers import scheduler
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.multimodal.customized_mm_processor_utils import _CUSTOMIZED_MM_PROCESSOR
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor

    package = os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"]

    # Isolate worker pools and checkpoint I/O, keeping scheduler discovery and M-RoPE real.
    def no_pool(self, hf_config, server_args, processor, *args, **kwargs):
        self.hf_config = hf_config
        self._tokenizer = processor.tokenizer

    processor = MagicMock()
    processor.get_placeholder.side_effect = lambda kind: "<" + kind + ">"
    worker = SimpleNamespace(
        server_args=MagicMock(),
        skip_tokenizer_init=False,
        model_config=SimpleNamespace(is_generation=True, is_multimodal=True, hf_config=config),
    )
    with (
        patch.multiple(
            scheduler,
            get_processor=lambda *a, **kw: processor,
            get_tokenizer_from_processor=lambda p: p.tokenizer,
            get_serving=MagicMock(return_value=MagicMock(reasoning_parser=None)),
            get_disagg=lambda: SimpleNamespace(language_model_only=False),
            get_model=MagicMock(),
            get_mm=MagicMock(),
        ),
        patch.multiple(
            mm,
            get_model=lambda: SimpleNamespace(model_impl="sglang"),
            get_mm=lambda: SimpleNamespace(enable_token_space_processor=False),
        ),
        patch.object(BaseMultimodalProcessor, "__init__", no_pool),
    ):
        scheduler.Scheduler.init_tokenizer(worker)
    assert type(worker._mm_processor).__module__ == package + ".processor"
    item = SimpleNamespace(
        modality=Modality.IMAGE, pad_value=None, model_specific_data={"image_grid_thw": [[1, 2, 4]]}
    )
    inputs = SimpleNamespace(mrope_positions=None, mm_items=[item])
    ids = [config.image_start_token_id] + [config.image_token_id] * 3 + [config.image_end_token_id]
    scheduler.Scheduler._maybe_compute_mrope_positions(
        worker, SimpleNamespace(origin_input_ids=ids, multimodal_inputs=inputs)
    )
    assert inputs.mrope_positions.tolist() == [[0, 1, 1, 1, 4], [0, 1, 1, 1, 4], [0, 1, 2, 3, 4]]

    model = ModelRegistry.models[config.architectures[0]]
    assert model.__module__ == package + ".model"
    assert mm.PROCESSOR_MAPPING[model].__module__ == package + ".processor"
    assert _CUSTOMIZED_MM_PROCESSOR[config.model_type].__module__ == package + ".processing"


if __name__ == "__main__":
    _check_worker(sys.argv[1])
