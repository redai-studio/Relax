# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the spawned worker's config-first discovery order in a fresh process."""

import json
import os
import subprocess
import sys


def test_external_sglang_registration(tmp_path):
    package = "relax.models.hy_v4_flash.sglang"
    arch = "HYV4FlashForConditionalGeneration"
    config = {"model_type": "hy_v4_flash", "architectures": [arch], "text_config": {}, "vision_config": {}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    env = dict(
        os.environ,
        SGLANG_EXTERNAL_MODEL_PACKAGE=package,
        SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=package,
        SGLANG_EXTERNAL_MM_MODEL_ARCH=arch,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys
from sglang.srt.hf_transformers.config import get_config

config = get_config(sys.argv[1], trust_remote_code=False)
assert config.text_config.model_type == "hy_v4_flash_text"
assert config.vision_config.model_type == "hy_v4_vl_vision"

from sglang.srt.models.registry import ModelRegistry
from sglang.srt.managers.multimodal_processor import PROCESSOR_MAPPING, import_processors
from sglang.srt.multimodal.customized_mm_processor_utils import _CUSTOMIZED_MM_PROCESSOR

package = os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"]
import_processors(package, overwrite=True)
model = ModelRegistry.models[config.architectures[0]]
assert model.__module__ == package + ".model"
assert PROCESSOR_MAPPING[model].__module__ == package + ".processor"
assert _CUSTOMIZED_MM_PROCESSOR[config.model_type].__module__ == package + ".processing"
""",
            str(tmp_path),
        ],
        env=env,
        check=True,
    )
