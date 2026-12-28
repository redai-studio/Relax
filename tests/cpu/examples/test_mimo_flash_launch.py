# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from relax.utils.arguments import derive_global_batch_size


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "script",
    [
        "examples/models/mimo-v2.6-flash/scripts/run-mimo-v2.6-flash-openr1mm-128xgpu.sh",
        "scripts/training/multimodal/run-mimo-v2.6-flash-agentic-grpo.sh",
    ],
)
def test_mimo_flash_batch_uses_final_sampling_overrides(tmp_path, script):
    config = {"num_hidden_layers": 48, "n_routed_experts": 256, "moe_layer_freq": [0] + [1] * 47}
    (tmp_path / "config.json").write_text(json.dumps(config))
    command = subprocess.check_output(
        [
            "bash",
            ROOT / script,
            tmp_path,
            "prompts",
            "output",
            "--rollout-batch-size",
            "16",
            "--n-samples-per-prompt",
            "2",
        ],
        env=dict(os.environ, DRY_RUN="1", PYTHON=sys.executable, AGENT_COMMAND="agent", AGENT_CWD=str(tmp_path)),
        text=True,
    )
    # Run the same consistency check as training, including any explicit batch size.
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for option in ("rollout-batch-size", "n-samples-per-prompt", "num-steps-per-rollout", "global-batch-size"):
        parser.add_argument(f"--{option}", type=int)
    args, _ = parser.parse_known_args(shlex.split(command))
    derive_global_batch_size(args)
    assert args.global_batch_size == 32
