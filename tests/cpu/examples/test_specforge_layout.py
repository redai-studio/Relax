# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""The data CLI and config-only consumers work independently of the training
runtime."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def test_prepare_cli_remains_available() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "examples.specforge.prepare_data", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--input-format" in result.stdout


def test_config_packages_do_not_import_training_runtime() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from relax.backends.specforge.draft_config import validate_draft_config\n"
            "from relax.backends.specforge.schema import SpecforgeWorkflowConfig\n"
            "assert not {'ray', 'torch', 'sglang'}.intersection(sys.modules)\n",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
