# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Stage packages preserve public entry points and standalone resources."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "module,flag",
    [
        ("examples.specforge.prepare_data", "--input-format"),
        ("examples.specforge.train", "--config"),
        ("examples.specforge.train_offline", "--config"),
        ("examples.specforge.train.build_offline_config", "--objective-chunk-blocks"),
        ("examples.specforge.build_offline_config", "--objective-chunk-blocks"),
    ],
)
def test_stage_cli_compatibility(module: str, flag: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert flag in result.stdout
    assert "RuntimeWarning" not in result.stderr


@pytest.mark.parametrize("name", ["build_offline_config", "build_dflash_config"])
def test_legacy_factory_preserves_registration_and_builder(name: str) -> None:
    legacy = importlib.import_module(f"examples.specforge.{name}")
    current = importlib.import_module(f"examples.specforge.train.{name}")
    assert legacy.add_arguments is current.add_arguments
    assert legacy.build_config is current.build_config


def test_config_packages_do_not_import_training_runtime() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from examples.specforge.common.draft_config import validate_draft_config\n"
            "from examples.specforge.train.schema import SpecforgeWorkflowConfig\n"
            "from examples.specforge.schema import SpecforgeWorkflowConfig as LegacyConfig\n"
            "assert LegacyConfig is SpecforgeWorkflowConfig\n"
            "assert not {'ray', 'torch', 'sglang'}.intersection(sys.modules)\n",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "script,flag",
    [
        ("init_dspark_v4_from_target.py", "--official-snapshot"),
        ("bundle_dspark_v4_official.py", "--official-snapshot"),
        ("dspark_v4_official_weights.py", "--snapshot"),
    ],
)
def test_vendor_cli_runs_from_another_directory(tmp_path: Path, legacy: bool, script: str, flag: str) -> None:
    directory = "vendor" if legacy else "train/vendor"
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/specforge" / directory / script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert flag in result.stdout


def test_vendor_default_preset_keeps_original_location() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys\n"
            "from pathlib import Path\n"
            "root = Path.cwd() / 'examples/specforge'\n"
            "sys.path.insert(0, str(root / 'train/vendor'))\n"
            "module = runpy.run_path(str(root / 'train/vendor/init_dspark_v4_from_target.py'))\n"
            "assert Path(module['DRAFT_CONFIG']) == root / 'configs/deepseek-v4-flash-dspark-official.json'\n"
            "assert Path(module['DRAFT_CONFIG']).is_file()\n",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
