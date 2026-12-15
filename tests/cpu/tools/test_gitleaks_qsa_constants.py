# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the QSA false-positive exception through the real tracked-file
hook."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
QSA_PATH = Path("docker/npu_patch/fsdp_turbo/fused_ops/QSA.patch")
CONSTANT = "GBSA_FP16_TND_TND_NOMASK_TILING_RESIDUAL_LSE_OUT"
pytestmark = pytest.mark.skipif(shutil.which("gitleaks") is None, reason="gitleaks executable is required")


@pytest.fixture
def scan_repo(tmp_path):
    shutil.copy2(ROOT / ".gitleaks.toml", tmp_path / ".gitleaks.toml")
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    (tmp_path / QSA_PATH).parent.mkdir(parents=True)
    return tmp_path


def scan(repo):
    subprocess.run(["git", "add", "--all"], cwd=repo, check=True)
    return subprocess.run(
        [sys.executable, str(ROOT / ".pre-commit-hooks/gitleaks_tracked.py")],
        cwd=repo,
        capture_output=True,
        text=True,
    )


def test_reviewed_qsa_patch_passes(scan_repo):
    shutil.copy2(ROOT / QSA_PATH, scan_repo / QSA_PATH)
    result = scan(scan_repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_qsa_exception_does_not_apply_to_other_files(scan_repo):
    (scan_repo / "other.cpp").write_text(f"TILING_KEY_VAR == {CONSTANT}\n")
    result = scan(scan_repo)
    assert result.returncode == 1
    assert "generic-api-key" in result.stdout + result.stderr


@pytest.mark.parametrize("kind", ["same_line", "different_gbsa_value", "provider_rule"])
def test_qsa_exception_keeps_secret_detection(scan_repo, kind):
    # Generated synthetic values exercise detectors without storing a credential.
    value = hashlib.sha256(b"QSA secret-scanner regression fixture").hexdigest()
    rule = "generic-api-key"
    if kind == "same_line":
        content = f'TILING_KEY_VAR == {CONSTANT}; api_key = "{value}";\n'
    elif kind == "different_gbsa_value":
        content = f'api_key = "GBSA_FP16_TND_TND_TILING_{value}";\n'
    else:
        rule = "github-pat"
        content = 'token = "' + "gh" + "p_" + value[:36] + '";\n'
    (scan_repo / QSA_PATH).write_text(content)
    result = scan(scan_repo)
    assert result.returncode == 1, result.stdout + result.stderr
    assert rule in result.stdout + result.stderr
