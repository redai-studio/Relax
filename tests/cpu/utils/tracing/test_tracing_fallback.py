# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise optional tracing through its public imports in fresh processes."""

import subprocess
import sys
from pathlib import Path

import pytest


_ROOT = Path(__file__).resolve().parents[4]


def test_missing_rl_lens_keeps_public_adapters_inert() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tests.cpu.utils.tracing._fallback_probe"],
        cwd=_ROOT,
        check=True,
        timeout=15,
        capture_output=True,
        text=True,
    )
    assert result.stderr.count("RL Lens is not installed; Relax tracing is disabled.") == 1
    assert "python -m pip install 'rl-lens[otel]'" in result.stderr
    assert "RELAX_TRACING_ENABLED=true" in result.stderr


@pytest.mark.parametrize(
    "failure",
    [
        "raise ModuleNotFoundError('missing SDK dependency', name='sdk_dependency')",
        "raise ImportError('incompatible SDK installation')",
    ],
)
def test_broken_rl_lens_installation_is_not_silently_disabled(tmp_path: Path, failure: str) -> None:
    package = tmp_path / "rl_lens"
    package.mkdir()
    (package / "__init__.py").write_text(failure + "\n")
    code = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
import relax.utils.tracing
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert (
        "missing SDK dependency" if "ModuleNotFoundError" in failure else "incompatible SDK installation"
    ) in result.stderr
