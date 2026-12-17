# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU utilities must remain importable without the optional training
backend."""

import subprocess
import sys
from pathlib import Path


def test_backend_compat_import_without_megatron():
    script = """
import importlib.abc
import sys

class NoMegatron(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "megatron" or fullname.startswith("megatron."):
            raise ModuleNotFoundError("No module named 'megatron'", name="megatron")

sys.meta_path.insert(0, NoMegatron())
from relax.backends.megatron import compat
assert compat.__name__ == "relax.backends.megatron.compat"
assert "relax.models.common.chunked_mtp_loss" not in sys.modules
assert "relax.models.common.chunked_grad_coalesce" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_npu_adaptor_prefers_standalone_and_only_repatches_legacy(monkeypatch):
    from types import SimpleNamespace

    from relax.backends.megatron import compat
    from relax.utils import device

    legacy = SimpleNamespace(repatch=object())
    monkeypatch.setitem(sys.modules, "megatron", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mindspeed.megatron_adaptor", legacy)
    monkeypatch.setattr(device, "is_npu_available", True)
    monkeypatch.setitem(sys.modules, "megatron_adaptor", SimpleNamespace())
    assert compat.load_megatron_adaptor() is None

    monkeypatch.setitem(sys.modules, "megatron_adaptor", None)
    assert compat.load_megatron_adaptor() is legacy.repatch

    monkeypatch.setattr(device, "is_npu_available", False)
    assert compat.load_megatron_adaptor() is None


def test_npu_adaptor_propagates_missing_internal_dependency(tmp_path, monkeypatch):
    import pytest

    from relax.backends.megatron import compat

    monkeypatch.setitem(sys.modules, "megatron", object())
    monkeypatch.delitem(sys.modules, "megatron_adaptor", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "megatron_adaptor.py").write_text("import missing_adaptor_dependency\n")
    with pytest.raises(ModuleNotFoundError, match="missing_adaptor_dependency"):
        compat.load_megatron_adaptor()
