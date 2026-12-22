# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check architecture gating and sampling cache placement without CUDA
builds."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


SPEC = importlib.util.spec_from_file_location(
    "sampling_build", Path(__file__).resolve().parents[3] / "docker/scripts/build_flashinfer_sampling.py"
)
sampling = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sampling)


def test_sampling_hopper_skips_build_and_package_lookup(monkeypatch):
    monkeypatch.setenv("GPU_ARCH", "hopper")
    distribution = Mock(side_effect=AssertionError("Hopper must not rebuild sampling"))
    monkeypatch.setattr(sampling.md, "distribution", distribution)
    with pytest.raises(SystemExit) as result:
        sampling.main()
    assert result.value.code == 0
    distribution.assert_not_called()


@pytest.mark.parametrize(
    "targets, compatible", [(["sm_100a", "sm_103a"], True), (["sm_100f"], True), (["sm_100a"], False)]
)
def test_sampling_installs_only_compatible_cubins(monkeypatch, tmp_path, targets, compatible):
    env = pytest.importorskip("flashinfer.jit.env")
    if not hasattr(env, "get_aot_artifacts"):
        pytest.skip("Requires FlashInfer 0.7 AOT resolver")
    from flashinfer.jit import sampling as sampling_jit

    monkeypatch.setenv("GPU_ARCH", "blackwell")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "10.0a 10.3a")
    monkeypatch.setattr(env, "FLASHINFER_AOT_DIR", tmp_path / "aot")
    built = tmp_path / "sampling.so"
    build = Mock(side_effect=lambda **_: built.write_bytes(b"compiled kernel"))
    monkeypatch.setattr(
        sampling_jit, "gen_sampling_module", lambda: SimpleNamespace(build=build, jit_library_path=built)
    )
    headers = "\n".join(f"Fatbin elf code:\n====\narch = {target}\n" for target in targets)
    monkeypatch.setattr(sampling.subprocess, "check_output", lambda *args, **kwargs: headers)
    if compatible:
        sampling.main()
        (artifact,) = env.get_aot_artifacts("sampling")
        assert artifact.path == tmp_path / "aot/sampling/sampling.so"
        assert artifact.path.read_bytes() == built.read_bytes()
    else:
        with pytest.raises(RuntimeError, match="sm103"):
            sampling.main()
        assert not (env.FLASHINFER_AOT_DIR / "sampling/sampling.so").exists()
    build.assert_called_once_with(verbose=True)


@pytest.mark.parametrize("kernel_present", [True, False])
def test_missing_provider_uses_native_manifest_and_kernel_files(monkeypatch, tmp_path, kernel_present):
    version = "0.7.4+cu130"
    name = "flashinfer-jit-cache-sm103a"
    shim = SimpleNamespace(version=version, requires=[f"{name}=={version}"])
    manifest = SimpleNamespace(distribution=name, version=version, jit_cache_dir=tmp_path, modules={"sampling"})
    if kernel_present:
        (tmp_path / "sampling").mkdir()
        (tmp_path / "sampling/sampling.so").touch()
    monkeypatch.setattr(sampling.md, "distribution", lambda _: shim)
    monkeypatch.setattr(sampling.md, "version", lambda _: "0.7.4")
    monkeypatch.setitem(
        sampling.sys.modules, "flashinfer_jit_cache", SimpleNamespace(get_jit_cache_providers=lambda: [manifest])
    )
    assert sampling.missing_jit_cache_providers() == ([] if kernel_present else [f"{name}=={version}"])


def test_missing_provider_allows_base_without_optional_cache(monkeypatch):
    monkeypatch.setattr(sampling.md, "distribution", Mock(side_effect=sampling.md.PackageNotFoundError))
    monkeypatch.setitem(sampling.sys.modules, "flashinfer_jit_cache", None)

    assert sampling.missing_jit_cache_providers() == []
