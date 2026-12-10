# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Build and package top-level Mooncake-TENT (`tent`) from pinned community
source."""

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path


MOONCAKE_REPO_URL = "https://github.com/kvcache-ai/Mooncake.git"
MOONCAKE_COMMIT = "df4fa10146799029ee4bbc30a12eb7dac7e82afb"
PACKAGE_NAME = "mooncake_tent"
PACKAGE_VERSION = f"0.3.12.post1+{MOONCAKE_COMMIT[:8]}"


def _sha256_digest(data: bytes) -> tuple[str, str]:
    raw = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return hashlib.sha256(data).hexdigest(), f"sha256={b64}"


def _wheel_tags() -> tuple[str, str, str]:
    py_ver = f"cp{sys.version_info.major}{sys.version_info.minor}"
    arch = platform.machine() or "x86_64"
    return py_ver, py_ver, f"linux_{arch}"


def _prepare_source(source_dir: Path | None, work_dir: Path) -> Path:
    if source_dir is not None:
        src = source_dir.resolve()
    else:
        src = work_dir / "Mooncake"
        subprocess.run(["git", "clone", MOONCAKE_REPO_URL, str(src)], check=True)
        subprocess.run(["git", "-C", str(src), "checkout", "--detach", MOONCAKE_COMMIT], check=True)
        subprocess.run(
            ["git", "-C", str(src), "submodule", "update", "--init", "--recursive"],
            check=True,
        )
    head = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if head != MOONCAKE_COMMIT:
        raise RuntimeError(f"Expected community Mooncake commit {MOONCAKE_COMMIT}, got {head}")
    return src


def _collect_runtime_artifacts(build_dir: Path) -> list[tuple[ str, Path]]:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    tent_so = build_dir / "mooncake-transfer-engine/tent/src/python" / f"tent{ext_suffix}"
    if not tent_so.is_file():
        candidates = sorted((build_dir / "mooncake-transfer-engine/tent/src/python").glob("tent*.so"))
        if not candidates:
            raise FileNotFoundError(f"Missing built tent Python extension under {tent_so.parent}")
        tent_so = candidates[0]

    artifacts: dict[str, Path] = {tent_so.name: tent_so.resolve()}
    metrics_dir = build_dir / "mooncake-transfer-engine/tent/src/metrics"
    for so_file in sorted(metrics_dir.glob("libtent_metrics.so*")):
        if so_file.is_file() or so_file.is_symlink():
            artifacts[so_file.name] = so_file.resolve()

    common_dir = build_dir / "mooncake-common"
    if common_dir.is_dir():
        for pattern in (
            "libasio.so*",
            "libhiredis.so*",
            "liburing.so*",
            "libglog.so*",
            "libgflags.so*",
            "libunwind.so*",
        ):
            for so_file in sorted(common_dir.glob(pattern)):
                if so_file.is_file() or so_file.is_symlink():
                    artifacts[so_file.name] = so_file.resolve()
    return sorted(artifacts.items())


def validate_wheel(wheel_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="relax-tent-verify-") as tmp:
        site_dir = Path(tmp) / "site"
        site_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wheel_path, "r") as zf:
            zf.extractall(site_dir)
        env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
        env["PYTHONPATH"] = str(site_dir)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                (
                    "import pathlib, sys; "
                    "sys.path.insert(0, sys.argv[1]); "
                    "import tent; "
                    "assert hasattr(tent, 'TransferEngine'); "
                    "assert hasattr(tent, 'TransferStatusEnum'); "
                    "assert pathlib.Path(tent.__file__).resolve().parent == pathlib.Path(sys.argv[1]).resolve()"
                ),
                str(site_dir),
            ],
            env=env,
            check=True,
        )


def build(output_dir: Path, source_dir: Path | None = None, jobs: int | None = None) -> Path:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    build_jobs = str(jobs or min(os.cpu_count() or 8, 32))

    with tempfile.TemporaryDirectory(prefix="relax-mooncake-tent-") as tmp_root:
        work_dir = Path(tmp_root)
        src = _prepare_source(source_dir, work_dir)
        build_dir = src / "build" if source_dir is not None and (src / "build").is_dir() else (work_dir / "build")
        env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
        subprocess.run(
            [
                "cmake",
                "-S",
                str(src),
                "-B",
                str(build_dir),
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DPYTHON_EXECUTABLE={sys.executable}",
                "-DCMAKE_INSTALL_RPATH=$ORIGIN",
                "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
                "-DUSE_TENT=ON",
                "-DUSE_CUDA=ON",
                "-DUSE_INTRA_NVLINK=ON",
                "-DUSE_IB=ON",
                "-DWITH_STORE=OFF",
                "-DWITH_STORE_RUST=OFF",
                "-DWITH_CONDUCTOR=OFF",
                "-DBUILD_UNIT_TESTS=OFF",
                "-DBUILD_EXAMPLES=OFF",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "tentpy", "-j", build_jobs],
            env=env,
            check=True,
        )

        stage_dir = work_dir / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        artifacts = _collect_runtime_artifacts(build_dir)
        patchelf = shutil.which("patchelf")
        staged_files: list[tuple[str, bytes]] = []
        artifact_hashes: dict[str, str] = {}
        for arc_name, real_path in artifacts:
            staged_path = stage_dir / arc_name
            shutil.copy2(real_path, staged_path)
            if patchelf is not None:
                subprocess.run([patchelf, "--set-rpath", "$ORIGIN", str(staged_path)], check=True)
            data = staged_path.read_bytes()
            hex_digest, _ = _sha256_digest(data)
            artifact_hashes[arc_name] = hex_digest
            staged_files.append((arc_name, data))

        py_tag, abi_tag, plat_tag = _wheel_tags()
        dist_info = f"{PACKAGE_NAME}-{PACKAGE_VERSION}.dist-info"
        metadata_bytes = (
            "Metadata-Version: 2.1\n"
            f"Name: {PACKAGE_NAME}\n"
            f"Version: {PACKAGE_VERSION}\n"
            "Summary: Mooncake TENT top-level Python extension built from pinned community source\n"
            f"Home-page: {MOONCAKE_REPO_URL}\n"
        ).encode("utf-8")
        wheel_bytes = (
            "Wheel-Version: 1.0\n"
            "Generator: relax-build-mooncake-tent\n"
            "Root-Is-Purelib: false\n"
            f"Tag: {py_tag}-{abi_tag}-{plat_tag}\n"
        ).encode("utf-8")
        build_meta_bytes = (
            json.dumps(
                {
                    "name": PACKAGE_NAME,
                    "version": PACKAGE_VERSION,
                    "source_repo": MOONCAKE_REPO_URL,
                    "source_commit": MOONCAKE_COMMIT,
                    "artifacts_sha256": artifact_hashes,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")

        staged_files.extend(
            [
                (f"{dist_info}/METADATA", metadata_bytes),
                (f"{dist_info}/WHEEL", wheel_bytes),
                (f"{dist_info}/_relax_build.json", build_meta_bytes),
            ]
        )

        record_lines: list[str] = []
        for arc_name, data in staged_files:
            _, rec_hash = _sha256_digest(data)
            record_lines.append(f"{arc_name},{rec_hash},{len(data)}")
        record_name = f"{dist_info}/RECORD"
        record_lines.append(f"{record_name},,")
        record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

        wheel_name = f"{PACKAGE_NAME}-{PACKAGE_VERSION}-{py_tag}-{abi_tag}-{plat_tag}.whl"
        wheel_path = output_dir / wheel_name
        with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc_name, data in staged_files:
                info = zipfile.ZipInfo(arc_name)
                info.external_attr = 0o755 << 16 if arc_name.endswith(".so") or ".so." in arc_name else 0o644 << 16
                zf.writestr(info, data)
            zf.writestr(record_name, record_bytes)

        validate_wheel(wheel_path)
        wheel_hex, _ = _sha256_digest(wheel_path.read_bytes())
        (output_dir / "build-manifest.json").write_text(
            json.dumps(
                {
                    "wheel": wheel_name,
                    "wheel_sha256": wheel_hex,
                    "source_repo": MOONCAKE_REPO_URL,
                    "source_commit": MOONCAKE_COMMIT,
                    "version": PACKAGE_VERSION,
                    "artifacts_sha256": artifact_hashes,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory to write the built wheel and manifest")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional pre-cloned Mooncake source checkout pinned at MOONCAKE_COMMIT",
    )
    parser.add_argument("--jobs", type=int, default=None, help="Parallel build jobs")
    args = parser.parse_args()
    wheel = build(args.output_dir, source_dir=args.source_dir, jobs=args.jobs)
    print(f"Built and validated Mooncake-TENT wheel: {wheel}")


if __name__ == "__main__":
    main()
