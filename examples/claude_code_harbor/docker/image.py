# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Pinned, GPU-free build-time installation for the Harbor image."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


HOME = Path("/root/harbor")
APPTAINER_SETTINGS = {
    "max loop devices": "8192",
    "systemd cgroups": "no",
    "sessiondir max size": "8192",
    "mount slave": "no",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(command: list[str], *, env: dict | None = None, **kwargs) -> str:
    result = subprocess.run(command, text=True, capture_output=True, env=env, check=False, **kwargs)
    if result.returncode:
        raise RuntimeError(
            f"Command {command[:3]} exited {result.returncode}: {(result.stdout + result.stderr)[-3000:]}"
        )
    return result.stdout.strip()


def verify_assets(assets: Path, lock: dict) -> None:
    runtime = lock["runtime"]
    expected = [(assets / runtime["file"], runtime["sha256"])]
    wheelhouse = assets / lock["wheelhouse"]["directory"]
    wheels = lock["wheelhouse"]["wheels"]
    if {p.name for p in wheelhouse.glob("*.whl")} != {p["file"] for p in wheels}:
        raise RuntimeError("Wheelhouse contents differ from assets.lock.json")
    expected.extend((wheelhouse / item["file"], item["sha256"]) for item in wheels)
    for path, digest in expected:
        if sha256(path) != digest:
            raise RuntimeError(f"Asset checksum mismatch: {path.name}")
    print(f"Verified runtime archive and {len(wheels)} Harbor wheels", flush=True)


def verify_training_base(tq_pin: Path) -> None:
    distribution = metadata.distribution("TransferQueue")
    build_path = Path(distribution.locate_file("transfer_queue/_relax_build.json"))
    if not build_path.is_file():
        raise RuntimeError(
            "Training image lacks TransferQueue build provenance; rebuild the current CUDA 13 Hopper relax target"
        )
    build = json.loads(build_path.read_text())
    pin = json.loads(tq_pin.read_text())
    if any(build.get(key) != pin[key] for key in ("source_commit", "source_archive_sha256")):
        raise RuntimeError(
            "Training image TransferQueue source revision differs from this checkout; rebuild the training image"
        )
    if build.get("version") != distribution.version:
        raise RuntimeError("Installed TransferQueue version differs from its build provenance")
    for name in (
        "client.py",
        "controller.py",
        "sampler/seqlen_balanced_sampler.py",
        "storage/managers/base.py",
        "storage/managers/simple_storage_manager.py",
    ):
        source = Path(distribution.locate_file(f"transfer_queue/{name}"))
        if sha256(source) != build.get("source_files_sha256", {}).get(name):
            raise RuntimeError(f"Installed TransferQueue source differs from its build provenance: {name}")
    print(f"Verified TransferQueue {distribution.version} against the pinned source", flush=True)


def core_versions() -> dict:
    return {
        name: metadata.version(name)
        for name in (
            "torch",
            "triton",
            "sglang",
            "transformer-engine",
            "nvidia-nccl-cu13",
            "nvidia-nvshmem-cu13",
            "TransferQueue",
        )
    }


def install(args) -> None:
    if platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Harbor assets require Linux x86_64 and training Python 3.12")
    lock = json.loads(args.lock.read_text())
    verify_training_base(args.tq_pin)
    verify_assets(args.assets, lock)
    before = core_versions()
    HOME.mkdir(parents=True)
    (HOME / "training-python.path").write_text(sys.executable + "\n")
    venv = HOME / "venv"
    # Ubuntu-derived train images may omit ensurepip. The base pip can install
    # into a pip-less venv without changing the base interpreter's packages.
    run([sys.executable, "-m", "venv", "--without-pip", str(venv)])
    clean = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")}
    clean.pop("PYTHONPATH", None)
    clean.update(PIP_CONFIG_FILE="/dev/null", LITELLM_LOCAL_MODEL_COST_MAP="True")
    wheels = args.assets / lock["wheelhouse"]["directory"]
    pip = [sys.executable, "-m", "pip"]
    harbor_pip = [*pip, "--python", str(venv / "bin/python")]
    run(
        [
            *harbor_pip,
            "install",
            "--no-index",
            "--no-cache-dir",
            "--disable-pip-version-check",
            "--find-links",
            str(wheels),
            f"harbor=={lock['harbor_version']}",
        ],
        env=clean,
    )
    run([*harbor_pip, "check"], env=clean)
    run(
        [
            str(venv / "bin/python"),
            "-c",
            "from harbor.trial.trial import Trial; import harbor.environments.singularity.singularity",
        ],
        env=clean,
    )
    runtime = HOME / "runtime"
    runtime.mkdir()
    run(["tar", "-xzf", str(args.assets / lock["runtime"]["file"]), "--strip-components=1", "-C", str(runtime)])
    srt = runtime / "usr/local/lib/node_modules/@anthropic-ai/sandbox-runtime"
    patch = ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(args.patch)]
    reverse = subprocess.run(patch + ["--reverse", "--dry-run", "--force"], cwd=srt, capture_output=True)
    if reverse.returncode:
        run(patch + ["--forward", "--dry-run"], cwd=srt)
        run(patch + ["--forward"], cwd=srt)
    run(patch + ["--reverse", "--dry-run", "--force"], cwd=srt)
    for package, version in (
        ("claude-code", lock["runtime"]["claude_version"]),
        ("sandbox-runtime", lock["runtime"]["sandbox_runtime_version"]),
    ):
        actual = json.loads((runtime / f"usr/local/lib/node_modules/@anthropic-ai/{package}/package.json").read_text())
        if actual["version"] != version:
            raise RuntimeError(f"Unexpected {package} version")
    python_version = run([str(runtime / "opt/python/bin/python3.12"), "--version"])
    if python_version != f"Python {lock['runtime']['python_version']}":
        raise RuntimeError(f"Unexpected task Python: {python_version}")
    node_version = run([str(runtime / "usr/local/bin/node"), "--version"])
    if node_version != f"v{lock['runtime']['node_version']}":
        raise RuntimeError(f"Unexpected task Node: {node_version}")
    muon = lock["muon"]
    requirement = f"emerging-optimizers=={muon['version']} --hash=sha256:{muon['sha256']}\n"
    with tempfile.TemporaryDirectory() as directory:
        req = Path(directory) / "muon.txt"
        req.write_text(requirement)
        run(
            [
                *pip,
                "install",
                "--no-deps",
                "--force-reinstall",
                "--no-cache-dir",
                "--require-hashes",
                "--only-binary=:all:",
                "-r",
                str(req),
            ]
        )
    if before != core_versions():
        raise RuntimeError("Harbor installation changed base training dependencies")
    run(
        [
            sys.executable,
            "-c",
            "import torch; from emerging_optimizers.orthogonalized_optimizers import Muon; "
            "from emerging_optimizers.registry import get_optimizer_cls; "
            "assert get_optimizer_cls('muon') is Muon; assert not torch.cuda.is_initialized()",
        ],
        env=clean,
    )
    for key, value in APPTAINER_SETTINGS.items():
        run(["apptainer", "config", "global", "--set", key, value])
    Path("/etc/sysctl.d/90-relax-harbor.conf").write_text(
        "# Desired runtime minimum; start.sh applies this only when needed.\nuser.max_user_namespaces = 65536\n"
    )
    (HOME / "assets.lock.json").write_text(json.dumps(lock, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("install", "verify-assets"):
        p = sub.add_parser(command)
        p.add_argument("--assets", type=Path, required=True)
        p.add_argument("--lock", type=Path, required=True)
        if command == "install":
            p.add_argument("--patch", type=Path, required=True)
            p.add_argument("--tq-pin", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "install":
        install(args)
    else:
        verify_assets(args.assets, json.loads(args.lock.read_text()))


if __name__ == "__main__":
    main()
