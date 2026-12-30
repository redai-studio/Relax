# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Launch SGLang with rendezvous ports outside the kernel ephemeral range."""

import json
import os
import random
import runpy
import socket
import sys
from pathlib import Path


_MUSE_EXTERNAL_PKG = "relax.models.muse_glimmer.sglang"


def get_control_port() -> int:
    ephemeral_start = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    for port in random.sample(range(1024, ephemeral_start), 64):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            try:
                listener.bind(("0.0.0.0", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No free SGLang control port below the kernel ephemeral range")


def _extract_cli_option(argv: list[str], flags: tuple[str, ...]) -> str | None:
    for idx, arg in enumerate(argv):
        if arg in flags and idx + 1 < len(argv):
            return argv[idx + 1]
        for flag in flags:
            prefix = f"{flag}="
            if arg.startswith(prefix):
                return arg[len(prefix) :]
    return None


def _extract_model_path(argv: list[str]) -> str | None:
    return _extract_cli_option(argv, ("--model-path", "--model"))


def _resolve_config_file(model_path: str, revision: str | None = None) -> Path | None:
    local_cfg = Path(model_path) / "config.json"
    if local_cfg.is_file():
        return local_cfg
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_path, "config.json", revision=revision)
        if isinstance(cached, str) and Path(cached).is_file():
            return Path(cached)
    except Exception:
        return None
    return None


def _configure_external_sglang_package(argv: list[str]) -> None:
    """Inject the temporary Muse-Glimmer 1.5 SGLang v1.0.0 external package when needed.

    Safe to delete together with ``relax/models/muse_glimmer/sglang/`` once
    upstream SGLang natively ships Muse-Glimmer 1.5.
    """
    model_path = _extract_model_path(argv)
    if not model_path:
        return
    revision = _extract_cli_option(argv, ("--revision",))
    config_file = _resolve_config_file(model_path, revision=revision)
    if config_file is None:
        if "muse" in model_path.lower() and not Path(model_path).is_dir():
            print(
                f"[serve_sglang] Could not locate local/cached config.json for {model_path!r}; "
                f"if serving Muse-Glimmer 1.5, set SGLANG_EXTERNAL_MODEL_PACKAGE={_MUSE_EXTERNAL_PKG} "
                f"and SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE={_MUSE_EXTERNAL_PKG} explicitly.",
                file=sys.stderr,
            )
        return
    try:
        model_type = json.loads(config_file.read_text()).get("model_type")
    except Exception:
        return
    if model_type != "muse_glimmer":
        return

    for env_var in ("SGLANG_EXTERNAL_MODEL_PACKAGE", "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"):
        if not os.environ.get(env_var, "").strip():
            os.environ[env_var] = _MUSE_EXTERNAL_PKG
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    existing_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if repo_root not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([repo_root, *parts])


if __name__ in {"__main__", "__mp_main__"}:
    if __name__ == "__main__":
        _configure_external_sglang_package(sys.argv[1:])

    from sglang.srt import server_args

    # DP workers bind their rendezvous sockets later. bind(0) ports can be
    # claimed by outgoing connections during that gap. Patch spawned workers too.
    server_args.get_free_port = get_control_port
    if __name__ == "__main__":
        runpy.run_module("sglang.launch_server", run_name="__main__")
