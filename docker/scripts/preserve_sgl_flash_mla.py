# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Keep SGLang's FlashMLA import independent of Megatron's flash-mla wheel."""

import base64
import hashlib
import importlib.metadata as md
import shutil
from pathlib import Path


def main() -> None:
    distribution = md.distribution("sgl-flash-mla")
    if distribution.version.split("+")[0] != "1.0.5":
        raise ValueError(f"Expected sgl-flash-mla 1.0.5, found {distribution.version}")
    # Both providers install flash_mla/__init__.py and flash_mla_interface.py.
    # The SGL fork loads its two native libraries relative to _loader.py.
    root = Path(distribution.locate_file(""))
    destination = root / "relax_sgl_flash_mla"
    for entry in distribution.files or ():
        if entry.parts[0] != "flash_mla" or "__pycache__" in entry.parts:
            continue
        source = root / entry
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        checksum = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        if entry.hash is None or entry.hash.mode != "sha256" or entry.hash.value != checksum:
            raise ValueError(f"{source} differs from the installed sgl-flash-mla wheel")
        target = destination / entry.relative_to("flash_mla")
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".py":
            target.write_text(source.read_text().replace("from flash_mla.", "from ."))
        else:
            shutil.copy2(source, target)
    for stem in ("cuda", "_C_legacy"):
        if not any(destination.glob(f"{stem}.*.so")):
            raise FileNotFoundError(f"Missing FlashMLA extension {stem} in {destination}")


if __name__ == "__main__":
    main()
