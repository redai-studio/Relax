# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Install Relax runtime dependencies without installing a source checkout."""

import os
import sys
from collections.abc import Iterator
from pathlib import Path

from packaging.requirements import Requirement


try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def image_constraints(pyproject: Path, profile: str) -> Iterator[Requirement]:
    """Share platform constraints between CUDA build and validation."""
    groups = tomllib.loads(pyproject.read_text())["dependency-groups"]

    # The base image predates packaging.dependency_groups. pip resolves the actual install.
    def expand(name: str) -> Iterator[Requirement]:
        for entry in groups[name]:
            if isinstance(entry, str):
                yield Requirement(entry)
            else:
                yield from expand(entry["include-group"])

    return (req for req in expand(profile) if req.specifier and (not req.marker or req.marker.evaluate()))


if __name__ == "__main__":
    pyproject = Path(__file__).with_name("pyproject.toml")
    project = tomllib.loads(pyproject.read_text())["project"]
    requirements = project["dependencies"] + project["optional-dependencies"]["examples"]
    args = ["pip", "install", "--no-cache-dir", "--group", f"{pyproject}:{sys.argv[1]}"]
    os.execvp("pip", [*args, *requirements, *sys.argv[2:]])
