# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Print pip requirements for the Relax runtime and examples in an image."""

import argparse
import sys
from pathlib import Path

import tomllib
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pyproject", type=Path)
    parser.add_argument("--platform", help="Image profile from tool.relax.images")
    parser.add_argument("--late", action="store_true", help="Emit the platform's late install only")
    args = parser.parse_args()

    with args.pyproject.open("rb") as stream:
        config = tomllib.load(stream)
    profiles = config["tool"]["relax"]["images"]
    if args.platform and args.platform not in profiles:
        parser.error(f"unknown image platform: {args.platform}")
    profile = profiles.get(args.platform, {})
    if args.late:
        if "late" not in profile:
            parser.error("--late requires a platform with a late install")
        sys.stdout.write("\n".join(profile["late"]) + "\n")
        return

    project = config["project"]
    common = project["dependencies"] + project["optional-dependencies"]["examples"]
    platform_requirements = profile.get("requirements", [])
    replaced = {canonicalize_name(Requirement(req).name) for req in platform_requirements}
    replaced.update(canonicalize_name(name) for name in profile.get("provided", []))
    requirements = [req for req in common if canonicalize_name(Requirement(req).name) not in replaced]
    sys.stdout.write("\n".join(requirements + platform_requirements) + "\n")


if __name__ == "__main__":
    main()
