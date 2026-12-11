# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Print the default and example dependencies for the runtime images."""

import sys
from pathlib import Path

import tomllib


if __name__ == "__main__":
    with Path(sys.argv[1]).open("rb") as stream:
        project = tomllib.load(stream)["project"]
    print(*project["dependencies"], *project["optional-dependencies"]["examples"], sep="\n")
