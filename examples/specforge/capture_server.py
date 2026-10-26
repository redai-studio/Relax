# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point; prefer examples.specforge.capture.server."""

from examples.specforge.capture.server import main as main
from examples.specforge.capture.server import parse_args as parse_args


if __name__ == "__main__":
    main()
