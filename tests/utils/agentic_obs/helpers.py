# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared helpers for the agentic observability tests.

These read a stream the writer just closed: every line is expected to parse.
The offline audit needs different behaviour — it must survive a torn tail from
a crashed producer — so ``relax.utils.agentic_obs.version_audit`` keeps its own
reader instead of sharing this one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse every non-blank UTF-8 line of ``path`` as one JSON object."""

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
