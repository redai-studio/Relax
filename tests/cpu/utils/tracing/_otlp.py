# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any


def attributes(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {item["key"]: next(iter(item["value"].values())) for item in items}
