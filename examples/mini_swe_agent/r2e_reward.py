# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def _parse_junit_xml(report: str) -> dict[str, str]:
    if not report:
        return {}
    try:
        root = ET.fromstring(report)
    except ET.ParseError:
        return {}
    if root.tag not in ("testsuites", "testsuite"):
        return {}

    results: dict[str, str] = {}
    for case in root.iter("testcase"):
        if case.find("error") is not None:
            status = "ERROR"
        elif case.find("failure") is not None:
            status = "FAILED"
        elif case.find("skipped") is not None:
            continue
        else:
            status = "PASSED"

        file = case.get("file")
        classname = case.get("classname")
        name = case.get("name")
        if not file or not classname or not name:
            return {}

        module = Path(file).with_suffix("").as_posix().replace("/", ".")
        if classname != module and not classname.startswith(module + "."):
            return {}
        qualifier = classname[len(module) :].lstrip(".")
        test_id = f"{qualifier}.{name}" if qualifier else name
        if test_id in results:
            return {}

        results[test_id] = status
    return results


def _r2e_reward(row: dict[str, Any], report: str) -> float:
    if report.startswith("{"):
        try:
            parsed = json.loads(report)
        except json.JSONDecodeError:
            parsed = {}
    else:
        parsed = _parse_junit_xml(report)
    if not parsed or "" in parsed:
        return 0.0
    expected = json.loads(row["expected_output_json"])
    if len(expected) != len(parsed):
        return 0.0

    # Dataset keys can carry a pytest failure detail after the node ID.
    # The same separator is legal inside parameter IDs, so match the longest
    # complete ID in the actual report before removing any detail.
    normalized = {}
    for key, status in expected.items():
        key = re.sub(r"\x1b\[[0-9;]*m", "", key)
        while key not in parsed and " - " in key:
            key = key.rsplit(" - ", 1)[0]
        normalized[key] = status
    return float(normalized == parsed)
