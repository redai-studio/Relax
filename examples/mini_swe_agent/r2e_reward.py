# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import re
import xml.etree.ElementTree as ET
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

        properties = case.findall("properties/property[@name='r2e_nodeid']")
        if len(properties) != 1:
            return {}
        path, _, selector = properties[0].get("value", "").partition("::")
        # Convert collection scopes to the dataset's dotted keys, leaving the parameter ID intact.
        scope, bracket, parameter = selector.partition("[")
        parts = scope.split("::")
        if not path.endswith(".py") or not all(parts):
            return {}
        test_id = ".".join(parts) + bracket + parameter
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
