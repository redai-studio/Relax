# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Structured R2E scoring and runner integration regressions."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from examples.mini_swe_agent.r2e_reward import _parse_junit_xml, _r2e_reward


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples/mini_swe_agent"


def score(expected, xml):
    return _r2e_reward({"expected_output_json": json.dumps(expected)}, xml)


def _case(selector, status="PASSED", message=""):
    case = ET.Element("testcase")
    properties = ET.SubElement(case, "properties")
    ET.SubElement(properties, "property", name="r2e_nodeid", value=f"r2e_tests/test_calc.py::{selector}")
    if status != "PASSED":
        ET.SubElement(case, {"FAILED": "failure", "ERROR": "error", "SKIPPED": "skipped"}[status], message=message)
    return case


def report(*cases):
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite")
    suite.extend(cases)
    return ET.tostring(root, encoding="unicode")


CASES = [
    ("passed", {"test_ok": "PASSED"}, report(_case("test_ok")), 1.0),
    (
        "failed_mentions_passed",
        {"test_ok": "PASSED"},
        report(_case("test_ok", "FAILED", message="assert 'PASSED' == 'FAILED'")),
        0.0,
    ),
    ("expected_failed", {"test_ok": "FAILED"}, report(_case("test_ok", "FAILED")), 1.0),
    ("expected_error", {"test_ok": "ERROR"}, report(_case("test_ok", "ERROR", message="PASSED")), 1.0),
    ("error_mismatch", {"test_ok": "PASSED"}, report(_case("test_ok", "ERROR")), 0.0),
    (
        "class_method",
        {"TestMath.test_add": "PASSED"},
        report(_case("TestMath::test_add")),
        1.0,
    ),
    ("parametrized", {"test_add[1]": "PASSED"}, report(_case("test_add[1]")), 1.0),
    (
        "parameter_contains_summary_separator",
        {"test_polynomial[x - y]": "PASSED", "test_polynomial[z - y] - AssertionError": "FAILED"},
        report(_case("test_polynomial[x - y]"), _case("test_polynomial[z - y]", "FAILED")),
        1.0,
    ),
    ("skipped_ignored", {"test_ok": "PASSED"}, report(_case("test_skip", "SKIPPED"), _case("test_ok")), 1.0),
    (
        "xfail_ignored",
        {"test_ok": "PASSED"},
        report(_case("test_xfail", "SKIPPED", message="xfail"), _case("test_ok")),
        1.0,
    ),
    ("empty", {}, report(), 0.0),
    ("missing_report", {"test_ok": "PASSED"}, "", 0.0),
    ("malformed_xml", {"test_ok": "PASSED"}, "<testsuites>", 0.0),
    ("wrong_root", {"test_ok": "PASSED"}, "<log><testcase /></log>", 0.0),
    ("duplicate_id", {"test_ok": "PASSED"}, report(_case("test_ok"), _case("test_ok", "FAILED")), 0.0),
    ("missing_expected", {"test_ok": "PASSED", "test_other": "PASSED"}, report(_case("test_ok")), 0.0),
    ("expected_suffix_and_ansi", {"\x1b[1mtest_ok\x1b[0m - detail": "PASSED"}, report(_case("test_ok")), 1.0),
]


@pytest.mark.parametrize("name, expected, xml, wanted", CASES, ids=[case[0] for case in CASES])
def test_xml_reward_regression(name, expected, xml, wanted):
    assert score(expected, xml) == wanted


@pytest.mark.parametrize(
    "nodeids",
    [
        [],
        [""],
        ["test_calc.py"],
        ["::test_ok"],
        ["test_calc.py::"],
        ["test_calc.py::::test_ok"],
        ["test_calc.py::test_ok"] * 2,
    ],
)
def test_junit_requires_one_valid_nodeid(nodeids):
    case = ET.Element("testcase", file="test_calc.py", classname="test_calc", name="test_ok")
    props = ET.SubElement(case, "properties")
    for nodeid in nodeids:
        ET.SubElement(props, "property", name="r2e_nodeid", value=nodeid)
    assert score({"test_ok": "PASSED"}, report(case)) == 0.0


def test_real_pytest_junit_xml(tmp_path):
    (tmp_path / "helpers.py").write_text("def test_imported(self): pass\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n"
        "    for item in items:\n"
        "        item.user_properties.append(('existing_hook', 'loaded'))\n",
        encoding="utf-8",
    )
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\nfrom helpers import test_imported\n\n"
        "def test_ok():\n    assert True\n\n"
        "def test_fail():\n    assert 'PASSED' == 'FAILED'\n\n"
        "class TestMath:\n"
        "    @pytest.mark.parametrize('value', [2], ids=['left - right::end'])\n"
        "    def test_add(self, value):\n        assert 1 + 1 == value\n\n"
        "@pytest.mark.parametrize('value', [1])\n"
        "def test_param(value):\n    assert value == 1\n\n"
        "@pytest.mark.skip(reason='not scored')\n"
        "def test_skip():\n    assert False\n\n"
        "@pytest.fixture\n"
        "def broken_teardown():\n    yield\n    raise RuntimeError('teardown failed')\n\n"
        "def test_skip_teardown(broken_teardown):\n    pytest.skip('skip during test')\n",
        encoding="utf-8",
    )
    script = tmp_path / "run_tests.sh"
    script.write_text(
        f"#!/bin/bash\n{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider {shlex.quote(str(sample))}\n",
        encoding="utf-8",
    )
    xml_path = tmp_path / "results.xml"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(EXAMPLE_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTEST_ADDOPTS"] = f"-p r2e_pytest_nodeid --junitxml={xml_path} -o junit_family=xunit1"
    result = subprocess.run(["bash", str(script)], cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert xml_path.is_file()
    xml = xml_path.read_text(encoding="utf-8")
    imported = ET.fromstring(xml).find(".//testcase[@name='test_imported']")
    assert imported is not None and imported.get("file") == "helpers.py"
    assert imported.find("error") is not None
    properties = {prop.get("name"): prop.get("value") for prop in imported.findall("properties/property")}
    assert properties["existing_hook"] == "loaded"
    assert properties["r2e_nodeid"] == "test_sample.py::test_imported"
    expected = {
        "test_ok": "PASSED",
        "test_fail": "FAILED",
        "test_imported": "ERROR",
        "TestMath.test_add[left - right::end]": "PASSED",
        "test_param[1]": "PASSED",
    }
    assert score(expected, xml) == 0.0
    expected = {**expected, "test_skip_teardown": "ERROR"}
    assert _parse_junit_xml(xml) == expected
    assert score(expected, xml) == 1.0
    assert score({**expected, "test_fail": "PASSED"}, xml) == 0.0


@pytest.mark.parametrize(
    "expected, result_json, wanted",
    [
        ({"TestPillow.test_ok": "PASSED"}, '{"TestPillow.test_ok": "PASSED"}', 1.0),
        ({"TestPillow.test_ok": "FAILED"}, '{"TestPillow.test_ok": "FAILED"}', 1.0),
        ({"test_text[<?xml]": "PASSED"}, '{"test_text[<?xml]": "PASSED"}', 1.0),
        ({"TestTornado.test_ws": "ERROR"}, '{"TestTornado.test_ws": "ERROR"}', 1.0),
        ({"TestPillow.test_ok": "PASSED"}, '{"TestPillow.test_ok": "FAILED"}', 0.0),
        ({"TestPillow.test_ok": "PASSED"}, "{}", 0.0),
        ({"TestPillow.test_ok": "PASSED"}, "{invalid", 0.0),
        ({"": "PASSED"}, '{"": "PASSED"}', 0.0),
    ],
)
def test_unittest_json_reward(expected, result_json, wanted):
    assert score(expected, result_json) == wanted


@pytest.mark.parametrize("filename", ["unittest_custom_runner.py", "tornado_unittest_runner.py"])
def test_r2e_unittest_runner_json_export(tmp_path, filename):
    import textwrap

    runner = tmp_path / filename
    runner.write_text(
        textwrap.dedent(
            """\
            import sys
            import unittest

            class Result(unittest.TestResult):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.results = []

                def _record(self, test, status, detail):
                    self.results.append((f"sample::{test.__class__.__name__}::{test._testMethodName}", status, detail))

                def addSuccess(self, test):
                    super().addSuccess(test)
                    self._record(test, "passed", None)

                def addFailure(self, test, err):
                    super().addFailure(test, err)
                    self._record(test, "failed", err)

                def addError(self, test, err):
                    super().addError(test, err)
                    self._record(test, "error", err)

                def addSkip(self, test, reason):
                    super().addSkip(test, reason)
                    self._record(test, "skipped", reason)

            class Sample(unittest.TestCase):
                def test_ok(self):
                    self.assertTrue(True)

                def test_fail(self):
                    self.assertEqual("PASSED", "FAILED")

                def test_error(self):
                    raise RuntimeError("PASSED")

                @unittest.skip("FAILED import")
                def test_skip(self):
                    pass

            def main():
                suite = unittest.defaultTestLoader.loadTestsFromTestCase(Sample)
                runner = unittest.TextTestRunner(resultclass=Result)
                result = runner.run(suite)
                sys.exit(not result.wasSuccessful())

            if __name__ == "__main__":
                main()
            """
        ),
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(EXAMPLE_DIR / "r2e_unittest_adapter.py"), str(tmp_path)], check=True)

    result_path = tmp_path / "results.json"
    env = os.environ.copy()
    env["R2E_RESULTS_JSON"] = str(result_path)
    run = subprocess.run([sys.executable, str(runner)], env=env, capture_output=True, text=True)
    assert run.returncode == 1, run.stdout + run.stderr
    results = json.loads(result_path.read_text(encoding="utf-8"))
    assert results == {
        "Sample.test_error": "ERROR",
        "Sample.test_fail": "FAILED",
        "Sample.test_ok": "PASSED",
    }
    assert score(results, result_path.read_text(encoding="utf-8")) == 1.0
    assert score({**results, "Sample.test_fail": "PASSED"}, result_path.read_text(encoding="utf-8")) == 0.0
