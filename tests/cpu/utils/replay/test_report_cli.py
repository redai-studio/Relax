# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Renderer and `report` CLI tests."""

from __future__ import annotations

import html
import json
import re

import pytest

from relax.tools.trajectory_replay.cli import main
from relax.utils.replay.capture import build_bundle_from_record
from relax.utils.replay.diagnose import diagnose_bundle, diagnose_path, diff_diagnoses
from relax.utils.replay.report_render import render_html, render_json, render_markdown, render_report
from tests.utils.replay.helpers import build_grpo_bundle, make_capture_record, resign_metadata_checksums


def test_render_json_is_deterministic_and_structured(tmp_path):
    build_grpo_bundle(tmp_path / "bundle", corrupt="reward")
    report = diagnose_path(tmp_path / "bundle")

    first = render_json(report)
    second = render_json(report)
    assert first == second
    payload = json.loads(first)
    assert set(payload) == {"root", "status", "bundles", "cohorts", "summary", "baseline"}
    assert payload["status"] == "fail"
    assert payload["baseline"] is None
    bundle = payload["bundles"][0]
    assert bundle["key"] == "."
    stage = next(item for item in bundle["stages"] if item["stage"] == "advantage.estimate")
    assert stage["failure_categories"] == ["tolerance"]
    assert stage["affected_groups"]
    assert stage["affected_batches"]
    assert stage["field_mismatches"]
    assert stage["divergences"]


def test_render_json_includes_baseline_diff(tmp_path):
    baseline = diagnose_path(build_grpo_bundle(tmp_path / "baseline")[0])
    candidate = diagnose_path(build_grpo_bundle(tmp_path / "candidate", corrupt="reward")[0])
    diff = diff_diagnoses(baseline, candidate)
    report = diagnose_path(tmp_path / "candidate")
    report.baseline = diff

    payload = json.loads(render_json(report, diff))

    assert payload["baseline"]["has_regressions"] is True
    assert payload["baseline"]["summary"]["regression"] == 1
    assert payload["baseline"]["changes"][0]["change"] == "regression"


def test_render_markdown_escapes_cells_and_lists_stages(tmp_path):
    build_grpo_bundle(tmp_path / "bad|name", corrupt="reward")

    markdown = render_markdown(diagnose_path(tmp_path))

    assert "# Trajectory Replay Diagnostic Report" in markdown
    assert "bad\\|name" in markdown
    assert "bad|name" not in markdown
    assert "advantage.estimate" in markdown
    assert "Affected samples" in markdown
    assert "divergence samples" in markdown


def test_render_html_escapes_content_and_exposes_filters(tmp_path):
    build_grpo_bundle(tmp_path / "<img src=x onerror=alert(1)>", corrupt="reward")

    report = diagnose_path(tmp_path)
    assert len(report.bundles) == 1
    rendered = render_html(report)

    assert "<img src=x onerror=alert(1)>" not in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
    assert "https://" not in rendered
    for element_id in ("statusFilter", "stageFilter", "categoryFilter", "sampleFilter", "searchFilter"):
        assert f'id="{element_id}"' in rendered
    assert 'data-status="fail"' in rendered
    sections = re.findall(
        r'<section class="bundle" data-status="([^"]*)" data-stages="([^"]*)" '
        r'data-categories="([^"]*)" data-samples="([^"]*)"',
        rendered,
    )
    assert len(sections) == 1
    status, stages, categories, samples = sections[0]
    assert status == "fail"
    assert "advantage.estimate" in json.loads(html.unescape(stages))
    assert "sample" not in json.loads(html.unescape(stages))
    assert json.loads(html.unescape(categories)) == ["tolerance"]
    assert "s-0" in json.loads(html.unescape(samples))


def test_render_report_rejects_unknown_format(tmp_path):
    report = diagnose_path(tmp_path / "missing")
    with pytest.raises(ValueError, match="unsupported report format"):
        render_report(report, "yaml")


def test_cli_report_json_stdout(tmp_path, capsys):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle")

    assert main(["report", str(bundle), "--format", "json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "pass"
    assert payload["bundles"][0]["validation"]["valid"] is True


def test_cli_report_fail_without_gate_exits_zero(tmp_path, capsys):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle", corrupt="reward")

    assert main(["report", str(bundle), "--format", "json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "fail"
    assert payload["bundles"][0]["first_divergent_stage"] == "advantage.estimate"


def test_cli_report_baseline_regression_gate(tmp_path, capsys):
    baseline = build_grpo_bundle(tmp_path / "baseline")[0]
    candidate = build_grpo_bundle(tmp_path / "candidate", corrupt="reward")[0]

    exit_code = main(
        [
            "report",
            str(candidate),
            "--baseline",
            str(baseline),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"]["has_regressions"] is True
    assert payload["baseline"]["changes"][0]["change"] == "regression"


def test_cli_report_baseline_fixed_passes_gate(tmp_path, capsys):
    baseline = build_grpo_bundle(tmp_path / "baseline", corrupt="reward")[0]
    candidate = build_grpo_bundle(tmp_path / "candidate")[0]

    exit_code = main(
        [
            "report",
            str(candidate),
            "--baseline",
            str(baseline),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"]["has_regressions"] is False
    assert payload["baseline"]["changes"][0]["change"] == "fixed"


def test_cli_report_removed_bundle_fails_gate(tmp_path, capsys):
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    build_grpo_bundle(baseline_root / "kept")
    build_grpo_bundle(baseline_root / "removed")
    build_grpo_bundle(candidate_root / "kept")

    exit_code = main(
        [
            "report",
            str(candidate_root),
            "--baseline",
            str(baseline_root),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    changes = {change["key"]: change["change"] for change in payload["baseline"]["changes"]}
    assert changes == {"kept": "unchanged", "removed": "removed"}
    assert payload["baseline"]["has_regressions"] is True


def test_cli_report_fail_on_regression_requires_baseline(tmp_path, capsys):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle")

    assert main(["report", str(bundle), "--format", "json", "--fail-on-regression"]) == 1

    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"] is None


def test_cli_report_missing_candidate_with_gate_fails(tmp_path, capsys):
    baseline = build_grpo_bundle(tmp_path / "baseline")[0]

    exit_code = main(
        [
            "report",
            str(tmp_path / "missing"),
            "--baseline",
            str(baseline),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "invalid"
    assert payload["baseline"]["has_regressions"] is True


def test_cli_report_markdown_output_file(tmp_path, capsys):
    baseline = build_grpo_bundle(tmp_path / "baseline")[0]
    candidate = build_grpo_bundle(tmp_path / "candidate", corrupt="reward")[0]
    output = tmp_path / "reports" / "replay.md"

    exit_code = main(
        [
            "report",
            str(candidate),
            "--baseline",
            str(baseline),
            "--format",
            "markdown",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert capsys.readouterr().out == ""
    markdown = output.read_text(encoding="utf-8")
    assert "## Baseline Diff" in markdown
    assert "pass -&gt; fail" in markdown
    assert "Has regressions: **yes**" in markdown


def test_cli_report_capture_directory_html_output(tmp_path, capsys):
    capture = tmp_path / "capture"
    build_grpo_bundle(capture / "pass")
    build_grpo_bundle(capture / "fail", corrupt="reward")
    output = tmp_path / "reports" / "replay.html"

    assert main(["report", str(capture), "--format", "html", "--output", str(output)]) == 0

    assert capsys.readouterr().out == ""
    rendered = output.read_text(encoding="utf-8")
    assert "<!doctype html>" in rendered
    assert 'data-status="pass"' in rendered
    assert 'data-status="fail"' in rendered
    assert "statusFilter" in rendered


def test_cli_report_capture_directory_json(tmp_path, capsys):
    capture = tmp_path / "capture"
    build_grpo_bundle(capture / "pass")
    build_grpo_bundle(capture / "fail", corrupt="reward")

    assert main(["report", str(capture), "--format", "json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["root"] == str(capture)
    assert payload["status"] == "fail"
    assert payload["summary"]["pass"] == 1
    assert payload["summary"]["fail"] == 1
    assert [bundle["key"] for bundle in payload["bundles"]] == ["fail", "pass"]


def test_render_html_filters_failing_stages_and_parses_sample_ids_with_spaces(tmp_path):
    capture = tmp_path / "capture"
    build_grpo_bundle(capture / "pass")
    fail, _, _ = build_grpo_bundle(capture / "fail", corrupt="reward")
    index_path = fail / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for position, sample in enumerate(index["samples"]):
        sample["sample_id"] = f"s {position}"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    resign_metadata_checksums(fail)

    rendered = render_html(diagnose_path(capture))

    sections = re.findall(
        r'<section class="bundle" data-status="([^"]*)" data-stages="([^"]*)" '
        r'data-categories="([^"]*)" data-samples="([^"]*)"',
        rendered,
    )
    assert len(sections) == 2
    attributes = {
        status: (
            json.loads(html.unescape(stages)),
            json.loads(html.unescape(categories)),
            json.loads(html.unescape(samples)),
        )
        for status, stages, categories, samples in sections
    }
    pass_stages, _pass_categories, _pass_samples = attributes["pass"]
    fail_stages, fail_categories, fail_samples = attributes["fail"]
    assert pass_stages == []
    assert "advantage.estimate" in fail_stages
    assert "sample" not in fail_stages
    assert "loss.value" not in fail_stages
    assert "tolerance" in fail_categories
    assert "s 0" in fail_samples
    stage_options = re.search(r'<select id="stageFilter">(.*?)</select>', rendered, re.S)
    assert stage_options is not None
    assert 'value="sample"' not in stage_options.group(1)
    assert 'value="advantage.estimate"' in stage_options.group(1)
    assert "JSON.parse" in rendered
    assert '"change"' in rendered


def test_render_markdown_escapes_metadata_and_projects_schema_fields(tmp_path):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle", corrupt="reward")
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["producer"]["commit"] = "line1\r\nline2<img src=x onerror=alert(1)>"
    manifest["producer"]["extension"] = "<script>bad</script>"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    index_path = bundle / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["identity"]["extension"] = {"nested": "bad"}
    index["identity"]["actor_step_id"]["extension"] = "bad"
    index["identity"]["rank"]["extra"] = "bad"
    index["identity"]["micro_batch_ids"] = {"bad": "container"}
    index_path.write_text(json.dumps(index), encoding="utf-8")
    resign_metadata_checksums(bundle)

    diagnosis = diagnose_bundle(bundle)
    assert "extension" not in diagnosis.identity
    assert "extension" not in diagnosis.identity["actor_step_id"]
    assert "extra" not in diagnosis.identity["rank"]
    assert "micro_batch_ids" not in diagnosis.identity
    assert "extension" not in diagnosis.producer

    markdown = render_markdown(diagnose_path(tmp_path))
    assert "<img" not in markdown
    assert "&lt;img src=x onerror=alert(1)&gt;" in markdown
    assert "<script>bad</script>" not in markdown
    assert "line1 line2" in markdown
    assert "\r" not in markdown
    assert "extension" not in render_json(diagnose_path(tmp_path))

    broken, _, _ = build_grpo_bundle(tmp_path / "broken")
    broken_index_path = broken / "index.json"
    broken_index = json.loads(broken_index_path.read_text(encoding="utf-8"))
    broken_index["identity"]["extension"] = "<script>bad</script>"
    broken_index_path.write_text(json.dumps(broken_index), encoding="utf-8")
    (broken / "manifest.json").unlink()
    broken_diagnosis = diagnose_bundle(broken)
    assert "extension" not in broken_diagnosis.identity


def test_cli_report_gate_blocks_mixed_fail_and_invalid_bundle(tmp_path, capsys):
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    build_grpo_bundle(baseline_root / "a", corrupt="reward")
    build_grpo_bundle(baseline_root / "b", corrupt="reward")
    build_grpo_bundle(candidate_root / "a", corrupt="reward")
    invalid_bundle = build_grpo_bundle(candidate_root / "b", corrupt="reward")[0]
    (invalid_bundle / "COMPLETE").unlink()

    exit_code = main(
        [
            "report",
            str(candidate_root),
            "--baseline",
            str(baseline_root),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "fail"
    assert payload["summary"]["fail"] == 1
    assert payload["summary"]["invalid"] == 1
    assert payload["baseline"]["has_regressions"] is False


def test_cli_report_gate_blocks_incomplete_cohort_next_to_fail_bundle(tmp_path, capsys):
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    build_grpo_bundle(baseline_root / "fail", corrupt="reward")
    build_grpo_bundle(candidate_root / "fail", corrupt="reward")
    record = make_capture_record("b-cohort")
    record.capture_rank = 0
    record.expected_ranks = [0, 1]
    build_bundle_from_record(record, candidate_root)

    exit_code = main(
        [
            "report",
            str(candidate_root),
            "--baseline",
            str(baseline_root),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "fail"
    assert payload["summary"]["fail"] == 1
    assert payload["summary"]["partial"] == 1
    assert payload["cohorts"][0]["complete"] is False
    assert payload["baseline"]["has_regressions"] is False


def test_cli_report_capture_root_with_non_shard_sentinel_passes_gate(tmp_path, capsys):
    capture = tmp_path / "capture"
    build_grpo_bundle(capture / "healthy")
    (capture / "COMPLETE.md").write_text("report", encoding="utf-8")

    exit_code = main(
        [
            "report",
            str(capture),
            "--baseline",
            str(capture),
            "--format",
            "json",
            "--fail-on-regression",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "pass"
    assert [bundle["key"] for bundle in payload["bundles"]] == ["healthy"]
    assert payload["cohorts"] == []
    assert payload["baseline"]["has_regressions"] is False
