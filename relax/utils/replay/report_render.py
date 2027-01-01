# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Renderers for structured replay diagnoses.

The renderers are deterministic and consume only diagnosis metadata (bundle
ids, sample ids, hashes and numeric summaries). They do not read or emit raw
trajectory text.
"""

from __future__ import annotations

import html
import json
import math
from typing import Any

from relax.utils.replay.diagnose import (
    BaselineDiff,
    Diagnosis,
    DiagnosisReport,
    StageDiagnosis,
    baseline_to_dict,
    report_to_dict,
)


_FORMATS = ("json", "markdown", "html")


def _effective_diff(report: DiagnosisReport, diff: BaselineDiff | None) -> BaselineDiff | None:
    return diff if diff is not None else report.baseline


def _json_safe(value: Any) -> Any:
    """Convert non-finite floats to RFC 8259-safe strings recursively."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def render_json(report: DiagnosisReport, diff: BaselineDiff | None = None) -> str:
    payload = report_to_dict(report)
    effective = _effective_diff(report, diff)
    payload["baseline"] = baseline_to_dict(effective)
    return json.dumps(_json_safe(payload), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _md(value: Any) -> str:
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md(cell) for cell in row) + " |")
    return lines


def _stage_rows(stage: StageDiagnosis) -> list[Any]:
    return [
        stage.stage,
        stage.status,
        stage.mismatch_count,
        stage.non_finite_count,
        "" if stage.max_abs_error is None else f"{stage.max_abs_error:.6g}",
        ", ".join(f"{name}={count}" for name, count in sorted(stage.affected_samples.items())) or "-",
        ", ".join(f"{name}={count}" for name, count in sorted(stage.affected_groups.items())) or "-",
        ", ".join(f"{name}={count}" for name, count in sorted(stage.affected_batches.items())) or "-",
        ", ".join(f"{name}={count}" for name, count in sorted(stage.field_mismatches.items())) or "-",
        ", ".join(stage.failure_categories) or "-",
        stage.message or "-",
    ]


def render_markdown(report: DiagnosisReport, diff: BaselineDiff | None = None) -> str:
    effective = _effective_diff(report, diff)
    lines = [
        "# Trajectory Replay Diagnostic Report",
        "",
        f"- Root: `{_md(report.root)}`",
        f"- Verdict: **{_md(report.status)}**",
        "- Summary: " + ", ".join(f"{key}={value}" for key, value in sorted(report.summary.items())),
        "",
    ]
    if effective is not None:
        lines.extend(
            [
                "## Baseline Diff",
                "",
                "- Baseline: `" + _md(effective.baseline_root) + "`",
                "- Candidate: `" + _md(effective.candidate_root) + "`",
                "- Changes: " + ", ".join(f"{key}={value}" for key, value in sorted(effective.summary.items())),
                "- Has regressions: **" + ("yes" if effective.has_regressions else "no") + "**",
                "",
            ]
        )
        if effective.changes:
            lines.extend(
                _md_table(
                    ["Bundle", "Change", "Baseline", "Candidate", "Baseline stage", "Candidate stage", "Details"],
                    [
                        [
                            change.key,
                            change.change,
                            change.baseline_status or "-",
                            change.candidate_status or "-",
                            change.baseline_first_divergent_stage or "-",
                            change.candidate_first_divergent_stage or "-",
                            "; ".join(change.details) or "-",
                        ]
                        for change in effective.changes
                    ],
                )
            )
            lines.append("")
    if report.cohorts:
        lines.extend(["## Cohorts", ""])
        lines.extend(
            _md_table(
                ["Cohort", "Expected ranks", "Present ranks", "Missing ranks", "Complete"],
                [
                    [
                        cohort.path,
                        ", ".join(str(rank) for rank in cohort.expected_ranks),
                        ", ".join(str(rank) for rank in cohort.present_ranks) or "-",
                        ", ".join(str(rank) for rank in cohort.missing_ranks) or "-",
                        "yes" if cohort.complete else "no",
                    ]
                    for cohort in report.cohorts
                ],
            )
        )
        lines.append("")
    lines.extend(["## Bundles", ""])
    if report.bundles:
        lines.extend(
            _md_table(
                ["Key", "Bundle", "Status", "First divergent stage", "Failure categories", "Validation"],
                [
                    [
                        bundle.key,
                        bundle.bundle_id or "-",
                        bundle.status,
                        bundle.first_divergent_stage or "-",
                        ", ".join(bundle.failure_categories) or "-",
                        "valid" if bundle.validation.get("valid") else "invalid",
                    ]
                    for bundle in report.bundles
                ],
            )
        )
        lines.append("")
    else:
        lines.extend(["No bundles found.", ""])
    for bundle in report.bundles:
        lines.extend([f"### `{_md(bundle.key)}` — {_md(bundle.status)}", ""])
        if bundle.bundle_id:
            lines.append(f"- Bundle ID: `{_md(bundle.bundle_id)}`")
        if bundle.identity:
            actor_step = bundle.identity.get("actor_step_id")
            rollout = bundle.identity.get("rollout_id")
            if isinstance(actor_step, dict):
                lines.append(
                    _md(f"- Actor step: rollout_id={actor_step.get('rollout_id')} step_id={actor_step.get('step_id')}")
                )
            elif rollout is not None:
                lines.append(_md(f"- Rollout: rollout_id={rollout}"))
            rank = bundle.identity.get("rank")
            if isinstance(rank, dict) and rank:
                lines.append(_md("- Rank: " + ", ".join(f"{key}={value}" for key, value in sorted(rank.items()))))
        if bundle.format_version:
            lines.append(f"- Format: `{_md(bundle.format_version)}`")
        lines.append(f"- Samples: {bundle.sample_count}")
        if bundle.producer:
            producer = ", ".join(f"{key}={value}" for key, value in sorted(bundle.producer.items()))
            lines.append("- Producer: " + (_md(producer) or "-"))
        for error in bundle.validation.get("errors", []):
            lines.append(f"- Validation error: {_md(error)}")
        for warning in bundle.validation.get("warnings", []):
            lines.append(f"- Validation warning: {_md(warning)}")
        if bundle.message:
            lines.append(f"- Message: {_md(bundle.message)}")
        lines.append("")
        if bundle.stages:
            lines.extend(
                _md_table(
                    [
                        "Stage",
                        "Status",
                        "Mismatches",
                        "Non-finite",
                        "Max abs error",
                        "Affected samples",
                        "Groups",
                        "Batches",
                        "Fields",
                        "Categories",
                        "Message",
                    ],
                    [_stage_rows(stage) for stage in bundle.stages],
                )
            )
            lines.append("")
        for stage in bundle.stages:
            if not stage.divergences:
                continue
            lines.append(f"#### `{_md(stage.stage)}` divergence samples")
            lines.append("")
            lines.extend(
                _md_table(
                    ["Field", "Sample", "Token offset", "Expected", "Actual", "Abs error"],
                    [
                        [
                            item.get("field"),
                            item.get("sample_id") or "-",
                            item.get("token_offset") if item.get("token_offset") is not None else "-",
                            item.get("expected") if item.get("expected") is not None else "-",
                            item.get("actual") if item.get("actual") is not None else "-",
                            item.get("abs_error") if item.get("abs_error") is not None else "-",
                        ]
                        for item in stage.divergences
                    ],
                )
            )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _html_options(values: list[str]) -> str:
    return "".join(f'<option value="{_e(value)}">{_e(value)}</option>' for value in sorted(set(values)))


def _attr_json(values: list[str]) -> str:
    return _e(json.dumps(values, ensure_ascii=False, separators=(",", ":")))


def _bundle_html(bundle: Diagnosis) -> str:
    stages = sorted({stage.stage for stage in bundle.stages if stage.status == "fail"})
    categories = bundle.failure_categories
    samples = sorted({sample for stage in bundle.stages for sample in stage.affected_samples})
    search = " ".join(
        [bundle.key, bundle.bundle_id or "", bundle.message, " ".join(categories), " ".join(stages)]
    ).lower()
    parts = [
        f'<section class="bundle" data-status="{_e(bundle.status)}" '
        f'data-stages="{_attr_json(stages)}" data-categories="{_attr_json(categories)}" '
        f'data-samples="{_attr_json(samples)}" data-search="{_e(search)}">',
        f'<h2>{_e(bundle.key)} <span class="badge status-{_e(bundle.status)}">{_e(bundle.status)}</span></h2>',
        '<dl class="meta">',
    ]
    if bundle.bundle_id:
        parts.append(f"<dt>Bundle</dt><dd><code>{_e(bundle.bundle_id)}</code></dd>")
    if bundle.first_divergent_stage:
        parts.append(f"<dt>First divergent stage</dt><dd><code>{_e(bundle.first_divergent_stage)}</code></dd>")
    if bundle.failure_categories:
        parts.append(f"<dt>Failure categories</dt><dd>{_e(', '.join(bundle.failure_categories))}</dd>")
    parts.append(f"<dt>Samples</dt><dd>{_e(bundle.sample_count)}</dd>")
    if bundle.message:
        parts.append(f"<dt>Message</dt><dd>{_e(bundle.message)}</dd>")
    for error in bundle.validation.get("errors", []):
        parts.append(f'<dt class="err">Validation error</dt><dd>{_e(error)}</dd>')
    for warning in bundle.validation.get("warnings", []):
        parts.append(f'<dt class="warn">Validation warning</dt><dd>{_e(warning)}</dd>')
    parts.append("</dl>")
    if bundle.stages:
        parts.append(
            "<table><thead><tr>"
            "<th>Stage</th><th>Status</th><th>Mismatches</th><th>Non-finite</th>"
            "<th>Max abs error</th><th>Affected samples</th><th>Groups</th><th>Batches</th>"
            "<th>Fields</th><th>Categories</th><th>Message</th>"
            "</tr></thead><tbody>"
        )
        for stage in bundle.stages:
            parts.append(
                "<tr>"
                f"<td><code>{_e(stage.stage)}</code></td><td>{_e(stage.status)}</td>"
                f"<td>{_e(stage.mismatch_count)}</td><td>{_e(stage.non_finite_count)}</td>"
                f"<td>{_e('' if stage.max_abs_error is None else f'{stage.max_abs_error:.6g}')}</td>"
                f"<td>{_e(', '.join(f'{k}={v}' for k, v in sorted(stage.affected_samples.items())) or '-')}</td>"
                f"<td>{_e(', '.join(f'{k}={v}' for k, v in sorted(stage.affected_groups.items())) or '-')}</td>"
                f"<td>{_e(', '.join(f'{k}={v}' for k, v in sorted(stage.affected_batches.items())) or '-')}</td>"
                f"<td>{_e(', '.join(f'{k}={v}' for k, v in sorted(stage.field_mismatches.items())) or '-')}</td>"
                f"<td>{_e(', '.join(stage.failure_categories) or '-')}</td>"
                f"<td>{_e(stage.message or '-')}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")
    for stage in bundle.stages:
        if stage.divergences:
            parts.append(f"<h3>{_e(stage.stage)} divergence samples</h3>")
            parts.append(
                "<table><thead><tr><th>Field</th><th>Sample</th><th>Token offset</th>"
                "<th>Expected</th><th>Actual</th><th>Abs error</th></tr></thead><tbody>"
            )
            for item in stage.divergences:
                parts.append(
                    "<tr>"
                    f"<td>{_e(item.get('field'))}</td><td>{_e(item.get('sample_id') or '-')}</td>"
                    f"<td>{_e('-' if item.get('token_offset') is None else item.get('token_offset'))}</td>"
                    f"<td>{_e('-' if item.get('expected') is None else item.get('expected'))}</td>"
                    f"<td>{_e('-' if item.get('actual') is None else item.get('actual'))}</td>"
                    f"<td>{_e('-' if item.get('abs_error') is None else item.get('abs_error'))}</td>"
                    "</tr>"
                )
            parts.append("</tbody></table>")
    parts.append("</section>")
    return "".join(parts)


def render_html(report: DiagnosisReport, diff: BaselineDiff | None = None) -> str:
    effective = _effective_diff(report, diff)
    all_stages = sorted(
        {stage.stage for bundle in report.bundles for stage in bundle.stages if stage.status == "fail"}
    )
    all_categories = sorted({category for bundle in report.bundles for category in bundle.failure_categories})
    all_samples = sorted(
        {sample for bundle in report.bundles for stage in bundle.stages for sample in stage.affected_samples}
    )
    summary_cards = "".join(
        f'<div class="card"><span>{_e(key)}</span><strong>{_e(value)}</strong></div>'
        for key, value in sorted(report.summary.items())
    )
    diff_html = ""
    if effective is not None:
        rows = []
        for change in effective.changes:
            rows.append(
                "<tr>"
                f"<td><code>{_e(change.key)}</code></td><td>{_e(change.change)}</td>"
                f"<td>{_e(change.baseline_status or '-')}</td><td>{_e(change.candidate_status or '-')}</td>"
                f"<td>{_e(change.baseline_first_divergent_stage or '-')}</td>"
                f"<td>{_e(change.candidate_first_divergent_stage or '-')}</td>"
                f"<td>{_e('; '.join(change.details) or '-')}</td>"
                "</tr>"
            )
        diff_html = (
            '<section id="baseline-diff"><h2>Baseline Diff</h2>'
            f"<p>Baseline: <code>{_e(effective.baseline_root)}</code> · "
            f"Candidate: <code>{_e(effective.candidate_root)}</code> · "
            f"Has regressions: <strong>{'yes' if effective.has_regressions else 'no'}</strong></p>"
            "<table><thead><tr><th>Bundle</th><th>Change</th><th>Baseline</th><th>Candidate</th>"
            "<th>Baseline stage</th><th>Candidate stage</th><th>Details</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></section>"
        )
    cohorts_html = ""
    if report.cohorts:
        rows = "".join(
            "<tr>"
            f"<td>{_e(cohort.path)}</td><td>{_e(', '.join(map(str, cohort.expected_ranks)))}</td>"
            f"<td>{_e(', '.join(map(str, cohort.present_ranks)) or '-')}</td>"
            f"<td>{_e(', '.join(map(str, cohort.missing_ranks)) or '-')}</td>"
            f"<td>{'yes' if cohort.complete else 'no'}</td>"
            "</tr>"
            for cohort in report.cohorts
        )
        cohorts_html = (
            "<section><h2>Cohorts</h2><table><thead><tr><th>Cohort</th><th>Expected ranks</th>"
            "<th>Present ranks</th><th>Missing ranks</th><th>Complete</th></tr></thead><tbody>"
            + rows
            + "</tbody></table></section>"
        )
    bundles_html = "".join(_bundle_html(bundle) for bundle in report.bundles) or "<p>No bundles found.</p>"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trajectory Replay Diagnostic Report</title>
<style>
:root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
body {{ margin: 2rem auto; max-width: 1200px; padding: 0 1rem; line-height: 1.45; }}
h1 {{ margin-bottom: 0.25rem; }} .root {{ opacity: 0.75; }}
.cards {{ display: flex; flex-wrap: wrap; gap: 0.75rem; margin: 1rem 0; }}
.card {{ border: 1px solid #8884; border-radius: 6px; padding: 0.5rem 0.9rem; min-width: 7rem; }}
.card span {{ display: block; font-size: 0.78rem; opacity: 0.7; }} .card strong {{ font-size: 1.25rem; }}
.badge {{ border-radius: 999px; padding: 0.1rem 0.55rem; font-size: 0.8rem; border: 1px solid #8886; }}
.status-pass {{ background: #2f9e4422; }} .status-fail {{ background: #d33a2c22; }}
.status-invalid {{ background: #d33a2c22; }} .status-partial {{ background: #d99a0022; }}
section.bundle {{ border: 1px solid #8884; border-radius: 8px; padding: 0.75rem 1rem; margin: 1rem 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 0.5rem 0; font-size: 0.86rem; }}
th, td {{ border: 1px solid #8884; padding: 0.3rem 0.45rem; text-align: left; vertical-align: top; }}
dl.meta {{ display: grid; grid-template-columns: max-content 1fr; gap: 0.15rem 0.75rem; }}
dl.meta dt {{ font-weight: 600; }} dl.meta dd {{ margin: 0; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 1rem 0; align-items: center; }}
select, input {{ padding: 0.35rem; }}
</style>
</head>
<body>
<h1>Trajectory Replay Diagnostic Report</h1>
<p class="root">Root: <code>{_e(report.root)}</code> · Verdict: <strong>{_e(report.status)}</strong></p>
<div class="cards">{summary_cards}</div>
<div class="controls">
<label>Status <select id="statusFilter"><option value="">All</option>{_html_options([status for status in report.summary if report.summary[status]])}</select></label>
<label>Stage <select id="stageFilter"><option value="">All</option>{_html_options(all_stages)}</select></label>
<label>Category <select id="categoryFilter"><option value="">All</option>{_html_options(all_categories)}</select></label>
<label>Sample <select id="sampleFilter"><option value="">All</option>{_html_options(all_samples)}</select></label>
<label>Search <input id="searchFilter" type="search" placeholder="key / bundle / message"></label>
</div>
{diff_html}
{cohorts_html}
<section id="bundles"><h2>Bundles</h2>
{bundles_html}
</section>
<script>
(function () {{
  var status = document.getElementById("statusFilter");
  var stage = document.getElementById("stageFilter");
  var category = document.getElementById("categoryFilter");
  var sample = document.getElementById("sampleFilter");
  var search = document.getElementById("searchFilter");
  function parseList(el, key) {{
    try {{ return JSON.parse(el.dataset[key] || "[]"); }} catch (error) {{ return []; }}
  }}
  function apply() {{
    var s = status.value, st = stage.value, c = category.value, sm = sample.value, q = search.value.toLowerCase();
    document.querySelectorAll("section.bundle").forEach(function (el) {{
      var stages = parseList(el, "stages");
      var categories = parseList(el, "categories");
      var samples = parseList(el, "samples");
      var ok = (!s || el.dataset.status === s)
        && (!st || stages.indexOf(st) >= 0)
        && (!c || categories.indexOf(c) >= 0)
        && (!sm || samples.indexOf(sm) >= 0)
        && (!q || (el.dataset.search || "").indexOf(q) >= 0);
      el.hidden = !ok;
    }});
  }}
  ["input", "change"].forEach(function (type) {{
    [status, stage, category, sample, search].forEach(function (el) {{ el.addEventListener(type, apply); }});
  }});
}})();
</script>
</body>
</html>
"""


def render_report(report: DiagnosisReport, fmt: str, diff: BaselineDiff | None = None) -> str:
    if fmt == "json":
        return render_json(report, diff)
    if fmt == "markdown":
        return render_markdown(report, diff)
    if fmt == "html":
        return render_html(report, diff)
    raise ValueError(f"unsupported report format {fmt!r}; expected one of {', '.join(_FORMATS)}")
