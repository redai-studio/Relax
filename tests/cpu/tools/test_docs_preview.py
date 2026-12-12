# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest


script = Path(__file__).resolve().parents[3] / ".github/scripts/docs_preview.py"
spec = importlib.util.spec_from_file_location("docs_preview", script)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)

RUN = {
    "head_repository": {"id": 71, "full_name": "contributor/Relax"},
    "head_branch": "docs/start",
    "head_sha": "a" * 40,
    "pull_requests": [],
    "id": 12,
    "run_attempt": 2,
}
PR = {"state": "open", "number": 17, "head": {"repo": {"id": 71}, "ref": "docs/start", "sha": "a" * 40}}


def test_docs_preview_resolves_unassociated_fork_without_confusing_equal_shas(monkeypatch, tmp_path: Path) -> None:
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    other = {**PR, "number": 19, "head": {**PR["head"], "repo": {"id": 73}}}
    monkeypatch.setattr(preview, "items", lambda path: [other, PR])
    preview.resolve(RUN)
    assert output.read_text() == "number=17\n"

    # One source branch can have PRs targeting two different base branches.
    monkeypatch.setattr(preview, "items", lambda path: [PR, {**PR, "number": 20}])
    with pytest.raises(ValueError, match="Multiple PRs"):
        preview.resolve(RUN)
    preview.resolve({**RUN, "pull_requests": [{"number": 20}]})
    assert output.read_text().splitlines() == ["number=17", "number=20"]


def test_docs_preview_only_deploys_current_build_attempt(monkeypatch, tmp_path: Path) -> None:
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name in ("index.html", "en/index.html", "zh/index.html", "favicon-32.png", "openapi/rollout.json"):
            archive.writestr(name, b"content")
    artifact = {
        "id": 35,
        "expired": False,
        "size_in_bytes": len(data.getvalue()),
        "digest": "sha256:" + hashlib.sha256(data.getvalue()).hexdigest(),
    }
    responses = {
        "actions/runs/12/artifacts?name=docs-preview-2": json.dumps({"total_count": 1, "artifacts": [artifact]}),
        "actions/artifacts/35/zip": data.getvalue(),
        "pulls/17": json.dumps(PR),
    }
    monkeypatch.setattr(preview, "api", responses.__getitem__)
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    preview.prepare(RUN, 17, tmp_path)
    assert output.read_text() == "ready=true\n"
    assert (tmp_path / "site/zh/index.html").read_bytes() == b"content"

    responses["pulls/17"] = json.dumps({**PR, "head": {**PR["head"], "sha": "b" * 40}})
    stale = tmp_path / "stale"
    stale.mkdir()
    preview.prepare(RUN, 17, stale)
    assert output.read_text() == "ready=true\n"

    responses["actions/artifacts/35/zip"] += b"modified"
    with pytest.raises(ValueError, match="digest"):
        preview.prepare(RUN, 17, tmp_path)


@pytest.mark.parametrize(
    "name", ["../outside.js", "functions/api.js", "_worker.js/index.js", "_routes.json", "link.js"]
)
def test_docs_preview_rejects_unsafe_file_before_writing(tmp_path: Path, name: str) -> None:
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        entry = ZipInfo(name)
        if name == "link.js":
            entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(entry, b"target")
    with ZipFile(data) as archive, pytest.raises(ValueError, match="Unsafe"):
        preview.extract_site(archive, tmp_path / "site")
    assert not any(p.is_file() or p.is_symlink() for p in tmp_path.rglob("*"))


def test_docs_preview_rejects_unverified_deployment(monkeypatch, tmp_path: Path) -> None:
    deployment = {
        "type": "pages-deploy-detailed",
        "environment": "preview",
        "pages_project": "example",
        "url": "https://a1b2c3d4.example.pages.dev",
        "alias": "pr-17.example.pages.dev",
        "deployment_trigger": {"metadata": {"commit_hash": "a" * 40}},
    }
    (tmp_path / "deployment.jsonl").write_text(json.dumps(deployment))
    (tmp_path / "site/en").mkdir(parents=True)
    (tmp_path / "site/en/index.html").write_bytes(b"expected")
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(preview.subprocess, "check_output", lambda cmd: b"wrong site200")
    with pytest.raises(ValueError, match="Unexpected Pages"):
        preview.verify(RUN, 18, tmp_path, "example")
    with pytest.raises(ValueError, match="Deployed content differs"):
        preview.verify(RUN, 17, tmp_path, "example")
    assert not output.exists()


def test_docs_preview_only_updates_its_own_comment_while_open(monkeypatch) -> None:
    monkeypatch.setenv("PREVIEW_URL", "https://a1b2c3d4.example.pages.dev")
    bot = {"login": "github-actions[bot]"}
    comments = [
        {"id": 10, "user": {"login": "contributor"}, "body": "<!-- relax-ci:docs-preview -->"},
        {"id": 11, "user": bot, "body": "welcome"},
        {"id": 12, "user": bot, "body": "<!-- relax-ci:docs-preview -->\nOld preview"},
    ]
    writes = []
    current = PR.copy()

    def github(path: str, *args: str) -> str:
        if path == "pulls/17":
            return json.dumps(current)
        if path.startswith("issues/17/comments") and "--paginate" in args:
            return json.dumps([comments])
        writes.append((path, args))
        return ""

    monkeypatch.setattr(preview, "api", github)
    preview.comment(RUN, 17, "example")
    [(path, args)] = writes
    assert path == "issues/comments/12" and "PATCH" in args
    assert "https://pr-17.example.pages.dev/" in args[-1]
    assert "https://a1b2c3d4.example.pages.dev/" in args[-1]
    comments[-1]["body"] = args[-1].removeprefix("body=")
    monkeypatch.setenv("PREVIEW_URL", "")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/Relax")
    failure = {**RUN, "conclusion": "failure", "html_url": "https://github.com/org/Relax/actions/runs/13"}
    preview.comment(failure, 17, "example")
    body = writes[-1][1][-1]
    assert failure["html_url"] in body and "Last successful" in body
    assert "a1b2c3d4.example.pages.dev" in body and "pr-17.example.pages.dev" not in body

    current["state"] = "closed"
    preview.comment(RUN, 17, "example")
    assert len(writes) == 2
