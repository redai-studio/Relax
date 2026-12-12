# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Publish PR documentation from a completed build without running PR code."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile


MARKER = "<!-- relax-ci:docs-preview -->"
STATIC_TYPES = frozenset(
    ".avif .css .gif .html .ico .jpeg .jpg .js .json .md .mp4 .png .svg .txt .webp .woff .woff2 .xml".split()
)
RESERVED = {"functions", "_worker.js", "_headers", "_redirects", "_routes.json", "wrangler.json"}
PROBES = {
    "en/": "en/index.html",
    "zh/": "zh/index.html",
    "favicon-32.png": "favicon-32.png",
    "openapi/rollout.json": "openapi/rollout.json",
}
MIB = 1024 * 1024


def api(path: str, *args: str) -> bytes:
    return subprocess.check_output(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}", *args])


def items(path: str) -> list[dict]:
    return [item for page in json.loads(api(path, "--paginate", "--slurp")) for item in page]


def output(key: str, value: str | int) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        stream.write(f"{key}={value}\n")


def matches(pr: dict, run: dict) -> bool:
    head = pr["head"]
    return (
        pr["state"] == "open"
        and (head["repo"] or {}).get("id") == run["head_repository"]["id"]
        and head["ref"] == run["head_branch"]
        and head["sha"] == run["head_sha"]
    )


def resolve(run: dict) -> None:
    # GitHub frequently leaves workflow_run.pull_requests empty for forks.
    if not run["head_repository"]:
        return
    owner = run["head_repository"]["full_name"].split("/")[0]
    query = urlencode({"state": "open", "head": f"{owner}:{run['head_branch']}"})
    associated = {pr["number"] for pr in run.get("pull_requests") or []}
    candidates = [
        pr["number"]
        for pr in items(f"pulls?{query}")
        if matches(pr, run) and (not associated or pr["number"] in associated)
    ]
    if len(candidates) > 1:
        raise ValueError("Multiple PRs match this build. Refusing to guess the target.")
    if candidates:
        output("number", candidates[0])


def extract_site(archive: ZipFile, site: Path) -> None:
    """Only materialize ordinary static files in a new directory."""
    entries = archive.infolist()
    if len(entries) > 20_000 or sum(entry.file_size for entry in entries) > 512 * MIB:
        raise ValueError("Preview exceeds the file count or size limit")
    site.mkdir()
    for entry in entries:
        if entry.is_dir():
            continue
        parts = entry.orig_filename.split("/")
        if (
            stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
            or entry.file_size > 25 * MIB
            or entry.orig_filename != entry.filename
            or "\\" in entry.filename
            or not entry.filename.isprintable()
            or any(not part or part.startswith(".") or part.casefold() in RESERVED for part in parts)
            or Path(entry.filename).suffix.lower() not in STATIC_TYPES
        ):
            raise ValueError("Unsafe or unsupported file in the docs preview")
        target = site.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry) as source, target.open("xb") as dest:
            shutil.copyfileobj(source, dest)
    if not all((site / path).is_file() for path in ["index.html", *PROBES.values()]):
        raise ValueError("Incomplete docs preview")


def prepare(run: dict, number: int, temp: Path) -> None:
    name = f"docs-preview-{run['run_attempt']}"
    artifacts = json.loads(api(f"actions/runs/{run['id']}/artifacts?name={name}"))
    if artifacts["total_count"] != 1:
        raise ValueError("Expected exactly one preview artifact from this build attempt")
    artifact = artifacts["artifacts"][0]
    if artifact["expired"] or artifact["size_in_bytes"] > 512 * MIB:
        raise ValueError("Expired or oversized preview")
    data = api(f"actions/artifacts/{artifact['id']}/zip")
    if f"sha256:{hashlib.sha256(data).hexdigest()}" != artifact["digest"]:
        raise ValueError("Preview artifact digest mismatch")
    with ZipFile(io.BytesIO(data)) as archive:
        extract_site(archive, temp / "site")
    # A newer push may have arrived while this run waited for the previous deploy.
    if matches(json.loads(api(f"pulls/{number}")), run):
        output("ready", "true")


def verify(run: dict, number: int, temp: Path, project: str) -> None:
    records = (temp / "deployment.jsonl").read_text().splitlines()
    (deployment,) = [record for record in map(json.loads, records) if record["type"] == "pages-deploy-detailed"]
    url = deployment["url"].rstrip("/")
    if (
        deployment["environment"] != "preview"
        or deployment["pages_project"] != project
        or deployment["deployment_trigger"]["metadata"]["commit_hash"] != run["head_sha"]
        or (deployment.get("alias") or "").removeprefix("https://").rstrip("/") != f"pr-{number}.{project}.pages.dev"
        or not re.fullmatch(rf"https://[a-z0-9-]+\.{re.escape(project)}\.pages\.dev", url)
    ):
        raise ValueError("Unexpected Pages deployment")
    for route, path in PROBES.items():
        # Use the immutable deployment URL. Never follow redirects from a PR site.
        response = subprocess.check_output(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--retry-all-errors",
                "--max-time",
                "15",
                "--max-filesize",
                str(25 * MIB),
                "--write-out",
                "%{http_code}",
                f"{url}/{route}",
            ]
        )
        if response != (temp / "site" / path).read_bytes() + b"200":
            raise ValueError(f"Deployed content differs at {route}")
    output("url", url)


def comment(run: dict, number: int, project: str) -> None:
    comments = items(f"issues/{number}/comments?per_page=100")
    previous = next(
        (c for c in comments if c["user"]["login"] == "github-actions[bot]" and c["body"].startswith(MARKER)), None
    )
    if not matches(json.loads(api(f"pulls/{number}")), run):
        return
    sha = run["head_sha"][:8]
    url = os.environ["PREVIEW_URL"]
    if url:
        alias = f"https://pr-{number}.{project}.pages.dev"
        message = (
            f"[Latest preview]({alias}/) · [Preview for `{sha}`]({url}/)\n\n"
            "This public site contains unreviewed content from the pull request."
        )
    else:
        repo = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
        log = (
            run["html_url"] if run["conclusion"] == "failure" else f"{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        )
        message = f"[Preview failed for `{sha}`]({log})."
        # Retain only a previously verified, immutable URL, never a moving alias.
        last = re.search(
            rf"\[Preview for `[a-f0-9]{{8}}`\]\(https://[a-z0-9-]+\.{re.escape(project)}\.pages\.dev/\)",
            previous["body"] if previous else "",
        )
        if last:
            message += f"\n\nLast successful build · {last[0]} (unreviewed content)"
    body = f"{MARKER}\n### Documentation preview\n\n{message}"
    if previous:
        if previous["body"] != body:
            api(f"issues/comments/{previous['id']}", "--method", "PATCH", "-f", f"body={body}")
    else:
        api(f"issues/{number}/comments", "--method", "POST", "-f", f"body={body}")


if __name__ == "__main__":
    workflow_run = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"]
    command = sys.argv[1]
    if command == "resolve":
        resolve(workflow_run)
    else:
        pr_number = int(os.environ["PR_NUMBER"])
        runner_temp = Path(os.environ["RUNNER_TEMP"])
        pages_project = os.environ["PAGES_PROJECT"]
        if command == "prepare":
            prepare(workflow_run, pr_number, runner_temp)
        elif command == "verify":
            verify(workflow_run, pr_number, runner_temp, pages_project)
        elif command == "comment":
            comment(workflow_run, pr_number, pages_project)
        else:
            raise ValueError("Unknown preview command")
