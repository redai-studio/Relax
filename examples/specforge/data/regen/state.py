# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-writer SQLite ledger; JSONL exports are replaceable views."""

from __future__ import annotations

import fcntl
import hashlib
import json
import sqlite3
from typing import TYPE_CHECKING, Any

from examples.specforge.data.io import atomic_jsonl, fingerprint, serialize
from examples.specforge.data.regen.events import generation_events, source_identity
from examples.specforge.relax_adapter.corpus import iter_rows


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from examples.specforge.data.regen.config import GenerationConfig


OUTPUT_LAYOUT_VERSION = 3


class RunState:
    def __init__(
        self,
        output_dir: Path,
        manifest: dict,
        *,
        resume: bool,
        rendered_path: Path | None = None,
        input_path: Path | None = None,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir / "regen_state"
        self.rendered_path = rendered_path or self.output_dir / "rendered.jsonl"
        # Keep the root lock compatible with older regen processes.
        self.lock = (output_dir / ".lock").open("a")
        self.output_lock = None
        self.db: sqlite3.Connection | None = None
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if rendered_path is not None:
                self.output_lock = rendered_path.with_name(f".{rendered_path.name}.lock").open("a")
                fcntl.flock(self.output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.output_dir.mkdir(exist_ok=True)
            self._migrate_legacy(output_dir, manifest, resume=resume, input_path=input_path)
            path = self.output_dir / "state.sqlite3"
            exists = path.exists()
            if exists and not resume:
                raise ValueError(
                    "Run already exists; set data_preparation.resume=true or choose a fresh output directory"
                )
            if not exists and any(self.output_dir.iterdir()):
                raise ValueError("Output directory must be fresh or contain a resumable state.sqlite3")
            self.db = sqlite3.connect(path)
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript(
                "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS sources (key TEXT PRIMARY KEY, digest TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS events ("
                "id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE NOT NULL, event TEXT NOT NULL, "
                "status TEXT NOT NULL, result TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 0);"
                "CREATE INDEX IF NOT EXISTS pending_events ON events(status, ordinal);"
            )
            saved = self.db.execute("SELECT value FROM settings WHERE key='manifest'").fetchone()
            if saved is not None and saved[0] != serialize(manifest):
                raise ValueError("Resume configuration/tokenizer/encoder differs from the original run")
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO settings VALUES ('manifest', ?)", (serialize(manifest),))
                if manifest.get("generation", {}).get("agentspark"):
                    # A lost session may already have executed tools. Never replay it on plain resume.
                    self.db.execute(
                        "UPDATE events SET status='error', error='interrupted_agent_session' WHERE status='running'"
                    )
                else:
                    self.db.execute("UPDATE events SET status='pending' WHERE status='running'")
            self.run_id = fingerprint(manifest)
        except BaseException:
            self.close()
            raise

    def _migrate_legacy(self, root: Path, manifest: dict, *, resume: bool, input_path: Path | None) -> None:
        """Move a legacy ledger only while holding its original writer lock."""
        destination = self.output_dir / "state.sqlite3"
        previous = [path for path in (root / "state.sqlite3", root / "state/state.sqlite3") if path.exists()]
        if len(previous) + destination.exists() > 1:
            raise ValueError("Multiple regeneration ledgers exist; choose one run before resuming")
        if not previous:
            return
        if not resume:
            raise ValueError("Run already exists; set data_preparation.resume=true or choose a fresh output directory")
        legacy = previous[0]
        exports = ("dataset.jsonl", "rendered.jsonl", "errors.jsonl", "skipped.jsonl", "manifest.json", "report.json")
        if input_path is not None and any(
            input_path.resolve() == (legacy.parent / name).resolve() for name in exports
        ):
            raise ValueError("Input is a legacy export being migrated; use a separate output directory")
        if any(path.name not in exports for path in self.output_dir.iterdir()):
            raise ValueError("Cannot migrate legacy ledger into a nonempty state directory")
        connection = sqlite3.connect(legacy)
        try:
            # Reading recovers a hot rollback journal before the database moves.
            saved = connection.execute("SELECT value FROM settings WHERE key='manifest'").fetchone()
            if saved is None or saved[0] != serialize(manifest):
                raise ValueError("Resume configuration/tokenizer/encoder differs from the original run")
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            connection.close()
        # Move exports first: if interrupted, the legacy DB remains authoritative
        # and another resume can finish these moves before moving the database.
        for name in exports:
            source, target = legacy.parent / name, self.output_dir / name
            if source.exists():
                if target.exists():
                    raise ValueError(f"Conflicting legacy export during migration: {name}")
                source.replace(target)
        legacy.replace(destination)

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        if self.output_lock is not None:
            self.output_lock.close()
        self.lock.close()

    def import_sources(self, path: Path, config: GenerationConfig) -> None:
        """Validate the entire source set before making any generation
        requests.

        Reordering is allowed; edited, added, removed or duplicate sources
        fail. All inserts are one transaction, including the initialized
        marker.
        """
        initialized = self.db.execute("SELECT value FROM settings WHERE key='initialized'").fetchone() is not None
        self.db.execute("CREATE TEMP TABLE seen (key TEXT PRIMARY KEY)")
        try:
            with self.db:
                ordinal = 0
                for index, row in iter_rows(path):
                    if config.agentspark:
                        from examples.specforge.data.regen.agentspark import session_event

                        row = session_event(row, path.name, index, self.run_id)
                        key = row["metadata"]["specforge_regen"]["source_key"]
                        # Ignore the synthetic row_index when matching a stable source ID.
                        digest = fingerprint(row["envelope"])
                    else:
                        key = source_identity(row)
                        digest = fingerprint(row)
                    try:
                        self.db.execute("INSERT INTO seen VALUES (?)", (key,))
                    except sqlite3.IntegrityError as error:
                        raise ValueError(f"Duplicate source identity: {row['id']!r}") from error
                    if initialized:
                        saved = self.db.execute("SELECT digest FROM sources WHERE key=?", (key,)).fetchone()
                        if config.agentspark and saved and saved[0] != digest:
                            # Older ledgers hashed the entire event, including its original row index.
                            event = self.db.execute("SELECT event FROM events WHERE id=?", (row["id"],)).fetchone()
                            old = json.loads(event[0]) if event else None
                            if old and fingerprint(old) == saved[0] and fingerprint(old["envelope"]) == digest:
                                self.db.execute("UPDATE sources SET digest=? WHERE key=?", (digest, key))
                                continue
                        if saved is None or saved[0] != digest:
                            raise ValueError(f"Source changed since initial run: {row['id']!r}")
                        continue
                    self.db.execute("INSERT INTO sources VALUES (?, ?)", (key, digest))
                    events = (
                        [(row["id"], row, None)] if config.agentspark else generation_events(row, config, self.run_id)
                    )
                    for event_id, event, reason in events:
                        self.db.execute(
                            "INSERT INTO events(id, ordinal, event, status, error) VALUES (?, ?, ?, ?, ?)",
                            (event_id, ordinal, serialize(event), "skipped" if reason else "pending", reason),
                        )
                        ordinal += 1
                seen = self.db.execute("SELECT COUNT(*) FROM seen").fetchone()[0]
                if seen == 0:
                    raise ValueError("Input contains no canonical samples")
                if seen != self.db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]:
                    raise ValueError("Source rows were removed; use the original input or a fresh run")
                self.db.execute("INSERT OR IGNORE INTO settings VALUES ('initialized', 'true')")
        finally:
            self.db.execute("DROP TABLE seen")

    def retry_errors(self) -> None:
        with self.db:
            self.db.execute("UPDATE events SET status='pending', error=NULL WHERE status='error'")

    def claim(self) -> tuple[str, dict] | None:
        with self.db:
            row = self.db.execute(
                "SELECT id, event FROM events WHERE status='pending' ORDER BY ordinal LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            self.db.execute("UPDATE events SET status='running' WHERE id=?", (row[0],))
        return row[0], json.loads(row[1])

    def attempted(self, event_id: str) -> None:
        with self.db:
            self.db.execute("UPDATE events SET attempts=attempts+1 WHERE id=?", (event_id,))

    def finish(self, event_id: str, status: str, *, result: dict | None = None, error: str | None = None) -> None:
        with self.db:
            self.db.execute(
                "UPDATE events SET status=?, result=?, error=? WHERE id=?",
                (status, serialize(result) if result is not None else None, error, event_id),
            )

    def _rows(self, status: str, field: str | None = None) -> Iterator[dict]:
        for event_id, event, result, error, attempts in self.db.execute(
            "SELECT id, event, result, error, attempts FROM events WHERE status=? ORDER BY ordinal", (status,)
        ):
            if field:
                value = json.loads(result)[field]
                if isinstance(value, list):
                    yield from value
                else:
                    yield value
            else:
                source = json.loads(event)
                yield {
                    "id": event_id,
                    "metadata": source["metadata"],
                    "status": status,
                    "error": error,
                    "attempts": attempts,
                    **(json.loads(result) if result else {}),
                }

    def export(self) -> dict[str, Any]:
        counts = dict(self.db.execute("SELECT status, COUNT(*) FROM events GROUP BY status"))
        report = {
            "run_fingerprint": self.run_id,
            "source_rows": self.db.execute("SELECT COUNT(*) FROM sources").fetchone()[0],
            "events": sum(counts.values()),
            **{status: counts.get(status, 0) for status in ("success", "skipped", "error", "pending", "running")},
        }
        if report["pending"] or report["running"]:
            raise ValueError("Cannot publish an incomplete run; resume pending events first")
        manifest = json.loads(self.db.execute("SELECT value FROM settings WHERE key='manifest'").fetchone()[0])
        if manifest.get("generation", {}).get("agentspark"):
            report["model_requests"] = sum(1 for _ in self._rows("success", "canonical"))
        atomic_jsonl(self.output_dir / "manifest.json", iter([manifest]))
        atomic_jsonl(self.output_dir / "dataset.jsonl", self._rows("success", "canonical"))
        atomic_jsonl(self.output_dir / "errors.jsonl", self._rows("error"))
        atomic_jsonl(self.output_dir / "skipped.jsonl", self._rows("skipped"))
        if not report["error"] and report["success"]:
            atomic_jsonl(self.rendered_path, self._rows("success", "rendered"))
            digest = hashlib.sha256()
            with self.rendered_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            report.update(output_path=str(self.rendered_path.resolve()), output_sha256=digest.hexdigest())
        # Publish the completion marker last, after every deterministic export.
        atomic_jsonl(self.output_dir / "report.json", iter([report]))
        return report
