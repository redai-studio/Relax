# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Subprocess supervisor for the `specforge` CLI and the DSpark-V4 export
scripts vendored under `vendor/`.

Needs no SpecForge checkout: `specforge train/export` come from the installed
`specforge` package's console script, and the two scripts pip cannot ship
(SpecForge excludes `scripts*` from its wheel) live in `vendor/`.

Process-group tracking / signal-escalation pattern follows
`relax/agentic/runner/ipc.py` (`_spawn_daemon_process`, `_process_group_alive`,
`_kill_process_group`): `start_new_session=True` + tracked pgid + SIGTERM then
SIGKILL escalation, never `pkill`. Unlike `ipc.py` this runner is synchronous
and lives inside the workflow's own process (no separate daemon/IPC socket) —
`SpecForgeWorkflow.run()` blocks on `train()`, it does not need to hand
control back while training runs.
"""

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

# SpecForge's supervisor grants its separate torchrun session 30 seconds before
# escalation. Let that cleanup finish before killing the supervisor itself.
_TERMINATION_WAIT_TIMEOUT_S = 40.0

# torchrun/torchelastic variables that must NOT reach the `specforge` CLI.
# SpecForge decides whether it is *already inside* a process group by looking at
# these (`launch_plan.py:_distributed_state`), and launches its own torchrun from
# `deployment.trainer.*` when they are absent. Under Ray, `scripts/entrypoint/
# ray-job.sh` exports MASTER_ADDR into the runtime env, so the launcher actor
# hands the child a *partial* set — which SpecForge rejects outright
# ("distributed environment is incomplete; present=['MASTER_ADDR']"). A complete
# inherited set would be worse: SpecForge would take this process for a trainer
# rank. Neither is true here, so strip the whole group.
_TORCHRUN_ENV_VARS = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
)

_VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
_INIT_DRAFT_SCRIPT = os.path.join(_VENDOR_DIR, "init_dspark_v4_from_target.py")
_BUNDLE_SCRIPT = os.path.join(_VENDOR_DIR, "bundle_dspark_v4_official.py")


@dataclass
class ProcessRecord:
    """Audit record for a single launched subprocess (design doc §8.2).

    Holds the live `Popen` handle (not just pid/pgid) so `stop()` can use
    `proc.poll()` to detect actual exit status — checking `os.killpg(pgid, 0)`
    alone cannot distinguish a live process from an unreaped zombie (signal 0
    succeeds against zombies too), which would make `stop()`'s wait loop spin
    for the full termination timeout on every already-exited child.
    """

    argv: List[str]
    proc: subprocess.Popen
    pgid: Optional[int]
    log_path: str
    started_at: float
    exit_code: Optional[int] = None
    exited_at: Optional[float] = None

    @property
    def pid(self) -> int:
        return self.proc.pid


class SpecForgeRunner:
    """Launches `specforge` CLI subcommands and the vendored DSpark-V4 scripts.

    Tracks every launched process group so `stop()` only ever signals processes
    it started itself — never a global `pkill`.
    """

    def __init__(self, log_dir: str, log_suffix: str = ""):
        self.log_dir = log_dir
        # Multi-node offline runs share one control dir on the cluster
        # filesystem, so every node would otherwise append to the same
        # `train-default.log`. Interleaved output from N nodes is unreadable
        # and makes per-rank failures impossible to attribute.
        self.log_suffix = log_suffix
        self._records: List[ProcessRecord] = []
        self._launch_lock = threading.RLock()
        self._stopped = False

    def _run(self, argv: List[str], *, log_name: str, cwd: Optional[str] = None) -> ProcessRecord:
        """Launch argv as its own process group and block until it exits."""
        # Created lazily (not in __init__) so constructing a Runner has no
        # filesystem side effects before it actually launches something —
        # callers like SpecForgeWorkflow.prepare() can reject incompatible
        # draft configuration before creating any subprocess log directories.
        os.makedirs(self.log_dir, exist_ok=True)
        log_path = os.path.join(self.log_dir, f"{log_name}{self.log_suffix}.log")

        env = {k: v for k, v in os.environ.items() if k not in _TORCHRUN_ENV_VARS}

        started_at = time.time()
        with open(log_path, "a") as log_fh:
            logger.info(f"Launching: {' '.join(argv)} (log: {log_path})")
            with self._launch_lock:
                if self._stopped:
                    raise RuntimeError("SpecForge runner has been stopped")
                proc = subprocess.Popen(
                    argv,
                    env=env,
                    # No cwd of our own to impose: every path handed to the CLI is
                    # absolute, and the vendored scripts resolve their own
                    # locations from `__file__`. (This used to be the SpecForge
                    # checkout, which no longer has to exist.)
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    pgid = os.getpgid(proc.pid)
                except ProcessLookupError:
                    pgid = None
                record = ProcessRecord(argv=argv, proc=proc, pgid=pgid, log_path=log_path, started_at=started_at)
                self._records.append(record)

            exit_code = proc.wait()
            record.exit_code = exit_code
            record.exited_at = time.time()

        if exit_code != 0:
            raise SpecForgeProcessError(argv=argv, exit_code=exit_code, log_path=log_path)
        return record

    def plan(self, config_path: str) -> ProcessRecord:
        """`specforge train -c <config> --plan` — side-effect-free dry-run."""
        return self._run(["specforge", "train", "-c", config_path, "--plan"], log_name="plan")

    def train(self, config_path: str, role: Optional[str] = None, node_rank: Optional[int] = None) -> ProcessRecord:
        """`specforge train -c <config> [--role ...] [--node-rank ...]`.

        `role` must be left unset for colocated (offline) runs: SpecForge
        rejects `--role producer/consumer/both` outside disaggregated mode ("--
        role producer/consumer/both requires disaggregated mode"), and its
        config validator already fills in the only legal value, "all".

        `node_rank` is required by SpecForge on every node of a multi-node
        launch ("multi-node training requires --node-rank on each trainer
        node", `specforge/launch_plan.py:599`); it selects the non-standalone
        torchrun branch that emits `--nnodes/--node_rank/--master_addr`.
        """
        argv = ["specforge", "train", "-c", config_path]
        if role is not None:
            argv += ["--role", role]
        if node_rank is not None:
            argv += ["--node-rank", str(node_rank)]
        return self._run(argv, log_name=f"train-{role or 'default'}")

    def init_draft(
        self,
        output_dir: str,
        target_snapshot: str,
        draft_config: str,
        from_official: bool = False,
        main_proj_init: str = "identity-last",
        seed: int = 42,
    ) -> ProcessRecord:
        """`vendor/init_dspark_v4_from_target.py` — build the warm-start dir.

        Produces an HF-style directory (`config.json` + `model.safetensors`)
        that SpecForge consumes as `model.draft_checkpoint_path`. Without this
        step the draft starts from random weights, which is *not* what
        `draft.init: from_target` promises.

        Run under `sys.executable` rather than a bare `python`: the script
        imports `specforge.modeling.auto`, so it has to be the interpreter this
        workflow runs on, which is the one with the package installed.
        """
        argv = [
            sys.executable,
            _INIT_DRAFT_SCRIPT,
            "--output-dir",
            output_dir,
            "--target-snapshot",
            target_snapshot,
            "--draft-config",
            draft_config,
            "--main-proj-init",
            main_proj_init,
            "--seed",
            str(seed),
        ]
        if from_official:
            argv.append("--from-official")
        return self._run(argv, log_name="init-draft")

    def export_to_hf(self, checkpoint: str, draft_config: str, output_dir: str) -> ProcessRecord:
        """`specforge export --to hf`.

        No `normalize_dflash_export.py` step — it rejects
        `projector_type="dspark_v4"` (only accepts dflash/domino/dspark); the
        native-architecture export goes straight from `--to hf` to
        `vendor/bundle_dspark_v4_official.py`.
        """
        return self._run(
            [
                "specforge",
                "export",
                "--to",
                "hf",
                "--checkpoint",
                checkpoint,
                "--draft-config",
                draft_config,
                "--output-dir",
                output_dir,
            ],
            log_name="export-to-hf",
        )

    def bundle_official(self, hf_export_dir: str, output_dir: str, official_snapshot: str) -> ProcessRecord:
        """`vendor/bundle_dspark_v4_official.py` — merges the HF export into a
        full official-Target-shaped serving directory.

        `official_snapshot` is the target model directory. The workflow checks
        architecture compatibility before calling this; neither this command
        nor the workflow verifies `target.snapshot_hash`. The standalone
        provenance helpers in `manifest.py` are not part of this call chain.
        """
        return self._run(
            [
                sys.executable,
                _BUNDLE_SCRIPT,
                "--draft",
                hf_export_dir,
                "--output-dir",
                output_dir,
                "--official-snapshot",
                official_snapshot,
            ],
            log_name="bundle-official",
        )

    def stop(self) -> None:
        """Best-effort, idempotent: SIGTERM every tracked still-running process
        group, escalate to SIGKILL after a timeout. Only ever touches process
        groups this runner itself launched.

        Uses `proc.poll()` (not just `os.killpg(pgid, 0)`) to decide whether a
        record is still running — a signal-0 existence check alone cannot tell
        a live process apart from an unreaped zombie, so it would never observe
        termination for a child nothing else calls `wait()` on.
        """
        with self._launch_lock:
            self._stopped = True
            alive = [r for r in self._records if r.proc.poll() is None]
        for record in alive:
            _kill_process_group(record.pgid, signal.SIGTERM)

        deadline = time.monotonic() + _TERMINATION_WAIT_TIMEOUT_S
        for record in alive:
            while record.proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
            if record.proc.poll() is None:
                logger.warning(f"pgid={record.pgid} did not exit after SIGTERM, sending SIGKILL")
                _kill_process_group(record.pgid, signal.SIGKILL)
                record.proc.wait()
            if record.exit_code is None:
                record.exit_code = record.proc.returncode
                record.exited_at = time.time()


class SpecForgeProcessError(RuntimeError):
    def __init__(self, argv: List[str], exit_code: int, log_path: str):
        super().__init__(f"Command exited with code {exit_code} (log: {log_path}): {' '.join(argv)}")
        self.argv = argv
        self.exit_code = exit_code
        self.log_path = log_path


def _kill_process_group(pgid: Optional[int], signal_value: int) -> bool:
    if pgid is None:
        return False
    try:
        os.killpg(pgid, signal_value)
        return True
    except ProcessLookupError:
        return False
