# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Inference-side (SGLang engine) allocator memory history capture.

Mirrors the training-side ``MemorySnapshotRecorder``
(relax/utils/profile_utils.py) for the SGLang engine processes. The training
recorder only sees the training actor process, so rollout-time memory (model
load, KV cache, CUDA graphs, weight sync) is invisible to it; this module
runs inside the engine process tree instead:

- every **scheduler subprocess** (where the model and KV cache live) records
  ``torch.<device>.memory._record_memory_history`` from its own process view;
- the **HTTP server process** exposes ``POST /relax_dump_memory_snapshot`` so
  the rollout driver can request dumps across nodes (installed in
  ``_launch_server_with_patches``); the route writes a counter file next to
  the snapshots and the scheduler pollers pick it up — the router is the only
  channel guaranteed to reach engines on every node;
- dumps land: on request (one-shot, then recording stops, matching the
  training side's ``--memory-snapshot-num-steps`` dump), on OOM (backend
  observer where available, e.g. CUDA), and on scheduler crash (the entry
  wrapper dumps while the exception unwinds; NPU has no C-level OOM observer).

All configuration arrives through env vars set per engine by
``SGLangEngine._init_normal`` (``RELAX_SGLANG_RECORD_MEMORY_HISTORY``,
``RELAX_SGLANG_MEMORY_SNAPSHOT_DIR``, ``RELAX_SGLANG_MEMORY_SNAPSHOT_TAG``)
and is inherited by the spawned subprocesses.
"""

from __future__ import annotations

import os
import threading
import time

import torch

from relax.utils.device import get_torch_device_module
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_DUMP_ROUTE_PATH = "/relax_dump_memory_snapshot"
_MAX_HISTORY_ENTRIES = 1000000
_POLL_INTERVAL_S = 1.0
_DEFAULT_SNAPSHOT_DIR = os.path.join("traces", "memory_snapshot")


def _default_snapshot_dir() -> str:
    return Envs.RELAX_SGLANG_MEMORY_SNAPSHOT_DIR or _DEFAULT_SNAPSHOT_DIR


def scheduler_rank_selected(tp_rank: int) -> bool:
    """Mirror the training-side ``RELAX_PROFILE_RANKS`` filter for engine
    scheduler subprocesses, selecting by **physical card id**.

    A scheduler runs on card ``RELAX_SGLANG_BASE_GPU_ID + tp_rank`` (set per
    engine by ``SGLangEngine._set_memory_history_env``), so the filter means
    the same thing on every configuration: unset/empty records every scheduler;
    ``0`` records only the scheduler on card 0 — unlike a TP-rank match, which
    would select one scheduler *per engine* whenever several engines share the
    node. Malformed values fail open (record everything) with a warning so a
    typo'd knob never silently drops the diagnostic data; the training side
    raises on the same value and stops the run first.
    """
    selected = Envs.RELAX_PROFILE_RANKS
    if not selected:
        return True
    try:
        ranks = {int(value.strip()) for value in selected.split(",") if value.strip()}
    except ValueError:
        logger.warning("[sglang memory_snapshot] invalid RELAX_PROFILE_RANKS=%r; recording all schedulers", selected)
        return True
    if not ranks:
        return True
    base = Envs.RELAX_SGLANG_BASE_GPU_ID
    gpu_id = (base if base is not None else 0) + tp_rank
    return gpu_id in ranks


class SGLangMemoryHistory:
    """Allocator history recorder running inside one SGLang scheduler
    subprocess.

    ``_record_memory_history`` is process-local, so each scheduler (TP rank)
    records and dumps independently; dump files carry the engine tag plus the
    scheduler pid to stay attributable.
    """

    def __init__(self, dump_dir: str, tag: str, poll_interval_s: float = _POLL_INTERVAL_S) -> None:
        self._dump_dir = dump_dir
        self._tag = tag
        self._poll_interval_s = poll_interval_s
        self._device_memory = None
        self._recording = False
        self._last_counter = 0
        self._stop_event = threading.Event()
        self._poller: threading.Thread | None = None

    @classmethod
    def from_env(cls) -> SGLangMemoryHistory:
        return cls(
            dump_dir=_default_snapshot_dir(),
            tag=Envs.RELAX_SGLANG_MEMORY_SNAPSHOT_TAG or "sglang",
        )

    @property
    def recording(self) -> bool:
        return self._recording

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """Start recording this process's allocator history.

        Returns False (without raising) on backends without the memory history
        APIs so the scheduler still comes up.
        """
        device_memory = getattr(get_torch_device_module(), "memory", None)
        if device_memory is None or not hasattr(device_memory, "_record_memory_history"):
            logger.warning("[sglang memory_snapshot] backend lacks memory history APIs; skipping recording")
            return False
        self._device_memory = device_memory
        os.makedirs(self._dump_dir, exist_ok=True)
        device_memory._record_memory_history(max_entries=_MAX_HISTORY_ENTRIES, stacks="all")
        self._recording = True
        self._attach_oom_observer()
        self._poller = threading.Thread(
            target=self._poll_dump_requests, name="relax-sglang-memory-snapshot", daemon=True
        )
        self._poller.start()
        logger.info("[sglang memory_snapshot] recording tag=%s dir=%s pid=%s", self._tag, self._dump_dir, os.getpid())
        return True

    def stop_recording(self) -> None:
        """Disable the history recording; safe to call twice."""
        if not self._recording:
            return
        self._recording = False
        self._stop_event.set()
        try:
            self._device_memory._record_memory_history(enabled=None)
        except Exception:
            logger.warning("[sglang memory_snapshot] disabling recording failed", exc_info=True)

    def dump(self, reason: str, step: int | None = None) -> str:
        """Dump the accumulated history to the snapshot dir; no-op when idle.

        ``step`` names the rollout step the dump belongs to so training and
        inference dumps of one step group together on disk. Never raises: a
        failed diagnostic dump must not take the scheduler down.
        """
        if not self._recording or self._device_memory is None:
            return ""
        step_tag = f"step{step}_" if step is not None else ""
        path = os.path.join(
            self._dump_dir,
            f"memory_snapshot_{step_tag}time{time.time()}_sglang_{self._tag}_pid{os.getpid()}_{reason}.pickle",
        )
        try:
            self._device_memory._dump_snapshot(path)
        except Exception:
            logger.warning("[sglang memory_snapshot] dump failed (reason=%s)", reason, exc_info=True)
            return ""
        logger.info("[sglang memory_snapshot] dumped %s", path)
        return path

    def dump_on_error(self) -> None:
        """Best-effort dump while a scheduler failure is still unwinding.

        NPU has no C-level OOM observer, so this is the only chance to land the
        history on backends without one.
        """
        self.dump("on_error")
        self.stop_recording()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _attach_oom_observer(self) -> None:
        def oom_observer(device, alloc, device_alloc, device_free):
            logger.info(
                "[sglang memory_snapshot] OOM observed (device=%s alloc=%s device_alloc=%s device_free=%s); "
                "dumping snapshot",
                device,
                alloc,
                device_alloc,
                device_free,
            )
            self.dump("oom")

        # The attach call initializes the CUDA runtime and raises on hosts without a usable
        # CUDA device (CPU CI, CPU-only nodes running a CUDA-built torch), and the observer
        # only serves the CUDA allocator in the first place: attach only when the active
        # device backend really is torch.cuda and CUDA is usable. NPU has no C-level OOM
        # observer either way (crash-path dumps are its only backstop).
        if (
            self._device_memory is getattr(torch.cuda, "memory", None)
            and torch.cuda.is_available()
            and hasattr(torch._C, "_cuda_attach_out_of_memory_observer")
        ):
            torch._C._cuda_attach_out_of_memory_observer(oom_observer)

    def _poll_dump_requests(self) -> None:
        while not self._stop_event.is_set():
            parsed = self._read_dump_request()
            if parsed is not None and parsed[0] > self._last_counter:
                counter, step = parsed
                self._last_counter = counter
                logger.info("[sglang memory_snapshot] dump requested (counter=%s step=%s)", counter, step)
                self.dump("requested", step=step)
                self.stop_recording()
                return
            self._stop_event.wait(self._poll_interval_s)

    def _read_dump_request(self) -> tuple[int, int | None] | None:
        """Parse ``<counter>[:<rollout_id>]`` from the trigger file."""
        try:
            with open(self._dump_request_path()) as request:
                counter_text, _, step_text = request.read().strip().partition(":")
                step = int(step_text) if step_text else None
                return int(counter_text), step
        except (OSError, ValueError):
            return None

    def _dump_request_path(self) -> str:
        return os.path.join(self._dump_dir, f"dump_request_{self._tag}")


# Last counter handed out by write_dump_request; guards against coarse clocks
# (e.g. Windows time.time_ns resolution) handing out a repeated value, which
# pollers would treat as "no new request".
_last_dump_counter = 0


def write_dump_request(rollout_id: int | None = None) -> int | None:
    """Record a dump request for this engine's scheduler pollers.

    Runs in the SGLang HTTP server process (the route handler). The counter
    file is engine-scoped (unique tag) and written atomically so concurrent
    pollers either see the old or the new value, never a partial write. The
    optional rollout id rides along so schedulers can name their dump files
    with the step the dump belongs to.
    """
    global _last_dump_counter

    dump_dir = _default_snapshot_dir()
    tag = Envs.RELAX_SGLANG_MEMORY_SNAPSHOT_TAG
    if not tag:
        logger.warning("[sglang memory_snapshot] dump requested but RELAX_SGLANG_MEMORY_SNAPSHOT_TAG is unset")
        return None
    os.makedirs(dump_dir, exist_ok=True)
    _last_dump_counter = max(time.time_ns(), _last_dump_counter + 1)
    counter = _last_dump_counter
    request = str(counter) if rollout_id is None else f"{counter}:{rollout_id}"
    path = os.path.join(dump_dir, f"dump_request_{tag}")
    partial = f"{path}.tmp"
    with open(partial, "w") as handle:
        handle.write(request)
    os.replace(partial, path)
    return counter


def install_dump_memory_snapshot_route() -> bool:
    """Expose ``POST /relax_dump_memory_snapshot`` on SGLang's FastAPI app.

    Runs in the spawned SGLang HTTP server process before ``launch_server``
    starts uvicorn. FastAPI accepts routes added after app creation, so no
    SGLang patch is needed.
    """
    try:
        from sglang.srt.entrypoints.http_server import app as sglang_app
    except ImportError:
        logger.warning("[sglang memory_snapshot] sglang http_server unavailable; dump route not installed")
        return False

    add_api_route = getattr(sglang_app, "add_api_route", None)
    if add_api_route is None:
        logger.warning("[sglang memory_snapshot] sglang http_server exposes no FastAPI app; dump route not installed")
        return False
    if any(getattr(route, "path", None) == _DUMP_ROUTE_PATH for route in getattr(sglang_app, "routes", [])):
        return True

    async def relax_dump_memory_snapshot(rollout_id: int = -1):
        counter = write_dump_request(rollout_id if rollout_id >= 0 else None)
        return {"success": counter is not None, "dump_request": counter}

    add_api_route(_DUMP_ROUTE_PATH, relax_dump_memory_snapshot, methods=["POST"])
    logger.info("[sglang memory_snapshot] installed POST %s", _DUMP_ROUTE_PATH)
    return True
