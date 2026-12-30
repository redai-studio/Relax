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
  observer where available, e.g. CUDA), and on scheduler crash
  (``install_crash_dump_on_scheduler_class`` dumps while the exception
  unwinds inside sglang's own handler; NPU has no C-level OOM observer);
- the dump handshake survives restarts and races with teardown: a scheduler
  adopts a leftover trigger file's counter as its baseline (no false dump
  after an in-place restart) and publishes live/done markers so the route can
  hold its response until the pickles actually land.

All configuration arrives through env vars set per engine by
``SGLangEngine._init_normal`` (``RELAX_SGLANG_RECORD_MEMORY_HISTORY``,
``RELAX_SGLANG_MEMORY_SNAPSHOT_DIR``, ``RELAX_SGLANG_MEMORY_SNAPSHOT_TAG``)
and is inherited by the spawned subprocesses.
"""

from __future__ import annotations

import asyncio
import functools
import importlib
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
# The dump route holds the response until the recording schedulers confirmed
# their pickle landed (or this budget runs out), so a colocate offload or the
# teardown of a short diagnostic run cannot race the dumps off the disk.
_DUMP_CONFIRM_TIMEOUT_S = 90.0
_DUMP_CONFIRM_POLL_S = 0.5


def _default_snapshot_dir() -> str:
    return Envs.RELAX_SGLANG_MEMORY_SNAPSHOT_DIR or _DEFAULT_SNAPSHOT_DIR


def scheduler_card_selected(card_id: int) -> bool:
    """Mirror the training-side ``RELAX_PROFILE_RANKS`` filter for engine
    scheduler subprocesses, selecting by **physical card id**.

    The card id comes straight from ``run_scheduler_process``'s ``gpu_id``
    parameter — already ``base_gpu_id + pp/tp offsets`` on every sglang release
    Relax pins (v0.5.15, v0.5.21, v1.0.0) — so the filter means the same thing
    on every topology: unset/empty records every scheduler; ``0`` records only
    the scheduler on card 0 — unlike a TP-rank match, which would select one
    scheduler *per engine* whenever several engines share the node. Malformed
    values fail open (record everything) with a warning so a typo'd knob never
    silently drops the diagnostic data; the training side raises on the same
    value and stops the run first.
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
    return card_id in ranks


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
        # A trigger file left by a previous run (e.g. an engine restarted on the
        # same host:port) must not read as a fresh request: adopt whatever
        # counter it holds as the baseline so only strictly newer requests fire.
        stale = self._read_dump_request()
        self._last_counter = max(stale[0], 0) if stale is not None else 0
        self._write_recording_marker()
        self._attach_oom_observer()
        self._poller = threading.Thread(
            target=self._poll_dump_requests, name="relax-sglang-memory-snapshot", daemon=True
        )
        self._poller.start()
        logger.info("[sglang memory_snapshot] recording tag=%s dir=%s pid=%s", self._tag, self._dump_dir, os.getpid())
        return True

    def stop_recording(self) -> None:
        """Disable the history recording; safe to call twice.

        The backend is asked to stop first and ``_recording`` only drops once
        it accepted: on failure the flag stays set so the state stays honest, a
        later ``stop_recording`` can retry, and ``dump`` keeps working while
        the allocator is in fact still recording.
        """
        if not self._recording:
            return
        self._stop_event.set()
        try:
            self._device_memory._record_memory_history(enabled=None)
        except Exception:
            logger.warning("[sglang memory_snapshot] disabling recording failed", exc_info=True)
            return
        self._recording = False
        self._remove_recording_marker()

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
            self._device_memory is torch.cuda.memory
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
                if self.dump("requested", step=step):
                    self._write_dump_done_marker(counter)
                else:
                    # Disk full, read-only dir, ...: report the failure instead
                    # of letting the route answer success with no pickle on disk.
                    self._write_dump_failed_marker(counter)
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

    def _recording_marker_path(self) -> str:
        return os.path.join(self._dump_dir, f"dump_live_{self._tag}_{os.getpid()}")

    def _write_recording_marker(self) -> None:
        """Announce this scheduler so dump requests can wait for its pickle.

        The dump route (a different process) holds the response until one
        ``dump_done_<tag>_<pid>_<counter>`` file exists per live scheduler;
        this marker is the live half of that handshake. A scheduler that
        crashes before dumping leaves its marker behind — the waiter ignores
        markers whose pid is gone (see ``_live_recording_markers``).
        """
        try:
            with open(self._recording_marker_path(), "w"):
                pass
        except OSError:
            logger.warning("[sglang memory_snapshot] cannot publish recording marker", exc_info=True)

    def _remove_recording_marker(self) -> None:
        try:
            os.remove(self._recording_marker_path())
        except OSError:
            pass

    def _write_dump_done_marker(self, counter: int) -> None:
        """Confirm this scheduler consumed ``counter`` so the route can
        return."""
        try:
            with open(os.path.join(self._dump_dir, f"dump_done_{self._tag}_{os.getpid()}_{counter}"), "w"):
                pass
        except OSError:
            logger.warning("[sglang memory_snapshot] cannot publish dump confirmation", exc_info=True)

    def _write_dump_failed_marker(self, counter: int) -> None:
        """Report that this scheduler could not land its pickle, so the route's
        response tells the truth instead of a silent success."""
        try:
            with open(os.path.join(self._dump_dir, f"dump_failed_{self._tag}_{os.getpid()}_{counter}"), "w"):
                pass
        except OSError:
            logger.warning("[sglang memory_snapshot] cannot publish dump failure marker", exc_info=True)


def install_crash_dump_on_scheduler_class(recorder: SGLangMemoryHistory) -> bool:
    """Patch ``Scheduler`` so crash-path dumps run inside sglang's own handler.

    sglang's ``run_scheduler_process`` (v0.5.15, v0.5.21 and v1.0.0 alike) wraps
    ``Scheduler(...)`` and ``scheduler.run_event_loop()`` in ``try ... except
    Exception:``, logs the traceback, and signals the parent with SIGQUIT
    *without re-raising*, so the ``except BaseException`` around
    ``run_scheduler_process`` never sees scheduler crashes — model load, KV
    cache allocation, weight sync, inference-time OOM. Wrapping
    ``__init__``/``run_event_loop`` **in place on the class** puts the dump at
    the point the exception is still propagating and the process is still
    alive, which on NPU (no C-level OOM observer) is the only crash-path
    snapshot, while class-level access (replay patches reading
    ``Scheduler.<method>`` after this install) and isinstance checks keep
    working. Returns False (and leaves sglang untouched) when the class cannot
    be found — some other layout — in which case the outer handler remains the
    backstop.
    """
    # import_module (unlike `import x.y.z as m`) resolves through
    # sys.modules, so the entry stays loadable under sglang's own lazy import
    # ordering and test-time fakes alike.
    scheduler_module = importlib.import_module("sglang.srt.managers.scheduler")

    scheduler_cls = getattr(scheduler_module, "Scheduler", None)
    if scheduler_cls is None:
        logger.warning(
            "[sglang memory_snapshot] sglang Scheduler class not found; crash-path dumps stay on the outer handler"
        )
        return False
    if getattr(scheduler_cls, "_relax_crash_dump", False):
        return True  # already installed (idempotent per process)

    def _dump_on_crash() -> None:
        try:
            recorder.dump_on_error()
        except Exception:
            logger.warning("[sglang memory_snapshot] crash-path dump failed", exc_info=True)

    # Wrap in place on the class instead of replacing the module's reference
    # with a non-subclass wrapper: RELAX_REPLAY_REFERENCES' patches read
    # ``Scheduler.<method>`` as class attributes right after this install and
    # would AttributeError on a wrapper that only proxies instances, while
    # reassigning ``__init__``/``run_event_loop`` on the class itself keeps
    # every class-level access and isinstance check working.
    orig_init = scheduler_cls.__init__
    orig_run_event_loop = getattr(scheduler_cls, "run_event_loop", None)

    @functools.wraps(orig_init)
    def crash_dump_init(self, *args, **kwargs):
        try:
            orig_init(self, *args, **kwargs)
        except BaseException:
            _dump_on_crash()
            raise

    def crash_dump_run_event_loop(self, *args, **kwargs):
        try:
            return orig_run_event_loop(self, *args, **kwargs)
        except BaseException:
            _dump_on_crash()
            raise

    scheduler_cls.__init__ = crash_dump_init
    if orig_run_event_loop is not None:
        scheduler_cls.run_event_loop = crash_dump_run_event_loop
    scheduler_cls._relax_crash_dump = True
    logger.info("[sglang memory_snapshot] crash-path dumps installed on %s", scheduler_cls.__name__)
    return True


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


def _live_recording_marker_ids(dump_dir: str, tag: str) -> set[str]:
    """Return the scheduler ids (marker tail) that still record.

    A crashed-and-restarted engine leaves stale markers behind; waiting for
    those would only burn the budget. Pids are dead-checked through /proc
    (Linux); where /proc is unreadable every marker counts as alive.
    """
    prefix = f"dump_live_{tag}_"
    has_proc = os.path.isdir("/proc")
    try:
        names = os.listdir(dump_dir)
    except OSError:
        return set()
    alive: set[str] = set()
    for name in names:
        if not name.startswith(prefix):
            continue
        marker_id = name[len(prefix) :]
        try:
            pid = int(marker_id)
        except ValueError:
            alive.add(marker_id)  # unparsable marker: conservatively wait for it
            continue
        if not has_proc or os.path.exists(f"/proc/{pid}"):
            alive.add(marker_id)
    return alive


def _dump_confirmation_ids(dump_dir: str, tag: str, counter: int) -> set[str]:
    """Scheduler ids that confirmed consuming ``counter`` with a landed
    pickle."""
    return _dump_marker_ids(dump_dir, f"dump_done_{tag}_", counter)


def _dump_failure_ids(dump_dir: str, tag: str, counter: int) -> set[str]:
    """Scheduler ids that reported a failed dump for ``counter`` (disk full,
    read-only dir, ...): the route's response must not claim a silent
    success."""
    return _dump_marker_ids(dump_dir, f"dump_failed_{tag}_", counter)


def _dump_marker_ids(dump_dir: str, prefix: str, counter: int) -> set[str]:
    suffix = f"_{counter}"
    try:
        names = os.listdir(dump_dir)
    except OSError:
        return set()
    return {name[len(prefix) : -len(suffix)] for name in names if name.startswith(prefix) and name.endswith(suffix)}


async def _await_scheduler_dumps(counter: int) -> int:
    """Wait, bounded by ``_DUMP_CONFIRM_TIMEOUT_S``, for the dumps to land.

    The rollout driver offloads or tears the engines down as soon as this
    response returns (colocate offload, ``--debug-rollout-only``), which races
    the scheduler poll interval and the pickle write itself. Hold the response
    until every still-recording scheduler confirmed the dump — or the budget
    runs out; a diagnostic must never hang the control plane. Returns the
    number of schedulers that reported a failed dump for this counter.

    The wait is on **id sets**, not counts: each scheduler deletes its live
    marker as soon as it stops recording, right after confirming, so with
    N >= 2 schedulers a count comparison would see confirmations catch up
    with the shrinking live set and return once the first half is done —
    while the slower half is still writing its pickle. A ``dump_failed``
    marker counts as a final answer too: it is written *before*
    ``stop_recording()`` removes the live marker (and the marker survives
    when stopping itself fails), so subtracting it keeps the wait from
    burning the whole budget on a scheduler that already gave its answer.
    """
    tag = Envs.RELAX_SGLANG_MEMORY_SNAPSHOT_TAG
    if not tag:
        return 0
    dump_dir = _default_snapshot_dir()
    deadline = time.monotonic() + _DUMP_CONFIRM_TIMEOUT_S
    while True:
        answered = _dump_confirmation_ids(dump_dir, tag, counter) | _dump_failure_ids(dump_dir, tag, counter)
        unconfirmed = _live_recording_marker_ids(dump_dir, tag) - answered
        if not unconfirmed:
            return len(_dump_failure_ids(dump_dir, tag, counter))
        if time.monotonic() >= deadline:
            logger.warning(
                "[sglang memory_snapshot] %s scheduler dump(s) not confirmed within %ss (counter=%s); returning anyway",
                len(unconfirmed),
                _DUMP_CONFIRM_TIMEOUT_S,
                counter,
            )
            return len(_dump_failure_ids(dump_dir, tag, counter))
        await asyncio.sleep(_DUMP_CONFIRM_POLL_S)


def _require_admin_optional_auth(handler):
    """Carry sglang's ADMIN_OPTIONAL marker on the dump route.

    sglang attaches the same level to ``/start_profile`` in every release Relax
    pins (NPU v0.5.15, ROCm v0.5.21, CUDA v1.0.0), and leaving the route at
    NORMAL lets any reachable client trigger a large snapshot dump and stop
    recording, while ``--sglang-api-key`` setups would 401 the driver's
    unauthenticated POST. Two generations of the middleware: <=0.5.x reads a
    ``@auth_level(AuthLevel.ADMIN_OPTIONAL)`` decorator off the endpoint,
    v1.0.0 resolves levels from the static ``AUTH_LEVELS`` registry instead, so
    inject there. Releases without either hook keep the route open, as sglang
    itself was then.
    """
    try:
        from sglang.srt.utils.auth import AuthLevel, auth_level  # sglang <= 0.5.x
    except ImportError:
        try:
            from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel  # sglang v1.x
        except ImportError:
            return handler
        AUTH_LEVELS[_DUMP_ROUTE_PATH] = AuthLevel.ADMIN_OPTIONAL
        return handler
    return auth_level(AuthLevel.ADMIN_OPTIONAL)(handler)


def install_dump_memory_snapshot_route() -> bool:
    """Expose ``POST /relax_dump_memory_snapshot`` on SGLang's FastAPI app.

    Runs in the spawned SGLang HTTP server process before ``launch_server``
    starts uvicorn. FastAPI accepts routes added after app creation, so no
    SGLang patch is needed. Note the route lives in this process only: with
    ``--sglang-tokenizer-worker-num > 1`` SGLang re-imports the app in worker
    subprocesses and the dynamic route is not among them — recording is limited
    to ``tokenizer_worker_num == 1`` until sglang offers a hook there.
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

    @_require_admin_optional_auth
    async def relax_dump_memory_snapshot(rollout_id: int = -1):
        counter = write_dump_request(rollout_id if rollout_id >= 0 else None)
        failures = 0
        if counter is not None:
            failures = await _await_scheduler_dumps(counter)
        # A scheduler that cannot land its pickle (disk full, read-only dir)
        # reports a dump_failed marker: say so instead of a silent success.
        return {"success": counter is not None and failures == 0, "dump_request": counter, "failed": failures}

    add_api_route(_DUMP_ROUTE_PATH, relax_dump_memory_snapshot, methods=["POST"])
    logger.info("[sglang memory_snapshot] installed POST %s", _DUMP_ROUTE_PATH)
    return True
