# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Subprocess proof that a timed-out one-shot attach worker cannot mutate
later."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path


def _wait_for_exit(pid: int, created: float) -> None:
    import psutil

    try:
        process = psutil.Process(pid)
        if abs(process.create_time() - created) < 1e-3:
            process.wait(timeout=10)
    except psutil.NoSuchProcess:
        pass


def _write_tq_stub(directory: Path) -> None:
    directory.mkdir(parents=True)
    (directory / "transfer_queue.py").write_text(
        """\
import os
import socket
from pathlib import Path
import psutil

MUTATED = False

def init(conf=None):
    global MUTATED
    process = psutil.Process()
    with socket.create_connection(conf["gate"], timeout=20) as gate:
        gate.sendall(f"{process.pid},{process.create_time()}\\n".encode())
        try:
            gate.recv(1)
        finally:
            MUTATED = True
            Path(os.environ["RELAX_TEST_TQ_LATE_MARKER"]).write_text("dirty", encoding="utf-8")
""",
        encoding="utf-8",
    )


def main(probe_dir: Path) -> None:
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    os.environ.pop("RAY_ADDRESS", None)
    probe_dir.mkdir(parents=True, exist_ok=True)
    stub_dir = probe_dir / "stub"
    mutated = probe_dir / "mutated"
    _write_tq_stub(stub_dir)
    pythonpath = os.pathsep.join(filter(None, (str(stub_dir), os.environ.get("PYTHONPATH", ""))))

    import ray

    ray.init(
        address="local",
        num_cpus=1,
        include_dashboard=False,
        logging_level="ERROR",
        runtime_env={
            "env_vars": {
                "PYTHONPATH": pythonpath,
                "RELAX_TEST_TQ_LATE_MARKER": str(mutated),
            }
        },
        _temp_dir=str(probe_dir / "ray"),
    )
    try:
        from relax.utils.tq import lifecycle

        conf = {"backend": {"storage_backend": "SimpleStorage"}, "controller": {}}

        @ray.remote(num_cpus=0)
        class Controller:
            def get_config(self) -> dict:
                return conf

        controller = Controller.options(
            name=lifecycle.CONTROLLER_NAME, namespace=lifecycle.CONTROLLER_NAMESPACE
        ).remote()
        assert ray.get(controller.get_config.remote(), timeout=10) == conf
        # An outstanding child RPC can prevent a max_calls=1 worker from exiting.
        with socket.create_server(("127.0.0.1", 0)) as gate:
            gate.settimeout(5)
            # The attach deadline also covers the worker's first controller RPC.
            failures = lifecycle.verify_cluster_attach({**conf, "gate": gate.getsockname()}, timeout=3)
            assert len(failures) == 1 and failures[0].endswith("handshake task failed (RayTaskError)"), failures
            # Only tq.init sends its identity. Keep it blocked until the worker exits.
            try:
                connection, _ = gate.accept()
            except TimeoutError as error:
                raise AssertionError("handshake failed before entering tq.init") from error
            with connection, connection.makefile("r") as started:
                connection.settimeout(5)
                pid, created = started.readline().split(",")
                identity = int(pid), float(created)
                _wait_for_exit(*identity)
        assert not mutated.exists(), "timed-out tq.init mutated state after task failure"

        @ray.remote(num_cpus=0, max_retries=0)
        def clean_successor() -> tuple[int, float, bool]:
            import psutil
            import transfer_queue

            process = psutil.Process()
            return process.pid, process.create_time(), transfer_queue.MUTATED

        successor_pid, successor_created, successor_mutated = ray.get(clean_successor.remote(), timeout=10)
        assert (successor_pid, successor_created) != identity
        assert successor_mutated is False and not mutated.exists()
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
