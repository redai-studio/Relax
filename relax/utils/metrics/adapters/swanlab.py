# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from typing import Any


class _SwanLabAdapter:
    """Own a single SwanLab run inside the metrics service."""

    def __init__(self, config: Namespace) -> None:
        import swanlab

        mode = getattr(config, "swanlab_mode", None) or "offline"
        # The SDK installs a SIGINT handler on the main thread. It cannot
        # restore that handler when MetricsService drains runs in a worker.
        with ThreadPoolExecutor(max_workers=1) as pool:
            self._run = pool.submit(
                swanlab.init,
                project=getattr(config, "swanlab_project", None),
                name=getattr(config, "swanlab_experiment_name", None),
                mode="online" if mode == "cloud" else mode,
                log_dir=getattr(config, "swanlab_dir", None),
            ).result()

    def log(self, data: dict[str, Any], step: int) -> None:
        self._run.log(data=data, step=step)

    def finish(self) -> None:
        self._run.finish()
