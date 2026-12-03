# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fixed-weight target pool for standalone or driver-managed regeneration."""

import threading

from relax.backends.specforge.data.regen.config import GenerationConfig
from relax.backends.specforge.data.regen.managed import ServerConfig
from relax.backends.specforge.target_pool import TargetEnginePool


class RegenManager(TargetEnginePool):
    def __init__(
        self, generation: GenerationConfig, config: ServerConfig, concurrency: int, cancel: threading.Event
    ) -> None:
        super().__init__(
            generation.target_model_path,
            generation.seed,
            config,
            concurrency,
            cancel,
            overrides={
                "context_length": generation.max_length,
                "moe_runner_backend": config.moe_runner_backend
                or ("marlin" if generation.profile == "deepseek-v4-dspark" else "auto"),
            },
        )
