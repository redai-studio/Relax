# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""V4.1 inference hooks without importing the Megatron model registry.

Keep this package outside relax.models: its eager bridge registrations load the
training FlashMLA extension before SGLang's, changing native dispatch.
"""

import os


def configure_policy_environment(server_args: dict) -> None:
    """Select vision route capture before SGLang discovers the external
    model."""
    os.environ["RELAX_DSV41_CAPTURE_VISION_ROUTES"] = "1" if server_args.get("enable_return_routed_experts") else "0"
