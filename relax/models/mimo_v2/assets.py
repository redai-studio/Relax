# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.utils.data import assistant_eos


MODEL_TYPES = ("mimo_v2",)
# Remote rollout engines also need Bridge's layer-specific QKV conversion.
REQUIRES_BRIDGE_WEIGHT_SYNC = True
FLOPS_ESTIMATOR = ("mimo_v2", "flops")
AGENTIC_CHAT_TEMPLATE = assistant_eos
