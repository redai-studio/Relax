# Copyright (c) 2026 Relax Authors. All Rights Reserved.

MODEL_TYPES = ("muse_glimmer", "muse_glimmer_text")
# Remote rollout engines need Bridge weight conversion (convert_to_hf does not support MuseGlimmerConfig).
REQUIRES_BRIDGE_WEIGHT_SYNC = True
FLOPS_ESTIMATOR = ("muse_glimmer", "flops")
SGLANG_LAUNCH_ADAPTER = "relax.backends.sglang.muse_glimmer"
