# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""HY4 policy engines must restore frozen weights from the base checkpoint."""

POLICY_ENV_VARS = ()
MODEL_CONFIG_FIELDS = ()


def configure_policy(args, kwargs: dict) -> None:
    if kwargs.get("load_format") == "dummy":
        raise ValueError("HY4 cannot use dummy loading: frozen Engram and vision weights are not weight-synced.")
    if kwargs.get("enable_memory_saver") and not kwargs.get("enable_weights_cpu_backup"):
        raise ValueError("HY4 offload requires --sglang-enable-weights-cpu-backup to preserve frozen weights.")
