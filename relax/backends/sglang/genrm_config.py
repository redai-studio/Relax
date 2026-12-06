# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM instance settings used by the Ray manager and SGLang worker."""

import re
from typing import Any


def genrm_inherits_rollout_config(engine_config: dict[str, Any]) -> bool:
    """Preserve policy settings unless the judge explicitly requests
    isolation."""
    inherit = engine_config.get("inherit_rollout_config", True)
    if not isinstance(inherit, bool):
        raise ValueError("GenRM engine_config.inherit_rollout_config must be a boolean.")
    return inherit


def genrm_engine_env_vars(engine_config: dict[str, Any]) -> dict[str, str]:
    """Return the environment overrides for one GenRM worker."""
    env_vars = engine_config.get("env_vars", {})
    if not isinstance(env_vars, dict):
        raise ValueError("GenRM engine_config.env_vars must be an object of string values.")
    for name, value in env_vars.items():
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            raise ValueError("GenRM engine_config.env_vars contains an invalid environment variable name.")
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError(f"GenRM engine_config.env_vars[{name!r}] must be a string without NUL bytes.")
    return dict(env_vars)
