# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Rotate opt-in Mooncake namespaces while DCS holds generation paused."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from copy import deepcopy
from typing import Any

import requests


def load_hicache_admin_key() -> str:
    filename = os.environ.get("RELAX_HICACHE_ADMIN_KEY_FILE")
    if not filename:
        raise ValueError("Set RELAX_HICACHE_ADMIN_KEY_FILE for versioned HiCache")
    with open(filename) as stream:
        if stat.S_IMODE(os.fstat(stream.fileno()).st_mode) & 0o077:
            raise ValueError("HiCache admin key file must be private to its owner")
        key = stream.read().strip()
    if not key:
        raise ValueError("HiCache admin key file is empty")
    return key


class HiCacheWeightNamespace:
    def __init__(self, base_url: str, *, admin_api_key: str, timeout: float = 30.0):
        if not admin_api_key:
            raise ValueError("Versioned HiCache requires an admin API key")
        self.base_url = base_url
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {admin_api_key}"}
        self._base_config: dict[str, Any] | None = None
        self._dp_size: int | None = None
        self._current_version: str | None = None
        self._deadline = 0.0

    def _remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Mooncake namespace preparation timed out")
        return remaining

    def _info(self) -> dict[str, Any]:
        response = requests.get(f"{self.base_url}/server_info", headers=self._headers, timeout=self._remaining())
        response.raise_for_status()
        return response.json()

    def _states(self, info: dict[str, Any]) -> list[dict[str, Any]]:
        states = info.get("internal_states")
        if (
            int(info.get("dp_size", 1)) != self._dp_size
            or not isinstance(states, list)
            or len(states) != self._dp_size
        ):
            raise RuntimeError("Cannot verify every HiCache Attention-DP worker")
        if any(not isinstance(state, dict) for state in states):
            raise RuntimeError("Invalid HiCache worker state")
        return states

    @staticmethod
    def _extra(value: Any) -> dict[str, Any]:
        result = json.loads(value) if isinstance(value, str) else deepcopy(value)
        if not isinstance(result, dict):
            raise ValueError("Versioned HiCache requires an explicit JSON object")
        return result

    def _matches(self, states: list[dict[str, Any]], config: dict[str, Any]) -> bool:
        return all(
            state.get("hicache_storage_backend") == "mooncake"
            and self._extra(state.get("hicache_storage_backend_extra_config")) == config
            for state in states
        )

    def _detached(self, states: list[dict[str, Any]]) -> bool:
        return all(state.get("hicache_storage_backend") is None for state in states)

    def prepare(self, weight_version: str) -> dict[str, Any]:
        self._deadline = time.monotonic() + self.timeout
        if (
            not isinstance(weight_version, str)
            or not weight_version.isdecimal()
            or int(weight_version) < 1
            or str(int(weight_version)) != weight_version
        ):
            raise ValueError("Versioned HiCache requires a canonical positive DCS weight version")
        info = self._info()
        if self._base_config is None:
            self._dp_size = int(info.get("dp_size", 1))
            states = self._states(info)
            if not all(state.get("hicache_storage_backend") == "mooncake" for state in states):
                raise RuntimeError("Versioned HiCache requires Mooncake on every Attention-DP worker")
            configs = [self._extra(state.get("hicache_storage_backend_extra_config")) for state in states]
            if any(config != configs[0] for config in configs):
                raise RuntimeError("HiCache workers disagree on the storage configuration")
            config = configs[0]
            if config.get("relax_weight_versioned_cache") is not True:
                raise ValueError("Mooncake weight-version isolation was not enabled")
            base_tag = config.get("relax_base_backend_tag", config.get("extra_backend_tag"))
            if not isinstance(base_tag, str) or not base_tag:
                raise ValueError("A run-specific extra_backend_tag is required")
            config["relax_base_backend_tag"] = base_tag
            self._base_config = config
            self._current_version = config.get("relax_weight_version")
        else:
            states = self._states(info)

        # Re-read live versions even when this proxy already prepared an older
        # version: an engine/proxy replacement must never roll a newer worker back.
        for state in states:
            if state.get("hicache_storage_backend") is None:
                continue
            if state.get("hicache_storage_backend") != "mooncake":
                raise RuntimeError("Unexpected HiCache backend during namespace preparation")
            live = self._extra(state.get("hicache_storage_backend_extra_config"))
            live_version = live.get("relax_weight_version")
            if live_version is not None and int(weight_version) < int(live_version):
                raise ValueError("Cannot reuse an older Mooncake weight namespace")

        if self._current_version is not None and int(weight_version) < int(self._current_version):
            raise ValueError("Cannot reuse an older Mooncake weight namespace")

        config = deepcopy(self._base_config)
        digest = hashlib.sha256(weight_version.encode()).hexdigest()
        tag = f"{config['relax_base_backend_tag']}/weight-{digest}"
        config["extra_backend_tag"] = tag
        config["relax_weight_version"] = weight_version
        if self._matches(states, config):
            self._current_version = weight_version
            return {"weight_version": weight_version, "namespace": tag, "dp_count": self._dp_size}

        # These are scheduler control operations, executed only after the DCS
        # pause and local-cache flush. Never replay a mutation after a lost ACK:
        # inspect every DP instead, and keep generation paused on uncertainty.
        if not self._detached(states):
            try:
                response = requests.delete(
                    f"{self.base_url}/hicache/storage-backend", headers=self._headers, timeout=self._remaining()
                )
                response.raise_for_status()
            except (requests.RequestException, ValueError, RuntimeError):
                if not self._detached(self._states(self._info())):
                    raise
            states = self._states(self._info())
            if not self._detached(states):
                raise RuntimeError("Mooncake detach was not confirmed on every Attention-DP worker")

        payload = {
            "hicache_storage_backend": "mooncake",
            "hicache_storage_backend_extra_config_json": json.dumps(config),
        }
        try:
            response = requests.put(
                f"{self.base_url}/hicache/storage-backend",
                json=payload,
                headers=self._headers,
                timeout=self._remaining(),
            )
            response.raise_for_status()
        except (requests.RequestException, ValueError, RuntimeError):
            if not self._matches(self._states(self._info()), config):
                raise
        if not self._matches(self._states(self._info()), config):
            raise RuntimeError("New Mooncake namespace was not confirmed on every Attention-DP worker")
        self._current_version = weight_version
        return {"weight_version": weight_version, "namespace": tag, "dp_count": self._dp_size}
