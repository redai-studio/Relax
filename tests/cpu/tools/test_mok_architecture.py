# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Reject incompatible remote GPU reports before submitting MoK training."""

import pytest

from scripts.tools.validate_mok_architecture import validate_capabilities


def test_mok_architecture_rejects_mixed_or_missing_capability():
    validate_capabilities("node", ["10.3", "10.3"])
    for report in (["10.3", "10.0"], [], ["N/A"]):
        with pytest.raises(ValueError, match="SM103"):
            validate_capabilities("node", report)


@pytest.mark.parametrize(
    "core_address,api_address,expected_core,member",
    [
        ("192.0.2.20:6379", "http://192.0.2.20:8265", "192.0.2.20:6379", True),
        ("ray://192.0.2.20:10001", "http://192.0.2.20:8265", "ray://192.0.2.20:10001", True),
        ("http://192.0.2.10:8265", None, "192.0.2.10:6379", True),
        ("192.0.2.10:6379", "http://192.0.2.20:8265", "192.0.2.10:6379", False),
        ("http://192.0.2.20:8265", None, "192.0.2.10:6379", False),
    ],
)
def test_preflight_connects_existing_core_and_checks_jobs_membership(
    monkeypatch, core_address, api_address, expected_core, member
):
    import os
    from types import SimpleNamespace

    import ray
    from ray._private import services
    from ray.util import state

    from scripts.tools.validate_mok_architecture import connect_existing_cluster

    monkeypatch.setenv("RAY_ADDRESS", core_address)
    if api_address is None:
        monkeypatch.delenv("RAY_API_SERVER_ADDRESS", raising=False)
    else:
        monkeypatch.setenv("RAY_API_SERVER_ADDRESS", api_address)
    monkeypatch.setattr(services, "find_gcs_addresses", lambda: {"192.0.2.10:6379"})
    monkeypatch.setattr(services, "find_bootstrap_address", lambda temp_dir: "192.0.2.10:6379")
    connected = []

    def connect(address, **kwargs):
        # Exercise Ray's real address selection while replacing network I/O.
        connected.append(services.get_ray_address_from_environment(address, None))

    monkeypatch.setattr(ray, "init", connect)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "connected-node"))
    dashboard = api_address or core_address

    def lookup(node_id, *, address, timeout):
        assert node_id == "connected-node" and address == dashboard and timeout == 10
        assert os.environ["RAY_API_SERVER_ADDRESS"] == dashboard
        return SimpleNamespace(state="ALIVE") if member else None

    monkeypatch.setattr(state, "get_node", lookup)
    if member:
        connect_existing_cluster()
    else:
        with pytest.raises(RuntimeError, match="does not belong"):
            connect_existing_cluster()
    assert connected == [expected_core]
    assert os.environ["RAY_ADDRESS"] == core_address
    assert os.environ.get("RAY_API_SERVER_ADDRESS") == api_address


def test_http_preflight_without_local_core_does_not_start_ray(monkeypatch):
    import os

    import ray
    from ray._private import services

    from scripts.tools.validate_mok_architecture import connect_existing_cluster

    address = "http://192.0.2.20:8265"
    monkeypatch.setenv("RAY_ADDRESS", address)
    monkeypatch.delenv("RAY_API_SERVER_ADDRESS", raising=False)
    monkeypatch.setattr(services, "find_gcs_addresses", set)
    monkeypatch.setattr(services, "find_bootstrap_address", lambda temp_dir: None)
    monkeypatch.setattr(
        ray, "init", lambda address, **kwargs: services.get_ray_address_from_environment(address, None)
    )
    with pytest.raises(ConnectionError, match="Could not find any running Ray"):
        connect_existing_cluster()
    assert os.environ["RAY_ADDRESS"] == address


def test_preflight_rejects_new_local_cluster(monkeypatch):
    from scripts.tools.validate_mok_architecture import connect_existing_cluster

    monkeypatch.setenv("RAY_ADDRESS", "local")
    with pytest.raises(RuntimeError, match="existing Ray cluster"):
        connect_existing_cluster()
