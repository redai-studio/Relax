# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.engine.sft.runtime import sft_tq_num_shards
from relax.utils.env import EnvProperty, Envs, known_env_names
from relax.utils.utils import post_process_env


@pytest.fixture(autouse=True)
def _preconfigure_logging():
    """Configure logging before caplog installs its root handler.

    ``configure_logger()`` removes all root handlers on its first effective
    call. Doing that during setup keeps pytest's caplog handler intact for the
    test call phase.
    """
    from relax.utils.logging_utils import configure_logger

    configure_logger()
    yield


def _make_args() -> SimpleNamespace:
    return SimpleNamespace(
        fully_async=False,
        use_dynamic_batch_size=False,
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        partial_rollout=False,
        use_dynamic_global_batch_size=False,
        over_sampling_batch_size=1,
    )


def test_post_process_env_keeps_credentials_out_of_logs(monkeypatch):
    logger = Mock()
    monkeypatch.setattr("relax.utils.utils.logger", logger)
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    monkeypatch.setenv("RELAX_PROPAGATE_ENV_VARS", "HF_TOKEN,CLEARML_API_SECRET_KEY")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "test-clearml-secret-do-not-log")
    configured = {"HF_TOKEN": "test-hf-token-do-not-log", "CUSTOM_AUTH": "test-custom-secret-do-not-log"}

    result = post_process_env(_make_args(), {"env_vars": configured.copy()})["env_vars"]

    expected = {**configured, "CLEARML_API_SECRET_KEY": "test-clearml-secret-do-not-log"}
    assert all(result[name] == value for name, value in expected.items())
    messages = "\n".join(str(call) for call in logger.mock_calls)
    assert all(value not in messages for value in expected.values())
    assert all(name in messages for name in expected)


@pytest.mark.parametrize("name", ["RELAX_SFT_SELECTIVE_LOGITS", "RELAX_RL_SELECTIVE_LOGITS"])
def test_training_env_migrates_selective_logits(monkeypatch, name):
    monkeypatch.delenv("RELAX_SELECTIVE_LOGITS", raising=False)
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    args = _make_args()
    args.train_env_vars = {name: "1"}
    with pytest.raises(ValueError, match=f"{name}.*RELAX_SELECTIVE_LOGITS"):
        post_process_env(args, {"env_vars": {}})

    args.train_env_vars = {"RELAX_SELECTIVE_LOGITS": "1"}
    assert "RELAX_SELECTIVE_LOGITS" not in post_process_env(args, {"env_vars": {}})["env_vars"]


def test_sft_tq_shards_is_registered_and_typed(monkeypatch):
    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "3")
    args = SimpleNamespace(loss_type="sft", sft_async_prepack=True)

    assert "RELAX_SFT_TQ_SHARDS" in known_env_names()
    assert Envs.RELAX_SFT_TQ_SHARDS == 3
    assert sft_tq_num_shards(args) == 3


def test_post_process_env_propagates_sft_tq_shards(monkeypatch):
    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "4")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    runtime_env = post_process_env(_make_args(), {"env_vars": {}})

    assert runtime_env["env_vars"]["RELAX_SFT_TQ_SHARDS"] == "4"


@pytest.mark.parametrize(
    "configured",
    [
        {},
        {
            "WDM_MEDIA_BUNDLE_ROOTS": "/worker/bundles",
            "WDM_MEDIA_BUNDLE_SHARD_CACHE_SIZE": "256",
        },
    ],
)
def test_post_process_env_forwards_wdm_settings(monkeypatch, configured):
    driver_wdm = {
        "WDM_MEDIA_BUNDLE_ROOTS": "/driver/bundles",
        "WDM_MEDIA_BUNDLE_SHARD_CACHE_SIZE": "64",
    }
    monkeypatch.setenv("RELAX_PROPAGATE_ENV_VARS", "OMP_NUM_THREADS")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    for name, value in driver_wdm.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    worker_env = post_process_env(_make_args(), {"env_vars": configured.copy()})["env_vars"]

    assert {name: worker_env[name] for name in driver_wdm} == driver_wdm | configured
    assert worker_env["OMP_NUM_THREADS"] == "2"


@pytest.mark.parametrize(("configured_shards", "expected_capacity"), [("2", "4"), ("", "1"), (None, "2")])
def test_post_process_env_preserves_configured_sft_tq_shards(monkeypatch, configured_shards, expected_capacity):
    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "4")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    args = _make_args()
    args.loss_type = "sft"
    args.sft_async_prepack = True
    args.global_batch_size = 8
    env_vars = {} if configured_shards is None else {"RELAX_SFT_TQ_SHARDS": configured_shards}
    runtime_env = post_process_env(args, {"env_vars": env_vars})

    assert runtime_env["env_vars"]["RELAX_SFT_TQ_SHARDS"] == ("4" if configured_shards is None else configured_shards)
    assert runtime_env["env_vars"]["TQ_PRE_ALLOC_SAMPLE_NUM"] == expected_capacity


@pytest.mark.parametrize(
    ("driver_group", "configured_group", "expected_group"),
    [
        (None, None, None),
        ("", None, ""),
        ("overflow", None, "overflow"),
        ("overflow", "", ""),
        ("overflow", "custom", "custom"),
    ],
)
def test_post_process_env_preserves_elastic_node_group(monkeypatch, driver_group, configured_group, expected_group):
    monkeypatch.delenv("RELAX_ELASTIC_NODE_GROUP", raising=False)
    if driver_group is not None:
        monkeypatch.setenv("RELAX_ELASTIC_NODE_GROUP", driver_group)
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    env_vars = {} if configured_group is None else {"RELAX_ELASTIC_NODE_GROUP": configured_group}
    runtime_env = post_process_env(_make_args(), {"env_vars": env_vars})

    assert runtime_env["env_vars"].get("RELAX_ELASTIC_NODE_GROUP") == expected_group


def test_post_process_env_forwards_only_opted_in_bindings(monkeypatch):
    monkeypatch.setattr(Envs, "TEST_FLAG", EnvProperty("TEST_DRIVER_FLAG", bool, propagate=True), raising=False)
    monkeypatch.setenv("TEST_DRIVER_FLAG", "off")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.delenv("RELAX_PROPAGATE_ENV_VARS", raising=False)
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    env = post_process_env(_make_args(), {})["env_vars"]

    assert env["TEST_DRIVER_FLAG"] == "off"
    assert "LOCAL_RANK" not in env


@pytest.mark.parametrize("configured", [{}, {"GENRM_OFFLOAD_RELEASE_TIMEOUT_S": "300"}])
def test_post_process_env_forwards_genrm_settings(monkeypatch, configured):
    driver = {
        "GENRM_SERVE_MAX_ONGOING_REQUESTS": "3072",
        "GENRM_HTTP_MAX_CONNECTIONS": "3072",
        "GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS": "64",
        "GENRM_OFFLOAD_RELEASE_TIMEOUT_S": "420",
    }
    monkeypatch.delenv("RELAX_PROPAGATE_ENV_VARS", raising=False)
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    for name, value in driver.items():
        monkeypatch.setenv(name, value)

    worker = post_process_env(_make_args(), {"env_vars": configured.copy()})["env_vars"]

    assert {name: worker.get(name) for name in driver} == driver | configured


def test_post_process_env_propagates_sdk_configuration(monkeypatch):
    from rl_lens import get_runtime_envs, initialize_run

    monkeypatch.setenv("RL_LENS_RUN_ID", "previous-run")
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "both")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "team=rl")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://localhost:4318/v1/traces")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-test=local")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    initialize_run("env-bridge-run")
    runtime_env = post_process_env(_make_args(), {"env_vars": {"EXISTING_ENV": "preserved"}})
    assert runtime_env["env_vars"]["EXISTING_ENV"] == "preserved"
    assert runtime_env["env_vars"]["RL_LENS_RUN_ID"] == "env-bridge-run"
    for key, value in get_runtime_envs().items():
        assert runtime_env["env_vars"][key] == value


def test_post_process_env_propagates_kernel_cache_session(monkeypatch):
    monkeypatch.setenv("RELAX_KERNEL_CACHE_DIR", "/shared/cache")
    monkeypatch.setenv("RELAX_KERNEL_CACHE_LOCAL_DIR", "/local/cache")
    monkeypatch.setenv("RELAX_KERNEL_CACHE_SESSION_ID", "session-a")
    monkeypatch.setenv("RELAX_KERNEL_CACHE_KEY", "profile-a")
    monkeypatch.setenv("RELAX_KERNEL_CACHE_BUILD_FINGERPRINT", "build-a")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    runtime_env = post_process_env(_make_args(), {"env_vars": {}})

    assert runtime_env["env_vars"]["RELAX_KERNEL_CACHE_DIR"] == "/shared/cache"
    assert runtime_env["env_vars"]["RELAX_KERNEL_CACHE_LOCAL_DIR"] == "/local/cache"
    assert runtime_env["env_vars"]["RELAX_KERNEL_CACHE_SESSION_ID"] == "session-a"
    assert runtime_env["env_vars"]["RELAX_KERNEL_CACHE_KEY"] == "profile-a"
    assert runtime_env["env_vars"]["RELAX_KERNEL_CACHE_BUILD_FINGERPRINT"] == "build-a"


def test_post_process_env_preserves_configured_kernel_cache_session(monkeypatch):
    monkeypatch.setenv("RELAX_KERNEL_CACHE_LOCAL_DIR", "/driver/cache")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    runtime_env = post_process_env(_make_args(), {"env_vars": {"RELAX_KERNEL_CACHE_LOCAL_DIR": "/configured/cache"}})

    assert runtime_env["env_vars"]["RELAX_KERNEL_CACHE_LOCAL_DIR"] == "/configured/cache"


def test_post_process_env_propagates_jsonl_index_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_JSONL_INDEX_WORKERS", "8")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    runtime_env = post_process_env(_make_args(), {"env_vars": {}})
    assert runtime_env["env_vars"]["RELAX_JSONL_INDEX_WORKERS"] == "8"


def test_post_process_env_preserves_jsonl_index_settings(monkeypatch):
    monkeypatch.setenv("RELAX_JSONL_INDEX_WORKERS", "8")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    configured = {"RELAX_JSONL_INDEX_WORKERS": "4"}
    runtime_env = post_process_env(_make_args(), {"env_vars": configured.copy()})
    assert all(runtime_env["env_vars"][key] == value for key, value in configured.items())


@pytest.mark.parametrize("configured,expected", [({}, "170"), ({"RELAX_PROCESSOR_POOL_SIZE": "48"}, "48")])
def test_post_process_env_forwards_processor_pool_size(monkeypatch, configured, expected):
    monkeypatch.setenv("RELAX_PROCESSOR_POOL_SIZE", "170")
    monkeypatch.setenv("RELAX_PROPAGATE_ENV_VARS", "OMP_NUM_THREADS")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")

    env = post_process_env(_make_args(), {"env_vars": configured.copy()})["env_vars"]

    assert env["RELAX_PROCESSOR_POOL_SIZE"] == expected


@pytest.mark.parametrize("configured,expected", [({}, "false"), ({"TOKENIZERS_PARALLELISM": "true"}, "true")])
def test_post_process_env_tokenizer_passthrough(monkeypatch, configured, expected):
    monkeypatch.setenv("RELAX_PROPAGATE_ENV_VARS", "TOKENIZERS_PARALLELISM,OMP_NUM_THREADS,RELAX_PROCESSOR_POOL_SIZE")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("RELAX_PROCESSOR_POOL_SIZE", "96")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    env = post_process_env(_make_args(), {"env_vars": configured.copy()})["env_vars"]
    assert env["TOKENIZERS_PARALLELISM"] == expected
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["RELAX_PROCESSOR_POOL_SIZE"] == "96"


@pytest.mark.parametrize("driver_value", [None, "false"])
def test_post_process_env_tokenizer_without_passthrough_list(monkeypatch, driver_value):
    monkeypatch.delenv("RELAX_PROPAGATE_ENV_VARS", raising=False)
    if driver_value is None:
        monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    else:
        monkeypatch.setenv("TOKENIZERS_PARALLELISM", driver_value)
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    env = post_process_env(_make_args(), {"env_vars": {}})["env_vars"]
    assert env.get("TOKENIZERS_PARALLELISM") == driver_value


def test_post_process_env_redacts_credentials_in_log(monkeypatch, caplog):
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    secret = "clearml-secret-value-123"
    with caplog.at_level(logging.INFO):
        post_process_env(_make_args(), {"env_vars": {"CLEARML_API_SECRET_KEY": secret}})

    assert secret not in caplog.text
    assert "CLEARML_API_SECRET_KEY" in caplog.text


def test_nonfinite_delivery_policy_reaches_training_workers(monkeypatch):
    monkeypatch.setenv("RELAX_SKIP_NONFINITE_GRAD", "1")
    # Qwen38 has its own passthrough list; it must not erase this policy.
    monkeypatch.setenv("RELAX_PROPAGATE_ENV_VARS", "QWEN38_WORKSPACE,SAVE_DIR")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    env = post_process_env(_make_args(), {"env_vars": {"OMP_NUM_THREADS": "24"}})["env_vars"]
    assert env["RELAX_SKIP_NONFINITE_GRAD"] == "1"
    assert env["OMP_NUM_THREADS"] == "24"


@pytest.mark.parametrize("flag", ["use_rollout_mm_embedding_replay", "use_rollout_routing_replay"])
def test_replay_delivery_replaces_stale_worker_mode_and_store_identity(monkeypatch, flag):
    monkeypatch.setenv("RELAX_REPLAY_REFERENCES", "1")
    monkeypatch.setenv("RELAX_REPLAY_RUN_ID", "abcd")
    monkeypatch.setenv("RELAX_REPLAY_CAPACITY_MB", "777")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    args = _make_args()
    setattr(args, flag, True)
    configured = {
        "RELAX_REPLAY_REFERENCES": "0",
        "RELAX_REPLAY_RUN_ID": "ffff",
        "RELAX_REPLAY_CAPACITY_MB": "100",
        "OMP_NUM_THREADS": "24",
    }
    env = post_process_env(args, {"env_vars": configured})["env_vars"]
    assert env["RELAX_REPLAY_REFERENCES"] == "1"
    assert env["RELAX_REPLAY_RUN_ID"] == "abcd"
    assert env["RELAX_REPLAY_CAPACITY_MB"] == "777"
    assert env["OMP_NUM_THREADS"] == "24"


def test_worker_delivery_override_is_preserved_without_rollout_replay(monkeypatch):
    monkeypatch.setenv("RELAX_REPLAY_REFERENCES", "1")
    monkeypatch.setattr("relax.utils.utils._resolve_to_ip", lambda _addr: "127.0.0.1")
    env = post_process_env(_make_args(), {"env_vars": {"RELAX_REPLAY_REFERENCES": "0"}})["env_vars"]
    assert env["RELAX_REPLAY_REFERENCES"] == "0"
