# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
import time
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from relax.utils.tracing import (
    initialize_run,
    set_process_role,
    stages,
    trace_iteration,
)
from relax.utils.tracing import train as train
from relax.utils.tracing._runtime import run_id, set_process_attribute
from relax.utils.tracing.train import trace_log_probs
from tests.cpu.utils.tracing._otlp import attributes


class _CPUWorker:
    def __init__(self, config, rank):
        self._rank, self._world_size = rank, 2
        self.args = config
        self.role = "actor"
        set_process_role("actor_rank", group="actor")
        set_process_attribute("rl.backend.name", "megatron")
        set_process_attribute("rl.parallel.global.rank", self._rank)
        set_process_attribute("rl.parallel.global.world_size", self._world_size)

    @train.trace_train_rank
    @trace_iteration
    def train(self, rollout_id, *, trace_headers=None):
        import sys

        # The RPC, OTLP exporter and local Ray processes are real. These
        # CPU workers provide only the parallel coordinates used by Megatron.
        mpu = SimpleNamespace(
            get_tensor_model_parallel_rank=lambda: 0,
            is_pipeline_last_stage=lambda **kw: self._rank == 1,
            get_data_parallel_rank=lambda **kw: 0,
            get_context_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_rank=lambda: self._rank,
        )
        sys.modules["megatron.core"] = SimpleNamespace(mpu=mpu)
        sys.modules["megatron.training"] = SimpleNamespace(get_args=lambda: self.args)

        @trace_log_probs(prefix_arg="store_prefix")
        def log_probs(owner, data_iterator, num_microbatches, store_prefix=""):
            pass

        data = [SimpleNamespace(rollout_data={"sample_indices": [7]})]
        for prefix in ("ref_", ""):
            log_probs(self, data, 1, store_prefix=prefix)
        if self._rank == 1:
            with stages.advantage_compute(estimator="grpo"):
                pass

        @train.trace_model_train(step_arg="rollout_id", model_arg="model")
        def model_train(rollout_id, model, optimizer, opt_param_scheduler, data_iterator, num_microbatches):
            if rollout_id == 3 and self._rank == 1:
                raise ValueError("failed on rank 1")
            return os.getpid()

        return model_train(rollout_id, [SimpleNamespace(role=self.role)], None, None, data, [1])

    train_hybrid = train
    train_async = train


def test_ray_dispatch_exports_one_child_per_worker_process(tmp_path, monkeypatch):
    ray = pytest.importorskip("ray")
    from relax.distributed.ray.actor_group import RayTrainGroup

    monkeypatch.setenv("OTEL_EXPORTER_FILE_DIR", str(tmp_path))
    monkeypatch.setenv("RL_LENS_ENABLED", "1")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    args = Namespace(train_backend="megatron", hf_checkpoint="models/policy", advantage_estimator="grpo")
    initialize_run(args)
    root = tmp_path / run_id()

    def read():
        return [
            (span, attributes(resource["resource"]["attributes"]))
            for file in root.glob("*.jsonl")
            for line in file.read_text().splitlines(keepends=True)
            if line.endswith("\n")
            for resource in json.loads(line)["resourceSpans"]
            for scope in resource["scopeSpans"]
            for span in scope["spans"]
        ]

    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")])
    )
    Worker = ray.remote(num_cpus=1)(_CPUWorker)
    ray.init(address="local", num_cpus=2, include_dashboard=False)
    try:
        group = object.__new__(RayTrainGroup)
        group.role, group.args = "actor", args
        group._actor_handlers = [Worker.remote(args, i) for i in range(2)]
        for step, dispatch in enumerate(
            (group.async_train, group.train_hybrid, group.train_fully_async, group.async_train)
        ):
            expected = (
                pytest.raises(ray.exceptions.RayTaskError, match="failed on rank 1") if step == 3 else nullcontext()
            )
            with expected:
                with stages.train_step(
                    "actor",
                    step=step,
                    role="actor_service",
                    group="actor",
                    backend_name="megatron",
                ) as span:
                    refs = dispatch(step, trace_headers=span.headers())
                    pids = ray.get(refs)
                    assert len(set(pids)) == 2 and os.getpid() not in pids
            deadline = time.monotonic() + 10
            while True:
                rows = [(s, r) for s, r in read() if attributes(s["attributes"])["rl.step.id"] == str(step)]
                parents = [s for s, _ in rows if s["name"] == "rl.actor.train_step"]
                completed_workers = [s for s, _ in rows if s["name"] == "rl.actor.train_rank"]
                if parents and len(completed_workers) == 2:
                    break
                assert time.monotonic() < deadline, "The caller or worker spans did not reach disk"
                time.sleep(0.02)
            (parent,) = parents
            assert "rl.parallel.global.world_size" not in attributes(parent["attributes"])
            assert attributes(parent["attributes"])["rl.process.role"] == "actor_service"
            assert attributes(parent["attributes"])["rl.process.group"] == "actor"
            assert {attributes(s["attributes"])["rl.process.role"] for s, _ in rows if s is not parent} == {
                "actor_rank"
            }
            assert all(attributes(s["attributes"])["rl.process.group"] == "actor" for s, _ in rows)
            workers = {s["spanId"]: (s, r) for s, r in rows if s["name"] == "rl.actor.train_rank"}
            assert len(workers) == 2
            assert {int(attributes(s["attributes"])["rl.parallel.global.rank"]) for s, _ in workers.values()} == {0, 1}
            assert all(
                int(attributes(s["attributes"])["rl.parallel.global.world_size"]) == 2 for s, _ in workers.values()
            )
            assert all(attributes(s["attributes"])["rl.run.id"] == run_id() for s, _ in rows)
            assert all(int(s["endTimeUnixNano"]) >= int(s["startTimeUnixNano"]) for s, _ in rows)
            assert {int(r["process.pid"]) for _, r in workers.values()} == set(pids)
            assert all(
                (s["traceId"], s["parentSpanId"]) == (parent["traceId"], parent["spanId"]) for s, _ in workers.values()
            )
            operations = [
                (s, r)
                for s, r in rows
                if s["name"]
                in (
                    "rl.actor.train",
                    "rl.advantage.compute",
                    "rl.actor.log_probs",
                    "rl.reference.log_probs",
                )
            ]
            assert sorted(s["name"] for s, _ in operations) == sorted(
                ["rl.actor.train", "rl.actor.log_probs", "rl.reference.log_probs"] * 2 + ["rl.advantage.compute"]
            )
            for s, r in operations:
                rank_span, rank_res = workers[s["parentSpanId"]]
                assert s["traceId"] == rank_span["traceId"] and r["process.pid"] == rank_res["process.pid"]
                assert r["host.name"] == rank_res["host.name"]
                assert (
                    attributes(s["attributes"])["rl.parallel.global.rank"]
                    == attributes(rank_span["attributes"])["rl.parallel.global.rank"]
                )
                assert "rl.timing.ranks" not in attributes(s["attributes"])
            if step == 3:
                failed = [s["name"] for s, _ in rows if s.get("status", {}).get("code") == 2]
                failed_stage = next(s for s, _ in operations if s.get("status", {}).get("code") == 2)
                fields = attributes(failed_stage["attributes"])
                assert "rl.train.results" not in fields
                assert "failed on rank 1" in failed_stage["status"]["message"]
                assert sorted(failed) == ["rl.actor.train", "rl.actor.train_rank", "rl.actor.train_step"]
            else:
                assert all(s.get("status", {}).get("code", 0) == 0 for s, _ in rows)
    finally:
        ray.shutdown()
