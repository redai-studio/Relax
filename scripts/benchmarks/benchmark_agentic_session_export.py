# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Measure real SessionShard exports alongside short chat and health requests.

Run the same script from each checkout with PYTHONPATH pointing to that
checkout. Supply a local HF tokenizer for performance measurements.
"""

import argparse
import asyncio
import hashlib
import json
import resource
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np

from relax.agentic.pipeline import SessionSpec
from relax.agentic.pipeline.runtime import BackendGenerateResult, EncodedMessages
from relax.agentic.runner.ipc import SessionOutput
from relax.agentic.session import service


WINDOW_S = 6


def rng(text: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little"))


async def ack(*args: Any, **kwargs: Any) -> bool:
    return True


class SimulatedBackend:
    """Replace message encoding and inference, not the Forest or export
    path."""

    apply_chat_template_kwargs = {}
    processor = None
    abort_request = close_session = shutdown = staticmethod(ack)

    def __init__(self, tokenizer_path: str | None) -> None:
        if tokenizer_path:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
            vocab = set(self.tokenizer.get_vocab().values()) - set(self.tokenizer.get_added_vocab().values())
            self.pool = sorted(vocab - set(self.tokenizer.all_special_ids))
        else:
            self.tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))
            self.pool = range(32, 127)
        self.pool = np.asarray(self.pool)
        self.compiler = self

    async def encode_messages(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> EncodedMessages:
        text = messages[-1]["content"]
        ids = rng(text).choice(self.pool, size=max(1, len(text) // 4)).tolist()
        return EncodedMessages(ids, ids.copy())

    encode_observation_delta = encode_messages

    async def generate(
        self, *, request_id: str, input_ids: Sequence[int], sampling_params: dict[str, Any], **kwargs: Any
    ) -> BackendGenerateResult:
        await asyncio.sleep(0.002)
        gen, n = rng(request_id), sampling_params["max_new_tokens"]
        return BackendGenerateResult(
            gen.choice(self.pool, n).tolist(),
            (-gen.random(n)).tolist(),
            "stop",
            {"prompt_tokens": len(input_ids), "completion_tokens": n, "weight_version": "1"},
            0.002,
        )


def make_shard(tokenizer_path: str | None, exits: dict[str, asyncio.Event]) -> service.AgenticSessionShard:
    def launch(spec: SessionSpec) -> SimpleNamespace:
        done = exits[spec.session_id] = asyncio.Event()

        async def terminate() -> None:
            done.set()

        return SimpleNamespace(
            wait=done.wait, terminate_and_join=terminate, set_timeout_active=ack, output=SessionOutput(reward=1.0)
        )

    args = argparse.Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=1,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_max_response_len=128,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        sglang_enable_deterministic_inference=False,
        rollout_seed=1,
        rollout_max_context_len=None,
        eval_max_context_len=None,
        agentic_session_lifecycle=False,
        agentic_program_admission=False,
        agentic_admission_scope="train",
        agentic_reasoning_parser=None,
        agentic_tool_call_parser=None,
        partial_rollout=False,
        fully_async=False,
        use_rollout_routing_replay=False,
    )
    remote = SimpleNamespace(remote=lambda *_: asyncio.create_task(ack()))
    limiter = SimpleNamespace(
        acquire_request_permit=remote, release_request_permit=remote, cancel_request_permit=remote
    )
    with patch.multiple(
        service,
        SGLangBackendAdapter=lambda _: SimulatedBackend(tokenizer_path),
        ManagedAgentLauncher=lambda *_: SimpleNamespace(start_agent=launch),
        load_agent_app_spec_from_args=lambda _: None,
        resolve_chat_api_base_url=lambda: "http://127.0.0.1:1",
    ):
        return cast(
            service.AgenticSessionShard, service.AgenticSessionShard.__ray_metadata__.modified_class(args, limiter)
        )


async def chat(shard: service.AgenticSessionShard, sid: str, history: list[dict[str, Any]], n: int) -> dict[str, Any]:
    reply = await shard.chat(
        session_id=sid,
        messages=history,
        tools=[],
        chat_template_kwargs={},
        max_completion_tokens=n,
        stop=None,
        seed=None,
    )
    assert "error" not in reply, reply
    return reply["message"]


async def prepare_group(shard: service.AgenticSessionShard, name: str, count: int, turns: int) -> list[str]:
    ids = [f"{name}-{i}" for i in range(count)]
    await shard.start_group("train", name, tuple(SessionSpec(sid, index=i) for i, sid in enumerate(ids)))
    await shard.lease_group(name, 1)

    async def dialogue(sid: str) -> None:
        history = []
        for turn in range(turns):
            history.append({"role": "user", "content": f"{sid}:{turn} " + "abc " * (1536 if turn else 2048)})
            # Each RPC receives its own message list; the Forest owns the first observation.
            history.append(await chat(shard, sid, history.copy(), 128))

    await asyncio.gather(*(dialogue(sid) for sid in ids))
    return ids


async def export_group(
    shard: service.AgenticSessionShard, name: str, ids: Sequence[str], exits: dict[str, asyncio.Event]
) -> tuple[dict[str, dict[str, Any]], list[float]]:
    for sid in ids:
        exits[sid].set()
    revision, samples, taken = -1, {}, []
    while len(samples) < len(ids):
        state = await shard.wait_for_state_change(revision)
        revision = state.revision
        ready = next((group.takeable_session_ids for group in state.groups if group.group_id == name), ())
        if ready:
            results = await shard.take_session_results(name, ready)
            for sid, result in zip(ready, results, strict=True):
                (export,) = result.exports
                assert sid not in samples
                samples[sid] = export["sample_payload"]
                taken.append(time.monotonic())
    assert set(samples) == set(ids)
    return samples, taken


async def probes(start: float, hz: int, call: Callable[[int], Awaitable[None]]) -> list[float]:
    async def one(i: int) -> float:
        due = start + i / hz
        await asyncio.sleep(max(0, due - time.monotonic()))
        await call(i)
        return time.monotonic() - due

    return await asyncio.gather(*(one(i) for i in range(hz * WINDOW_S)))


async def loop_lag(start: float) -> list[float]:
    # Count every 2 ms deadline, even after an export has blocked many ticks.
    delays = []
    for i in range(WINDOW_S * 500):
        due = start + i / 500
        if due > time.monotonic():
            await asyncio.sleep(due - time.monotonic())
        delays.append(max(0, time.monotonic() - due))
    return delays


def training_digest(samples: dict[str, dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for sid, p in sorted(samples.items()):
        assert len(p["tokens"]) > 0 and len(p["loss_mask"]) == len(p["rollout_log_probs"]) == p["response_length"] > 0
        for key in ("tokens", "rollout_tokens", "loss_mask", "rollout_log_probs"):
            values = p["tokens"] if key == "rollout_tokens" and p.get("_rollout_tokens_shared") else p[key]
            a = np.asarray(values)
            digest.update(f"{sid}/{key}/{a.dtype}/{a.shape}:".encode() + a.tobytes())
        digest.update(
            json.dumps([p["prompt"], p["response"], p["reward"], p["custom_advantage"]], sort_keys=True).encode()
        )
    return digest.hexdigest()


async def run(args: argparse.Namespace) -> dict[str, Any]:
    initial_tasks, exits = asyncio.all_tasks(), {}
    shard = make_shard(args.tokenizer, exits)
    try:
        await shard.resume_generation(1)
        warm = await prepare_group(shard, "warm", 1, min(4, args.turns))
        await export_group(shard, "warm", warm, exits)
        await shard.release_group("warm")
        long = await prepare_group(shard, "long", args.sessions, args.turns)
        short = await prepare_group(shard, "short", 8, 0)

        async def short_chat(i: int) -> None:
            await chat(shard, short[i % len(short)], [{"role": "user", "content": f"probe {i}"}], 16)

        async def health(i: int) -> None:
            assert (await shard.health())["ok"]

        start = time.monotonic() + 0.05
        due = start + 0.5

        async def long_exports() -> tuple[dict[str, dict[str, Any]], list[float]]:
            await asyncio.sleep(max(0, due - time.monotonic()))
            return await export_group(shard, "long", long, exits)

        cpu = time.process_time()
        lag, chats, healths, (samples, taken) = await asyncio.gather(
            loop_lag(start), probes(start, 50, short_chat), probes(start, 20, health), long_exports()
        )
        cpu = time.process_time() - cpu
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux, process lifetime.
        assert max(taken) <= start + WINDOW_S, "exports outlasted the mixed-load window"
    finally:
        await shard.shutdown()
    assert not shard._groups and not shard._session_records and not shard._pending_backend_cleanups
    assert not (shard._agent_cleanup_tasks or shard._permit_cleanup_tasks or getattr(shard, "_inflight_exports", ()))
    assert not (asyncio.all_tasks() - initial_tasks)
    for thread in threading.enumerate():
        if thread.name.startswith("agentic-session-export"):
            thread.join(timeout=1)
            assert not thread.is_alive(), thread.name

    assert all(p["metadata"]["rollout_turns"] == args.turns for p in samples.values())
    latencies = {"loop": lag, "chat": chats, "health": healths, "export": np.array(taken) - due}
    return {
        "turns": args.turns,
        "sessions": args.sessions,
        "tokenizer": args.tokenizer,
        "window_s": WINDOW_S,
        "counts": {name: len(values) for name, values in latencies.items()},
        "p99_ms": {name: float(np.percentile(values, 99)) * 1000 for name, values in latencies.items()},
        "export_elapsed_s": max(taken) - due,
        "exports_per_s": len(samples) / (max(taken) - due),
        "process_cpu_s": cpu,
        "peak_rss_mib": peak_mib,
        "total_tokens": sum(len(p["tokens"]) for p in samples.values()),
        "training_sha256": training_digest(samples),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=96)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--tokenizer", help="local HF directory; omit for synthetic smoke only")
    parser.add_argument("--baseline", type=Path, help="JSON from the same run on upstream")
    args = parser.parse_args()
    assert args.turns > 0 and args.sessions > 0

    async def main() -> dict[str, Any]:
        async with asyncio.timeout(300):
            return await run(args)

    result = asyncio.run(main())
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        for key in ("turns", "sessions", "window_s", "counts", "total_tokens", "training_sha256"):
            assert result[key] == baseline[key], f"baseline mismatch: {key}"
    print(json.dumps(result, indent=2))
