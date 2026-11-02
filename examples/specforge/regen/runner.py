# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded HTTP workers with durable per-event results."""

from __future__ import annotations

import asyncio
import math
import os
import time
from pathlib import Path

import httpx

from examples.specforge.regen.adapter import ModelAdapter, RejectedCompletion
from examples.specforge.regen.config import GenerationConfig
from examples.specforge.regen.managed import GenerationServerError, ManagedGeneration, ServerConfig
from examples.specforge.regen.state import RunState
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


async def regenerate(
    config: GenerationConfig,
    adapter: ModelAdapter,
    input_path: Path,
    output_dir: Path | None,
    server_config: ServerConfig,
    *,
    concurrency: int = 4,
    timeout: float = 600,
    max_attempts: int = 3,
    resume: bool = False,
    retry_errors: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    if concurrency < 1 or not math.isfinite(timeout) or timeout <= 0 or max_attempts < 1:
        raise ValueError("concurrency, timeout and max_attempts must be positive")
    if concurrency < server_config.num_replicas:
        raise ValueError("concurrency must be at least num_replicas")
    if retry_errors and not resume:
        raise ValueError("retry_errors requires resume")
    if not input_path.is_file() or input_path.suffix != ".jsonl":
        raise ValueError("Input must be canonical JSONL from examples.specforge.prepare_data")
    output_dir = output_dir if output_dir is not None else input_path.parent
    if any((output_dir / name).resolve() in input_path.resolve().parents for name in ("regen_state", "state")):
        raise ValueError("Input must be outside the regeneration state directory")
    rendered_path = output_dir / f"{input_path.stem}_regen.jsonl"
    if rendered_path.resolve() == input_path.resolve():
        raise ValueError("Regenerated output must differ from its input")
    manifest = {
        "version": 2,
        "generation": config.identity(),
        "adapter": adapter.identity,
        "served_model_path": config.target_model_path,
    }
    state = RunState(output_dir, manifest, resume=resume, rendered_path=rendered_path, input_path=input_path)
    logger.info(f"Capture output: {rendered_path}; regeneration state: {state.output_dir}")
    try:
        state.import_sources(input_path, config)
        # A prior report is no longer a completion marker while errors are retried.
        (state.output_dir / "report.json").unlink(missing_ok=True)
        if retry_errors:
            state.retry_errors()
        if not state.db.execute("SELECT 1 FROM events WHERE status='pending' LIMIT 1").fetchone():
            return state.export()
        async with (
            ManagedGeneration(config, server_config, concurrency) as server,
            httpx.AsyncClient(
                timeout=httpx.Timeout(timeout),
                limits=httpx.Limits(max_connections=concurrency),
                transport=transport,
                trust_env=False,
                headers=server.headers,
            ) as client,
        ):
            for url in server.urls:
                response = await client.get(url + "/get_model_info")
                response.raise_for_status()
                info = response.json()
                if os.path.normpath(info.get("model_path", "")) != os.path.normpath(config.target_model_path):
                    raise GenerationServerError(f"Target server {url} serves a different model_path")
            last_progress = time.monotonic()
            logger.info(f"Generating with {len(server.urls)} replicas and {concurrency} total concurrent requests")

            async def worker(url: str) -> None:
                nonlocal last_progress
                while claimed := state.claim():
                    # Locally rejected rows perform no HTTP await. Yield between
                    # rows so cancellation and the engine monitor still run.
                    await asyncio.sleep(0)
                    event_id, event = claimed
                    body = None
                    try:
                        event = adapter.prepare_event(event)
                        prompt, input_ids = adapter.prompt(event)
                        payload = {
                            "input_ids": input_ids,
                            "sampling_params": {
                                **config.sampling_params(event_id, prompt_tokens=len(input_ids)),
                                "stop_token_ids": [adapter.eos_id],
                            },
                            "stream": False,
                        }
                        for attempt in range(max_attempts):
                            state.attempted(event_id)
                            try:
                                response = await client.post(url + "/generate", json=payload)
                                response.raise_for_status()
                                body = response.json()
                                break
                            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                                retryable = (
                                    not isinstance(error, httpx.HTTPStatusError)
                                    or error.response.status_code in (408, 409, 425, 429)
                                    or error.response.status_code >= 500
                                )
                                if not retryable:
                                    raise ValueError(
                                        f"Target rejected generation ({error.response.status_code}): "
                                        f"{error.response.text[:1000]}"
                                    ) from error
                                await server.check_health()
                                if attempt + 1 == max_attempts:
                                    raise GenerationServerError(
                                        "Target requests exhausted retries; use --resume to continue"
                                    ) from error
                                await asyncio.sleep(min(2**attempt, 30))
                        canonical, rendered = adapter.complete(event, prompt, input_ids, body)
                        state.finish(event_id, "success", result={"canonical": canonical, "rendered": rendered})
                    except GenerationServerError:
                        raise
                    except RejectedCompletion as error:
                        state.finish(
                            event_id,
                            "skipped",
                            result={"response": body} if body is not None else None,
                            error=str(error),
                        )
                    except (ValueError, TypeError, KeyError, AssertionError, RuntimeError, httpx.HTTPError) as error:
                        state.finish(
                            event_id,
                            "error",
                            result={"response": body} if body is not None else None,
                            error=f"{type(error).__name__}: {error}",
                        )
                    if time.monotonic() - last_progress >= 10:
                        counts = dict(state.db.execute("SELECT status, COUNT(*) FROM events GROUP BY status"))
                        logger.info(f"Regeneration progress: {counts}")
                        last_progress = time.monotonic()

            workers = [
                asyncio.create_task(worker(server.urls[index % len(server.urls)])) for index in range(concurrency)
            ]
            generation = asyncio.gather(*workers)
            monitor = asyncio.create_task(server.monitor())
            try:
                done, _ = await asyncio.wait((generation, monitor), return_when=asyncio.FIRST_COMPLETED)
                if monitor in done:
                    await monitor
                    raise GenerationServerError("Target engine monitor stopped unexpectedly")
                await generation
                await server.check_health()
            finally:
                for task in workers:
                    task.cancel()
                monitor.cancel()
                await asyncio.gather(*workers, generation, monitor, return_exceptions=True)
        report = state.export()
        logger.info(f"Regeneration completed: {report}")
        return report
    finally:
        state.close()
