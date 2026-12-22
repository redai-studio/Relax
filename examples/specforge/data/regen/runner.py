# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded HTTP workers with durable per-event results."""

from __future__ import annotations

import asyncio
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import httpx

from examples.specforge.data.regen.adapter import ModelAdapter, RejectedCompletion
from examples.specforge.data.regen.async_state import AsyncRunState
from examples.specforge.data.regen.config import GenerationConfig
from examples.specforge.data.regen.managed import GenerationServerError, ManagedGeneration, ServerConfig
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _exception_chain(error: BaseException) -> str:
    causes = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        causes.append(repr(error))
        error = error.__cause__ or error.__context__
    return " <- ".join(causes)


async def _monitor_loop_delay() -> None:
    while True:
        started = time.monotonic()
        await asyncio.sleep(1)
        delay = time.monotonic() - started - 1
        if delay >= 1:
            logger.warning(f"Regeneration event loop delayed: lag_seconds={delay:.3f}")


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
        raise ValueError("Input must be a prepared JSONL file")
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
    async with AsyncRunState(
        output_dir, manifest, resume=resume, rendered_path=rendered_path, input_path=input_path
    ) as state:
        logger.info(f"Capture output: {rendered_path}; regeneration state: {state.output_dir}")
        import_started = time.monotonic()
        await state.import_sources(input_path, config)
        logger.info(f"Regeneration ledger import completed: elapsed_seconds={time.monotonic() - import_started:.3f}")
        # A prior report is no longer a completion marker while errors are retried.
        await state.invalidate_report()
        if retry_errors:
            await state.retry_errors()
        if not await state.has_pending():
            return await state.export()
        async with (
            ManagedGeneration(config, server_config, concurrency) as server,
            httpx.AsyncClient(
                timeout=httpx.Timeout(timeout),
                # Synchronous processing can delay reuse beyond the server's
                # idle timeout. Generation requests do not need idle sockets.
                limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=0),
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
            logger.info(
                f"Generating with {len(server.urls)} replicas and {concurrency} total concurrent requests; "
                f"max_attempts={max_attempts}, request_timeout={timeout}, keepalive_connections=0"
            )
            slots = [
                asyncio.Semaphore(sum(index % len(server.urls) == replica for index in range(concurrency)))
                for replica in range(len(server.urls))
            ]
            stats = {"attempts": 0, "failures": 0, "recovered": 0, "deferred": 0}
            consecutive_failures = 0
            failed_urls: set[str] = set()
            failure_limit = max(2, concurrency) * max_attempts

            async def generate(
                replica: int, event_id: str, turn_id: str, input_ids: list[int], limit: int | None = None
            ) -> dict | None:
                nonlocal consecutive_failures
                payload = {
                    "input_ids": input_ids,
                    "sampling_params": {
                        **config.sampling_params(turn_id, prompt_tokens=len(input_ids)),
                        "stop_token_ids": [adapter.eos_id],
                    },
                    "stream": False,
                }
                if limit is not None:
                    params = payload["sampling_params"]
                    params["max_new_tokens"] = min(params["max_new_tokens"], limit)
                for attempt in range(max_attempts):
                    target = (replica + attempt) % len(server.urls)
                    url = server.urls[target]
                    await state.attempted(event_id)
                    try:
                        async with slots[target]:
                            started = time.monotonic()
                            stats["attempts"] += 1
                            response = await client.post(url + "/generate", json=payload)
                            response.raise_for_status()
                            body = response.json()
                        consecutive_failures = 0
                        failed_urls.clear()
                        if attempt:
                            stats["recovered"] += 1
                            logger.info(
                                f"Generation request recovered: event_id={event_id} url={url} "
                                f"attempt={attempt + 1}/{max_attempts} "
                                f"elapsed_seconds={time.monotonic() - started:.3f}"
                            )
                        return body
                    except (httpx.TransportError, httpx.HTTPStatusError) as error:
                        stats["failures"] += 1
                        retryable = (
                            not isinstance(error, httpx.HTTPStatusError)
                            or error.response.status_code in (408, 409, 425, 429)
                            or error.response.status_code >= 500
                        )
                        logger.warning(
                            f"Generation request failed: event_id={event_id} url={url} "
                            f"attempt={attempt + 1}/{max_attempts} prompt_tokens={len(input_ids)} "
                            f"elapsed_seconds={time.monotonic() - started:.3f} "
                            f"retryable={retryable} causes={_exception_chain(error)}"
                        )
                        if not retryable:
                            consecutive_failures = 0
                            failed_urls.clear()
                            raise ValueError(
                                f"Target rejected generation ({error.response.status_code}): "
                                f"{error.response.text[:1000]}"
                            ) from error
                        consecutive_failures += 1
                        failed_urls.add(url)
                        await server.check_health()
                        if consecutive_failures >= failure_limit and len(failed_urls) == len(server.urls):
                            raise GenerationServerError(
                                f"Target pool unavailable after {consecutive_failures} consecutive request "
                                f"failures across all replicas; set data_preparation.resume=true to continue"
                            ) from error
                        if attempt + 1 == max_attempts:
                            if config.agentspark:
                                raise GenerationServerError("AgentSpark target generation failed") from error
                            # Keep this event resumable without blocking unrelated rows.
                            # claim() selects only pending rows, so it is not retried
                            # forever in this run. No incomplete export is published.
                            await state.finish(
                                event_id,
                                "running",
                                error=f"requests_exhausted: url={url} causes={_exception_chain(error)}",
                            )
                            stats["deferred"] += 1
                            logger.error(
                                f"Generation request deferred until resume: event_id={event_id} "
                                f"url={url} attempts={max_attempts}"
                            )
                            return None
                        await asyncio.sleep(min(2**attempt, 30) + random.uniform(0, 0.5))

            async def worker(replica: int) -> None:
                nonlocal last_progress
                while claimed := await state.claim():
                    # Locally rejected rows perform no HTTP await. Yield between
                    # rows so cancellation and the engine monitor still run.
                    await asyncio.sleep(0)
                    event_id, event = claimed
                    body = None
                    try:
                        if config.agentspark:
                            from examples.specforge.data.regen.agentspark import run_session

                            result = await run_session(adapter, event, partial(generate, replica, event_id))
                            await state.finish(event_id, "success", result=result)
                            continue
                        processing_started = time.monotonic()
                        event = adapter.prepare_event(event)
                        prompt, input_ids = adapter.prompt(event)
                        preparation_seconds = time.monotonic() - processing_started
                        if preparation_seconds >= 1:
                            logger.warning(
                                f"Slow generation preparation: event_id={event_id} "
                                f"elapsed_seconds={preparation_seconds:.3f}"
                            )
                        body = await generate(replica, event_id, event_id, input_ids)
                        if body is not None:
                            processing_started = time.monotonic()
                            canonical, rendered = adapter.complete(event, prompt, input_ids, body)
                            processing_seconds = time.monotonic() - processing_started
                            if processing_seconds >= 1:
                                logger.warning(
                                    f"Slow generation result processing: event_id={event_id} "
                                    f"elapsed_seconds={processing_seconds:.3f}"
                                )
                            await state.finish(
                                event_id, "success", result={"canonical": canonical, "rendered": rendered}
                            )
                    except GenerationServerError:
                        raise
                    except RejectedCompletion as error:
                        await state.finish(
                            event_id,
                            "skipped",
                            result={"response": body} if body is not None else None,
                            error=str(error),
                        )
                    except (ValueError, TypeError, KeyError, AssertionError, RuntimeError, httpx.HTTPError) as error:
                        await state.finish(
                            event_id,
                            "error",
                            result={"response": body} if body is not None else None,
                            error=f"{type(error).__name__}: {error}",
                        )
                    if time.monotonic() - last_progress >= 10:
                        last_progress = time.monotonic()
                        counts = await state.counts()
                        logger.info(f"Regeneration progress: {counts}; http={stats}")

            workers = [asyncio.create_task(worker(index % len(server.urls))) for index in range(concurrency)]
            generation = asyncio.gather(*workers)
            monitor = asyncio.create_task(server.monitor())
            loop_monitor = asyncio.create_task(_monitor_loop_delay())
            try:
                done, _ = await asyncio.wait((generation, monitor), return_when=asyncio.FIRST_COMPLETED)
                if monitor in done:
                    await monitor
                    raise GenerationServerError("Target engine monitor stopped unexpectedly")
                await generation
                await server.check_health()
                if stats["deferred"]:
                    raise GenerationServerError(
                        f"Target requests exhausted retries for {stats['deferred']} events; "
                        "successful results are saved; set data_preparation.resume=true to continue"
                    )
            finally:
                for task in workers:
                    task.cancel()
                monitor.cancel()
                loop_monitor.cancel()
                await asyncio.gather(*workers, generation, monitor, loop_monitor, return_exceptions=True)
                logger.info(f"Regeneration HTTP summary: {stats}")
        report = await state.export()
        logger.info(f"Regeneration completed: {report}")
        return report
