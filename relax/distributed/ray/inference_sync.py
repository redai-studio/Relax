# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Coordinate inference peers once per model version, outside training
ranks."""

import time
from argparse import Namespace
from collections.abc import Callable
from typing import Any

import requests

from relax.distributed.settlement import wait_all
from relax.engine.rollout.eval_overlap import requires_eval_barrier
from relax.engine.sft.runtime import is_offline_mode, overlaps_sft_step_tail
from relax.hot_tune.rollout import requires_weight_publication
from relax.utils import tracing
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_serve_url


logger = get_logger(__name__)


def _requires_rollout_ack(args: Namespace) -> bool:
    return (
        getattr(args, "inference_recovery", False) or requires_eval_barrier(args) or requires_weight_publication(args)
    )


def check_services_health(args: Namespace, *, managed: bool = False) -> tuple[bool, bool]:
    """Pause Rollout and select existing weight receivers for this version."""
    component_recovery = getattr(args, "inference_recovery", False)
    rollout_only = actor_fwd_only = False
    actor_fwd_absent = args.true_on_policy_mode
    # Check rollout service
    try:
        if managed:
            # Version publication owns rollout readiness. Do not enter
            # the legacy pause/recovery handshake.
            rollout_serve_url = None
        else:
            rollout_serve_url = get_serve_url("rollout")
        retry_deadline = None
        while rollout_serve_url is not None:
            request_timeout = args.rollout_http_timeout
            if retry_deadline is not None:
                request_timeout = retry_deadline - time.monotonic()
                if request_timeout <= 0:
                    raise requests.exceptions.Timeout("elastic scale-in fence did not clear")
            response = requests.get(
                f"{rollout_serve_url}/can_do_update_weight_for_async",
                timeout=request_timeout,
            )
            if getattr(response, "status_code", 200) == 503:
                if retry_deadline is None:
                    retry_deadline = time.monotonic() + max(float(args.rollout_http_timeout), 1.0)
                logger.warning("Elastic scale-in is draining; retrying before weight update.")
                time.sleep(min(1.0, max(0.0, retry_deadline - time.monotonic())))
                continue
            response.raise_for_status()
            # A successful non-503 response means the scale-in fence
            # has cleared. Do not let an earlier draining deadline
            # bound the normal readiness polling below.
            retry_deadline = None
            res = response.json()
            if res:
                if args.use_fault_tolerance and not component_recovery:
                    response = requests.get(f"{rollout_serve_url}/recover_rollout_engines")
                    response.raise_for_status()
                break
            else:
                time.sleep(1)
    except Exception as e:
        if _requires_rollout_ack(args):
            raise
        logger.warning(
            f"Error checking rollout service: {e}, maybe caused by rollout server failure. "
            "Will continue without rollout update for this step."
        )
        actor_fwd_only = True

    # Check actor_fwd service. Skip the probe when actor_fwd is
    # intentionally absent — either true_on_policy_mode (log_probs
    # recomputed inline by train forward) or hybrid mode (actor
    # handles forward via _switch_model, no separate service).
    if actor_fwd_absent or args.hybrid:
        rollout_only = True
    else:
        try:
            actor_fwd_serve_url = get_serve_url("actor_fwd")
            response = requests.get(f"{actor_fwd_serve_url}/get_step", timeout=args.rollout_http_timeout)
            response.raise_for_status()
        except Exception as e:
            if component_recovery:
                raise
            logger.warning(
                f"Error checking actor_fwd service: {e}, maybe caused by actor_fwd server failure. "
                "Will continue without actor_fwd update for this step."
            )
            rollout_only = True

    return rollout_only, actor_fwd_only


def wait_for_previous_eval(max_wait_seconds: int | None) -> None:
    """Wait for the existing Rollout evaluation before swapping its weights."""
    try:
        rollout_serve_url = get_serve_url("rollout")
        start_time = time.monotonic()
        # Bound each long poll so a dead peer is still detected.
        params = {"wait_seconds": 5}
        while True:
            response = requests.get(f"{rollout_serve_url}/is_eval_done", params=params, timeout=10)
            response.raise_for_status()
            status = response.json()
            done = status.get("done", True) if max_wait_seconds is not None else status.get("done")
            if max_wait_seconds is None and not isinstance(done, bool):
                raise ValueError("Invalid evaluation status")
            if done:
                break
            elapsed = time.monotonic() - start_time
            if max_wait_seconds is not None and elapsed >= max_wait_seconds:
                logger.warning(
                    f"Timed out waiting for previous evaluation after {elapsed:.1f}s "
                    f"(max_wait_seconds={max_wait_seconds}), proceeding with weight update."
                )
                break
            logger.info("Waiting for previous evaluation to finish before updating weights...")
    except Exception as e:
        if max_wait_seconds is None:
            raise
        logger.warning(f"Error checking eval status: {e}, proceeding with weight update.")


def _end_rollout_update(config: Namespace, step: int, *, managed: bool) -> None:
    if managed:
        return
    try:
        response = requests.get(f"{get_serve_url('rollout')}/end_update_weight", timeout=config.rollout_http_timeout)
        response.raise_for_status()
    except Exception as exc:
        if _requires_rollout_ack(config):
            raise
        logger.warning(f"Error ending update weight for rollout_id {step}: {exc}")


def _evaluate_rollout(config: Namespace, step: int, *, asynchronous: bool, managed: bool) -> None:
    try:
        rollout_url = get_serve_url("rollout")
        try:
            # Hybrid only schedules evaluation here. A stuck HTTP call would also block publication.
            options = {"timeout": config.rollout_http_timeout} if requires_weight_publication(config) else {}
            response = requests.get(f"{rollout_url}/evaluate", params={"train_step": step}, **options)
            response.raise_for_status()
        except Exception as exc:
            if requires_eval_barrier(config):
                raise
            logger.warning(f"Error during actor post-train evaluation for rollout_id {step}: {exc}")
    finally:
        if asynchronous:
            _end_rollout_update(config, step, managed=managed)


def complete_inference_step(
    config: Namespace,
    train_group: Any,
    step: int,
    *,
    has_rollout: bool,
    managed: bool,
    settle: Callable[[list], list] = wait_all,
) -> bool:
    """Coordinate post-training stages and report whether rollout received
    weights."""
    if is_offline_mode(config):
        if not overlaps_sft_step_tail(config):
            settle(train_group.async_inference_call("finish_training_metrics", step))
            settle(train_group.async_inference_call("evaluate_after_training", step))
        return False
    if not has_rollout or config.debug_train_only or config.debug_rollout_only:
        settle(train_group.async_inference_call("finish_training_metrics", step))
        return False
    asynchronous = config.fully_async or config.hybrid
    # Never swap the model underneath an overlapping evaluation.
    strict_eval = requires_eval_barrier(config)
    eval_timeout = None if strict_eval else 1800
    # Without offload the Actor can consume the partition before Rollout
    # finishes its own evaluation barrier.
    if asynchronous or (strict_eval and not config.offload_rollout):
        wait_for_previous_eval(eval_timeout)
    if asynchronous:
        started = time.monotonic()
        rollout_only, actor_fwd_only = check_services_health(config, managed=managed)
        settle(train_group.async_inference_call("record_inference_wait", time.monotonic() - started))
        if config.hybrid and actor_fwd_only:
            _end_rollout_update(config, step, managed=managed)
            settle(train_group.async_inference_call("finish_training_metrics", step))
            return False
    trace_options = {"trace_headers": tracing.current_headers()} if tracing.enabled() else {}
    if config.fully_async and not config.hybrid:
        refs = train_group.async_update_weights_fully_async(
            step, rollout_only=rollout_only, actor_fwd_only=actor_fwd_only, **trace_options
        )
    else:
        if tracing.enabled():
            trace_options["trace_step"] = step
        refs = train_group.async_update_weights(**trace_options)
    settle_weights = wait_all if getattr(config, "inference_recovery", False) else settle
    settle_weights(refs)
    if not asynchronous:
        settle(train_group.async_inference_call("finish_training_metrics", step))
    _evaluate_rollout(config, step, asynchronous=asynchronous, managed=managed)
    if step + 1 == config.num_rollout:
        wait_for_previous_eval(eval_timeout)
    if asynchronous:
        settle(train_group.async_inference_call("finish_training_metrics", step))
    return not asynchronous or not actor_fwd_only
