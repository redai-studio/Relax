# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Post-rollout GenRM scorer with rollout/genrm sleep-wake swap.

Enables verl-style "colocate mode" reward on Relax: rollout owns all GPUs
during generation (GenRM asleep), then this function fires once per rollout
batch to offload rollout, wake GenRM, batch-score all samples, and put GenRM
back to sleep.

Wire-up (in the training script):
  --rm-type dummy                        # inline reward is a no-op
  --defer-reward-to-post-process         # actor.update_weights skips GenRM onload
  --custom-reward-post-process-path <path to this file>

The task coordinator handles memory transitions before the hook scores each batch.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import httpx
import torch

from relax.engine.rewards.dapo_genrm import (
    MAX_ANSWER_LEN,
    _extract_answer,
    _format_messages,
)
from relax.utils.env import Envs
from relax.utils.genrm_client import ManagedGenRMClient
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_serve_url


logger = get_logger(__name__)


def _run_async(coro):
    """Run an async coroutine from a synchronous caller even when the calling
    thread already has a running event loop (Ray AsyncActor case).

    A fresh thread + fresh loop side-steps 'asyncio.run() cannot be called from
    a running event loop'.
    """
    with ThreadPoolExecutor(1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()


async def _score_one(client, url, question, ground_truth, predict_str):
    """Format short-circuit → judge call → loose parse.

    Mirrors dapo_genrm.async_compute_score_genrm but takes the httpx client as
    an argument so the whole batch shares one connection pool, and the pool is
    created fresh per post_process invocation (see _score_all).
    """
    answer_text = _extract_answer(predict_str)
    if answer_text is None:
        return 0.0
    if len(answer_text) > MAX_ANSWER_LEN:
        return 0.0
    messages = _format_messages(question, ground_truth, answer_text)
    try:
        resp = await client.post(url, json={"messages": messages})
        resp.raise_for_status()
        judge_response = resp.json().get("response", "")
    except Exception as e:
        raise RuntimeError("GenRM judge call failed") from e
    return _score_response(judge_response)


def _score_response(judge_response: str) -> float:
    prediction = judge_response.strip()
    if "Judgement:" in prediction:
        prediction = prediction.split("Judgement:")[-1].strip()
    head = prediction[:16]
    if "1" in head:
        return 1.0
    return 0.0


async def _score_managed(args, samples) -> list[float]:
    scores = [0.0] * len(samples)
    requests = []
    for index, sample in enumerate(samples):
        answer = _extract_answer(sample.response)
        if answer is None or len(answer) > MAX_ANSWER_LEN:
            continue
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        question = metadata.get("question", getattr(sample, "prompt", ""))
        ground_truth = metadata.get("label", getattr(sample, "label", ""))
        requests.append((index, _format_messages(question, ground_truth, answer)))

    async with httpx.AsyncClient(timeout=1800.0) as client:
        scorer = ManagedGenRMClient(args, http_client=client)
        capacity = Envs.GENRM_SERVE_MAX_ONGOING_REQUESTS
        for start in range(0, len(requests), capacity):
            batch = requests[start : start + capacity]
            responses = await scorer.generate_batch([messages for _, messages in batch])
            for (index, _), response in zip(batch, responses, strict=True):
                if isinstance(response, BaseException):
                    if isinstance(response, Exception):
                        raise RuntimeError("GenRM judge call failed") from response
                    raise response
                scores[index] = _score_response(response)
    return scores


async def _score_all(samples):
    # Build a fresh AsyncClient inside the new event loop each call. Do NOT
    # reuse relax.utils.genrm_client.get_genrm_client()'s singleton: it binds
    # its httpx.AsyncClient transport to the loop it was first created on,
    # and our _run_async spins up a new loop per invocation, so any reuse of
    # the old client raises "TCPTransport closed: the handler is closed".
    url = f"{get_serve_url('genrm').rstrip('/')}/generate"
    async with httpx.AsyncClient(timeout=1800.0) as client:
        tasks = []
        for s in samples:
            metadata = s.metadata if isinstance(s.metadata, dict) else {}
            question = metadata.get("question", getattr(s, "prompt", ""))
            ground_truth = metadata.get("label", getattr(s, "label", ""))
            tasks.append(_score_one(client, url, question, ground_truth, s.response))
        return await asyncio.gather(*tasks)


def _grpo_normalize(args, raw_rewards):
    """Replicates the default group normalization in
    relax.utils.utils.post_process_rewards.

    Which algorithms normalize, and which of those also divide by the group
    standard deviation, comes from the algorithm registry rather than from a
    copy of the whitelist — a copy would silently go stale the next time an
    algorithm is added.

    The gate names the two normalizers this function actually reimplements
    rather than asking ``spec.is_group_normalized``: that property would also be
    true of a future normalizer computing something else entirely, and this
    reimplementation would then silently diverge from it. Naming normalizers
    keeps it registry-driven -- a new algorithm reusing either one is covered
    for free, and a genuinely new normalizer is exactly the case where a human
    needs to look at this function.
    """
    from relax.algorithms import get_algorithm

    spec = get_algorithm(args.advantage_estimator)
    if spec.reward_normalizer not in ("group_mean", "group_mean_std") or not args.rewards_normalization:
        return raw_rewards
    rewards = torch.tensor(raw_rewards, dtype=torch.float)
    if rewards.shape[-1] == args.n_samples_per_prompt * args.rollout_batch_size:
        rewards = rewards.reshape(-1, args.n_samples_per_prompt)
    else:
        rewards = rewards.view(-1, rewards.shape[-1])
    mean = rewards.mean(dim=-1, keepdim=True)
    rewards = rewards - mean
    if spec.reward_normalizer == "group_mean_std" and args.grpo_std_normalization:
        std = rewards.std(dim=-1, keepdim=True)
        rewards = rewards / (std + 1e-6)
    return rewards.flatten().tolist()


def custom_reward_post_process(args, samples):
    """Score and normalize a rollout batch in the active GenRM phase."""
    # Flatten if grouped
    if samples and isinstance(samples[0], list):
        flat_samples = [s for group in samples for s in group]
    else:
        flat_samples = list(samples)

    if not getattr(args, "_managed_genrm_scoring_phase", False):
        raise RuntimeError("GenRM batch scoring must run inside the task inference scoring phase")
    if getattr(args, "_genrm_managers", None):
        raw_rewards = _run_async(_score_managed(args, flat_samples))
    else:
        raw_rewards = _run_async(_score_all(flat_samples))

    reward_key = getattr(args, "reward_key", None)
    for sample, score in zip(flat_samples, raw_rewards, strict=True):
        sample.reward = {reward_key: score} if reward_key else score

    return _grpo_normalize(args, raw_rewards)


# Opt into coordinator-owned memory transitions for deferred scoring.
custom_reward_post_process.managed_genrm_scoring = True
