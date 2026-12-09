# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Warm the six TE MoE permutation keys used by this Qwen4 SFT recipe."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from argparse import Namespace
from pathlib import Path
from time import monotonic
from typing import Any


_TOKENS = 4096
_HIDDEN = 2048
_EXPERTS = 256
_TOPK = 8
_BF16 = "torch.bfloat16"
_FP32 = "torch.float32"
_I32 = "torch.int32"
_PLAIN_KEY = (_HIDDEN, _BF16, _I32, _BF16, _BF16)
_PERMUTE_PROB_KEY = (_HIDDEN, _BF16, _I32, _FP32, _BF16, _FP32, _BF16, _FP32)
_SORT_PROB_KEY = (_HIDDEN, _BF16, _I32, _FP32, _BF16, _BF16, _FP32)
_EXPECTED_KEYS = {
    "_permute_kernel": (_PLAIN_KEY, _PERMUTE_PROB_KEY),
    "_unpermute_kernel": (_PLAIN_KEY, _PERMUTE_PROB_KEY),
    "_sort_chunks_by_map_kernel": (_PLAIN_KEY, _SORT_PROB_KEY),
}


def _exercise_permutation(device: Any) -> None:
    import torch
    from megatron.core.transformer.moe.moe_utils import permute, unpermute

    tokens = torch.ones((_TOKENS, _HIDDEN), dtype=torch.bfloat16, device=device, requires_grad=True)
    route = (torch.arange(_TOKENS, device=device)[:, None] + torch.arange(_TOPK, device=device)) % _EXPERTS
    mask = torch.zeros((_TOKENS, _EXPERTS), dtype=torch.bool, device=device).scatter_(1, route, True)
    probs = mask.float().mul_(1.0 / _TOPK).requires_grad_()
    permuted, permuted_probs, row_map, _, _ = permute(
        tokens, mask, probs=probs, num_out_tokens=_TOKENS * _TOPK, fused=True
    )
    # The training dispatcher has already applied probs before unpermute.
    # Passing merging probs here would tune a separate backward kernel.
    restored = unpermute(permuted, row_map, tokens.shape, fused=True)
    del permuted
    outputs = (restored, permuted_probs)
    torch.autograd.grad(
        outputs,
        (tokens, probs),
        grad_outputs=tuple(torch.ones_like(out, memory_format=torch.contiguous_format) for out in outputs),
    )


def _exercise_chunk_sort(device: Any, with_probs: bool) -> None:
    import torch
    from megatron.core.transformer.moe.moe_utils import sort_chunks_by_idxs

    tokens = torch.ones((_TOKENS, _HIDDEN), dtype=torch.bfloat16, device=device, requires_grad=True)
    splits = torch.full((8,), _TOKENS // 8, dtype=torch.int32, device=device)
    order = torch.arange(7, -1, -1, dtype=torch.int32, device=device)
    probs = torch.ones((_TOKENS,), dtype=torch.float32, device=device, requires_grad=True) if with_probs else None
    sorted_tokens, sorted_probs = sort_chunks_by_idxs(tokens, splits, order, probs=probs, fused=True)
    outputs = (sorted_tokens, sorted_probs) if with_probs else (sorted_tokens,)
    inputs = (tokens, probs) if with_probs else (tokens,)
    torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=tuple(torch.ones_like(out, memory_format=torch.contiguous_format) for out in outputs),
    )


def _read_cache_winner(path: Path, key: tuple[Any, ...]) -> dict[str, Any]:
    raw = path.read_bytes()
    result = json.loads(raw)
    timings = result["configs_timings"]
    if tuple(result["key"]) != key or not timings:
        raise RuntimeError(f"Unexpected MoE autotune key or timings in {path}")
    winner, _ = min(timings, key=lambda item: item[1])
    return {"path": str(path), "key": list(key), "sha256": hashlib.sha256(raw).hexdigest(), "winner": winner}


def _cache_receipts(cache_dir: Path) -> list[dict[str, Any]]:
    from transformer_engine.common.triton import permutation
    from triton import Config
    from triton._C.libtriton import get_cache_invalidating_env_vars
    from triton.compiler.compiler import make_backend
    from triton.runtime.cache import get_cache_manager, triton_key
    from triton.runtime.driver import driver
    from triton.runtime.jit import JITFunction

    target = make_backend(driver.active.get_current_target()).hash()
    env = str(sorted(get_cache_invalidating_env_vars().items()))
    receipts = []
    for name, keys in _EXPECTED_KEYS.items():
        tuner = getattr(permutation, name)
        if tuner.keys != ["hidden_size"] or not tuner.cache_results or any(c.pre_hook for c in tuner.configs):
            raise RuntimeError(f"Unsupported autotune cache behavior for {name}")
        fn = tuner.fn
        while not isinstance(fn, JITFunction):
            fn = fn.fn
        for key in keys:
            # Triton 3.7.1 Autotuner.check_disk_cache uses these components.
            # TE's three decorators keep the full config list (no pruning).
            items = [triton_key(), target, fn.cache_key, env, str(key), *map(str, tuner.configs)]
            digest = hashlib.sha256("-".join(items).encode()).hexdigest()
            file = get_cache_manager(digest).get_file(f"{fn.__name__}.autotune.json")
            if key not in tuner.cache or file is None:
                raise RuntimeError(f"No in-process winner and matching disk cache for {name} {key}")
            path = Path(file).resolve(strict=True)
            if not path.is_relative_to(cache_dir):
                raise RuntimeError(f"MoE autotune cache path is outside the effective cache directory: {path}")
            receipt = _read_cache_winner(path, key)
            if str(Config(**receipt["winner"])) != str(tuner.cache[key]):
                raise RuntimeError(f"Leader's in-process winner differs from the disk cache for {name} {key}")
            receipts.append({"kernel": name, **receipt})
    return receipts


def _warm_leader(cache_dir: Path) -> dict[str, Any]:
    import torch

    start = monotonic()
    index = torch.cuda.current_device()
    device = torch.device("cuda", index)
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    try:
        with torch.cuda.device(device), torch.random.fork_rng(devices=[index]), torch.enable_grad():
            _exercise_permutation(device)
            _exercise_chunk_sort(device, with_probs=True)
            _exercise_chunk_sort(device, with_probs=False)
            torch.cuda.synchronize(device)
    finally:
        cpu_equal = torch.equal(cpu_rng, torch.random.get_rng_state())
        cuda_equal = torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
        if not cpu_equal or not cuda_equal:
            raise RuntimeError("Qwen4 MoE warmup changed CPU or local CUDA RNG state")
    return {
        "cache": _cache_receipts(cache_dir),
        "elapsed_seconds": monotonic() - start,
        "cpu_rng_unchanged": cpu_equal,
        "cuda_rng_unchanged": cuda_equal,
    }


def _verify_local_winners(receipts: list[dict[str, Any]]) -> None:
    from transformer_engine.common.triton import permutation
    from triton import Config

    for expected in receipts:
        key = tuple(expected["key"])
        observed = _read_cache_winner(Path(expected["path"]), key)
        if observed != {name: value for name, value in expected.items() if name != "kernel"}:
            raise RuntimeError(f"Peer sees a different MoE autotune result: {expected['path']}")
        tuner = getattr(permutation, expected["kernel"])
        cached = tuner.cache.get(key)
        if cached is not None and str(cached) != str(Config(**expected["winner"])):
            raise RuntimeError(f"Peer already holds a different in-process MoE autotune winner: {expected['path']}")


def warm_moe_permutations(args: Namespace, rollout_id: int, step_id: int) -> None:
    import torch.distributed as dist
    import triton

    from relax.utils.distributed_utils import get_gloo_group

    group = get_gloo_group()
    rank = dist.get_rank(group=group)

    def gather(value: Any) -> list[Any]:
        rows = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(rows, value, group=group)
        return rows

    def check_errors(errors: list[str | None]) -> None:
        failures = [f"rank {i}: {message}" for i, message in enumerate(errors) if message is not None]
        if failures:
            raise RuntimeError("Qwen4 MoE warmup failed: " + " | ".join(failures))

    error = None
    node = None
    try:
        if (args.hidden_size, args.num_experts, args.moe_router_topk) != (_HIDDEN, _EXPERTS, _TOPK):
            raise ValueError("Qwen4 MoE warmup requires hidden size 2048, 256 experts, and router top-k 8")
        if not args.moe_permute_fusion or args.overlap_param_gather:
            raise ValueError("Qwen4 MoE warmup requires fused permutation and no overlapped parameter gather")
        if not triton.knobs.autotuning.cache:
            raise ValueError("Qwen4 MoE warmup requires TRITON_CACHE_AUTOTUNING=1 at process startup")
        cache_dir = Path(triton.knobs.cache.dir)
        trace_dir = Path(os.environ["QWEN4_SFT_GATE_WARMUP_DIR"])
        if not cache_dir.is_absolute() or not trace_dir.is_absolute() or trace_dir.is_symlink():
            raise ValueError("Qwen4 MoE warmup requires absolute cache and receipt directories")
        cache_dir = cache_dir.resolve()
        receipt_file = trace_dir / f"moe-warmup-rank-{rank:02d}.json"
        if receipt_file.exists() or receipt_file.is_symlink():
            raise FileExistsError(f"Qwen4 MoE warmup receipt already exists: {receipt_file}")
        node = (socket.gethostname(), str(cache_dir))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    nodes = gather((node, error))
    check_errors([message for _, message in nodes])
    leader = next(member for member, (identity, _) in enumerate(nodes) if identity == node)

    result, error = None, None
    if rank == leader:
        try:
            result = _warm_leader(cache_dir)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    results = gather((result, error))
    check_errors([message for _, message in results])

    error = None
    try:
        result = results[leader][0]
        _verify_local_winners(result["cache"])
        if Path(triton.knobs.cache.dir).resolve() != cache_dir:
            raise RuntimeError("The effective Triton cache directory changed during MoE warmup")
        trace_dir.mkdir(parents=True, exist_ok=True)
        receipt = {
            "rank": rank,
            "host": node[0],
            "leader_rank": leader,
            "ran_cuda_warmup": rank == leader,
            "rollout_id": rollout_id,
            "step_id": step_id,
            "triton_cache_dir": str(cache_dir),
            "leader_result": result,
        }
        with receipt_file.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    check_errors(gather(error))
