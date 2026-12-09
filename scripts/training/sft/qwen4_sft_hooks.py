# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""MoE startup warmup and scoped ATen settings for the 64-GPU SFT recipe."""

import socket
from argparse import Namespace
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from typing import Any


_PENDING_SCOPE = "_relax_qwen4_sft_pending_scope"
_MOE_WARMED = "_relax_qwen4_sft_moe_warmed"


def _exercise_permutation(device: Any) -> None:
    import torch
    from megatron.core.transformer.moe.moe_utils import permute, unpermute

    tokens = torch.ones((4096, 2048), dtype=torch.bfloat16, device=device, requires_grad=True)
    route = (torch.arange(4096, device=device)[:, None] + torch.arange(8, device=device)) % 256
    mask = torch.zeros((4096, 256), dtype=torch.bool, device=device).scatter_(1, route, True)
    probs = mask.float().mul_(1.0 / 8).requires_grad_()
    permuted, permuted_probs, row_map, _, _ = permute(tokens, mask, probs=probs, num_out_tokens=4096 * 8, fused=True)
    # Training has applied routing probabilities before unpermute.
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

    tokens = torch.ones((4096, 2048), dtype=torch.bfloat16, device=device, requires_grad=True)
    splits = torch.full((8,), 512, dtype=torch.int32, device=device)
    order = torch.arange(7, -1, -1, dtype=torch.int32, device=device)
    probs = torch.ones((4096,), dtype=torch.float32, device=device, requires_grad=True) if with_probs else None
    sorted_tokens, sorted_probs = sort_chunks_by_idxs(tokens, splits, order, probs=probs, fused=True)
    outputs = (sorted_tokens, sorted_probs) if with_probs else (sorted_tokens,)
    inputs = (tokens, probs) if with_probs else (tokens,)
    torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=tuple(torch.ones_like(out, memory_format=torch.contiguous_format) for out in outputs),
    )


def _warm_local_permutations() -> None:
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    # Exercise the same six TE permutation keys as training, without consuming its RNG.
    with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]), torch.enable_grad():
        _exercise_permutation(device)
        _exercise_chunk_sort(device, with_probs=True)
        _exercise_chunk_sort(device, with_probs=False)
        torch.cuda.synchronize(device)


def _warm_moe_permutations(args: Namespace) -> None:
    import torch.distributed as dist
    import triton

    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.logging_utils import get_logger

    group = get_gloo_group()
    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)

    def gather(value: Any) -> list[Any]:
        rows = [None] * world_size
        dist.all_gather_object(rows, value, group=group)
        return rows

    def check_errors(errors: list[str | None]) -> None:
        failures = [f"rank {i}: {error}" for i, error in enumerate(errors) if error is not None]
        if failures:
            raise RuntimeError("Qwen4 MoE warmup failed: " + " | ".join(failures))

    identity, error = None, None
    try:
        if (args.hidden_size, args.num_experts, args.moe_router_topk) != (2048, 256, 8):
            raise ValueError("Qwen4 MoE warmup requires hidden size 2048, 256 experts and top-k 8")
        if not args.moe_permute_fusion or args.overlap_param_gather:
            raise ValueError("Qwen4 MoE warmup requires fused permutation and synchronous parameter gather")
        if not triton.knobs.autotuning.cache:
            raise ValueError("Qwen4 MoE warmup requires TRITON_CACHE_AUTOTUNING=1 at process startup")
        cache_dir = Path(triton.knobs.cache.dir)
        if not cache_dir.is_absolute():
            raise ValueError("Qwen4 MoE warmup requires an absolute Triton cache directory")
        identity = (socket.gethostname(), str(cache_dir.resolve()))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    nodes = gather((identity, error))
    check_errors([message for _, message in nodes])
    # One rank per host/cache tunes; peers use the resulting on-disk cache on first use.
    leader = next(member for member, (node, _) in enumerate(nodes) if node == identity)
    error = None
    if rank == leader:
        try:
            _warm_local_permutations()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    check_errors(gather(error))
    if rank == 0:
        get_logger(__name__).info("Qwen4 MoE permutation warmup completed across %s ranks", world_size)


class _ForwardBackwardScope:
    def __init__(self, scheduler: Any) -> None:
        import torch

        from relax.backends.megatron import model as model_backend

        self.cleanup = ExitStack()
        setattr(scheduler, _PENDING_SCOPE, self)
        self.cleanup.callback(delattr, scheduler, _PENDING_SCOPE)
        factory_cleanup = self.cleanup.enter_context(ExitStack())
        original = model_backend.get_forward_backward_func
        factory_cleanup.callback(setattr, model_backend, "get_forward_backward_func", original)

        @wraps(original)
        def get_schedule(*args: Any, **kwargs: Any) -> Any:
            factory_cleanup.close()
            try:
                schedule = original(*args, **kwargs)
            except BaseException:
                self.cleanup.close()
                raise

            @wraps(schedule)
            def run(*args: Any, **kwargs: Any) -> Any:
                try:
                    if kwargs.get("forward_only") is not False:
                        raise RuntimeError("Qwen4 SFT hook requires a forward/backward training schedule")
                    with ExitStack() as settings:
                        settings.callback(
                            torch.use_deterministic_algorithms,
                            torch.are_deterministic_algorithms_enabled(),
                            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                        )
                        torch.use_deterministic_algorithms(True, warn_only=False)
                        settings.callback(
                            setattr,
                            torch.utils.deterministic,
                            "fill_uninitialized_memory",
                            torch.utils.deterministic.fill_uninitialized_memory,
                        )
                        torch.utils.deterministic.fill_uninitialized_memory = False
                        return schedule(*args, **kwargs)
                finally:
                    self.cleanup.close()

            return run

        model_backend.get_forward_backward_func = get_schedule


def before_train_step(
    args: Namespace,
    rollout_id: int,
    step_id: int,
    model: list[Any],
    optimizer: Any,
    scheduler: Any,
) -> None:
    """Warm once, then restore ATen settings before every optimizer update."""
    pending = getattr(scheduler, _PENDING_SCOPE, None)
    if pending is not None:
        pending.cleanup.close()
        raise RuntimeError("The previous Qwen4 SFT schedule did not execute")
    if args.deterministic_mode or (args.fully_async and args.use_dynamic_batch_size):
        raise ValueError("Qwen4 SFT hook requires the native schedule without Megatron deterministic_mode")
    if not getattr(scheduler, _MOE_WARMED, False):
        _warm_moe_permutations(args)
        setattr(scheduler, _MOE_WARMED, True)
    _ForwardBackwardScope(scheduler)
