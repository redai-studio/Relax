# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import math
import subprocess
from copy import deepcopy
from typing import TYPE_CHECKING

from relax.utils import tracking_utils
from relax.utils.logging_utils import get_logger
from relax.utils.metrics.metric_utils import compute_rollout_step
from relax.utils.timer import Timer


if TYPE_CHECKING:
    from argparse import Namespace

    from torch.distributed import ProcessGroup

    from relax.utils.training.flops_counter import FlopsCounter


logger = get_logger(__name__)


def _local_npu_cards(device_ids: set[str]) -> int | None:
    """Map Ray's host logic IDs to physical cards, independent of rank order and visibility masks."""
    from relax.utils.device import device_module

    if len(device_ids) == 1:
        return 1
    try:
        if not device_module.get_device_properties().name.startswith("Ascend910_93"):
            return len(device_ids)
        output = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=5)
        # NPU ID, Chip ID, Chip Logic ID, Chip Phy-ID, Chip Name. Ignore MCU rows.
        cards = {}
        for line in output.splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0].isdigit() and fields[2].isdigit():
                cards[fields[2]] = fields[0]
        return len({cards[device] for device in device_ids})
    except (AttributeError, KeyError, OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning("Cannot resolve NPU placement for %s, omitting per-card rates: %s", device_ids, exc)
        return None


def count_training_npu_cards(group: ProcessGroup, node: str, device_id: str) -> int | None:
    """Count the training group's cards once at startup, querying topology on one rank per node."""
    import torch.distributed as dist

    world_size = dist.get_world_size(group)
    placements = [("", "")] * world_size
    dist.all_gather_object(placements, (node, device_id), group=group)
    local = {rank: device for rank, (host, device) in enumerate(placements) if host == node}
    count = _local_npu_cards(set(local.values())) if dist.get_rank(group) == min(local) else 0
    counts: list[int | None] = [None] * world_size
    dist.all_gather_object(counts, count, group=group)
    return None if None in counts else sum(n for n in counts if n is not None)


def log_perf_data_raw(
    rollout_id: int,
    args: Namespace,
    is_primary_rank: bool,
    flops_counter: FlopsCounter | None = None,
    world_size: int = 1,
    extra_metrics: dict[str, float] | None = None,
) -> None:
    timer_instance = Timer()
    log_dict_raw = deepcopy(timer_instance.log_dict())
    timer_instance.reset()
    head_projection_tokens = getattr(timer_instance, "head_projection_tokens", None)
    timer_instance.head_projection_tokens = None

    if not is_primary_rank:
        return

    log_dict = {f"perf/{key}_time": val for key, val in log_dict_raw.items()}

    # Pure compute = total train − stream-wait. stream_wait ≈ 0 → rollout sufficient;
    # large → generation-bound. Absent on non-streaming paths → treated as 0.
    if "perf/actor_train_time" in log_dict:
        _stream_wait = log_dict.get("perf/actor_train_stream_wait_time", 0.0)
        log_dict["perf/actor_train_compute_time"] = max(log_dict["perf/actor_train_time"] - _stream_wait, 0.0)

    if timer_instance.seq_lens:
        log_dict["perf/actor_train_tokens"] = sum(timer_instance.seq_lens)

    if log_dict.get("perf/actor_train_time", 0) > 0 and timer_instance.seq_lens:
        log_dict["perf/actor_train_tok_per_s"] = sum(timer_instance.seq_lens) / log_dict["perf/actor_train_time"]

    per_gpu_tflops: float | None = None
    if ("perf/actor_train_time" in log_dict) and (flops_counter is not None):
        # MFU is best-effort: unsupported model configs must skip tflops/mfu, not abort training.
        try:
            seq_lens = timer_instance.seq_lens
            images_seqlens = getattr(timer_instance, "images_seqlens", None) or None
            audio_seqlens = getattr(timer_instance, "audio_seqlens", None) or None
            estimate_kwargs = dict(
                batch_seqlens=seq_lens,
                delta_time=1.0,
                images_seqlens=images_seqlens,
                has_image_inputs=getattr(timer_instance, "has_image_inputs", False),
                audio_seqlens=audio_seqlens,
                image_grid_thw=getattr(timer_instance, "image_grid_thw", None),
                # Freeze regexes match one backend's parameter names; the
                # estimator audits them against that backend's spellings only.
                train_backend=getattr(args, "train_backend", None),
                megatron_to_hf_mode=getattr(args, "megatron_to_hf_mode", None),
                freeze_vision_model=args.freeze_vision_model,
                freeze_vision_projection=args.freeze_vision_projection,
                freeze_language_model=args.freeze_language_model,
                lora_rank=args.lora_rank,
                lora_scope=getattr(args, "lora_scope", "all"),
                lora_target_modules=getattr(args, "lora_target_modules", None),
                freeze_params_name_list=args.freeze_params_name_list,
                disable_qwen_ple=getattr(args, "disable_qwen_ple", False),
                only_train_params_name_list=args.only_train_params_name_list,
                qsa_indexer_loss_coeff=getattr(args, "qsa_indexer_loss_coeff", 0.0),
            )
            for name in ("enable_mtp_training", "mtp_num_layers", "mtp_detach_paths", "mtp_only_training"):
                if hasattr(args, name):
                    estimate_kwargs[name] = getattr(args, name)
            resolved_vision_freeze = getattr(flops_counter, "vision_freeze_state", None)
            if resolved_vision_freeze is not None:
                # Actual post-freeze vision scopes from the backend that
                # applied the policy; the estimator certifies vision freezes
                # from this state instead of reconstructing regex semantics.
                estimate_kwargs["resolved_vision_freeze"] = tuple(resolved_vision_freeze)
            resolved_ple_freeze = getattr(flops_counter, "ple_freeze_state", None)
            if resolved_ple_freeze is not None:
                # Actual post-build PLE state: without VP the build
                # force-freezes the n-gram lookup table, which the freeze
                # regexes do not describe.
                estimate_kwargs["resolved_ple_freeze"] = tuple(resolved_ple_freeze)
            resolved_mtp_state = getattr(flops_counter, "mtp_state", None)
            if resolved_mtp_state:
                # The backend's effective MTP recipe (e.g. Turbo trains it
                # from the YAML config) overrides the shared args-side flags.
                estimate_kwargs.update(dict(resolved_mtp_state))
            estimate_kwargs.update(head_projection_tokens or {})
            estimated_tflops, peak_tflops = flops_counter.estimate(**estimate_kwargs)
        except Exception as e:  # perf metrics are advisory
            logger.warning(
                f"perf {rollout_id}: FLOPS/MFU estimation failed ({type(e).__name__}: {e}); skipping tflops/mfu"
            )
            estimated_tflops, peak_tflops = None, float("inf")

        if estimated_tflops is not None:
            # estimated_tflops is total fwd+bwd TFLOPS at delta_time=1 => raw TFLOPS count
            # Normalize to per-GPU
            per_gpu_tflops = estimated_tflops / world_size

            infer_timers = ("log_probs", "ref_log_probs")
            if any(log_dict.get(f"perf/{name}_time", 0) > 0 for name in infer_timers):
                # Frozen encoders still run during inference: train / 3 is wrong.
                inference_kwargs = {
                    key: value
                    for key, value in estimate_kwargs.items()
                    if key not in ("lm_head_tokens", "mtp_head_tokens")
                }
                forward_tflops, _ = flops_counter.estimate(**inference_kwargs, forward_only=True)
                if math.isfinite(forward_tflops):
                    for name in infer_timers:
                        elapsed = log_dict.get(f"perf/{name}_time", 0)
                        if elapsed > 0:
                            log_dict[f"perf/{name}_tflops"] = forward_tflops / world_size / elapsed

            if log_dict["perf/actor_train_time"] > 0 and math.isfinite(per_gpu_tflops):
                # Training includes fwd+bwd, use full 6N flops
                log_dict["perf/actor_train_tflops"] = per_gpu_tflops / log_dict["perf/actor_train_time"]

            # MFU = achieved_per_gpu_tflops / device_peak_tflops
            if math.isfinite(peak_tflops) and peak_tflops > 0:
                log_dict["perf/device_peak_tflops"] = peak_tflops
                if "perf/actor_train_tflops" in log_dict:
                    log_dict["perf/mfu/actor_train"] = log_dict["perf/actor_train_tflops"] / peak_tflops
                if "perf/log_probs_tflops" in log_dict:
                    log_dict["perf/mfu/actor_infer"] = log_dict["perf/log_probs_tflops"] / peak_tflops
                if "perf/ref_log_probs_tflops" in log_dict:
                    log_dict["perf/mfu/ref_infer"] = log_dict["perf/ref_log_probs_tflops"] / peak_tflops

    if "perf/train_wait_time" in log_dict and "perf/train_time" in log_dict:
        total_time = log_dict["perf/train_wait_time"] + log_dict["perf/train_time"]
        if total_time > 0:
            log_dict["perf/step_time"] = total_time
            if "perf/mfu/actor_train" in log_dict:
                # Same useful training work, amortized over the entire step including data waits.
                log_dict["perf/mfu/step"] = (
                    log_dict["perf/mfu/actor_train"] * log_dict["perf/actor_train_time"] / total_time
                )
            log_dict["perf/wait_time_ratio"] = log_dict["perf/train_wait_time"] / total_time
            if timer_instance.seq_lens:
                log_dict["perf/step_token_per_s"] = sum(timer_instance.seq_lens) / total_time
            response_lens = getattr(timer_instance, "response_lens", None)
            if response_lens:
                log_dict["perf/step_resp_token_per_s"] = sum(response_lens) / total_time

    # TFLOPS and the peak above are per logical device. Only token rates use physical cards.
    cards = getattr(args, "train_physical_cards", world_size)
    for name in ("actor_train_tok_per_s", "step_token_per_s", "step_resp_token_per_s"):
        if cards and f"perf/{name}" in log_dict:
            log_dict[f"perf/{name}_per_card"] = log_dict[f"perf/{name}"] / cards

    if extra_metrics:
        # Same call on purpose: with --use-metrics-service every tracking_utils.log is a synchronous
        # HTTP request on the training thread, so extra scalars must not add a request of their own.
        log_dict.update(extra_metrics)

    if (topology := getattr(getattr(args, "_sft_trial", None), "metrics", None)) is not None:
        topology.update(
            {key: value for key, value in log_dict.items() if isinstance(value, (float, int)) and math.isfinite(value)}
        )
    logger.info(f"perf {rollout_id}: {log_dict}")

    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    tracking_utils.log(args, log_dict, step_key="rollout/step")
