# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Observe the native Qwen4 GRPO loss and stop all ranks on a single bit
mismatch.

The gate compares sampled-token log probabilities before backward. The model
and head fingerprints only localize differences and are never used as scores.
This recipe uses one update per rollout, TP1/CP2/PP1 and EP8.
"""

import hashlib
import json
import weakref
from collections import deque
from pathlib import Path

import qwen4_score_probe as score_probe
import torch
import torch.distributed as dist
import triton
import triton.language as tl


_ACTOR = None
_ACTIVE_THETA = None
_LAYER_FINISH = None


def _json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def audit_eval(rollout_id: int, args, data: dict, extra_metrics: dict | None = None) -> bool:
    """Record the original question IDs, rejecting partial evaluation
    results."""
    import pyarrow.parquet as pq

    completed = rollout_id + 1 if rollout_id else 0
    result = {}
    for dataset in args.eval_datasets:
        batch = data[dataset.name]
        rows = pq.read_table(dataset.path, columns=["id", "label"]).to_pylist()
        samples = batch["samples"]
        if not (len(rows) == batch["num_valid_prompts"] == batch["num_prompts"] == len(samples)):
            raise ValueError(f"Incomplete evaluation of {dataset.name} after {completed} updates")
        scores = {}
        for index, (row, sample, reward) in enumerate(zip(rows, samples, batch["rewards"], strict=True)):
            if sample.index != index or sample.label != row["label"] or reward not in (0, 1):
                raise ValueError(f"Invalid evaluation row {dataset.name}/{index}")
            scores[str(row["id"])] = reward
        if len(scores) != len(rows):
            raise ValueError(f"Duplicate question ID in {dataset.name}")
        result[dataset.name] = {"correct": sum(scores.values()), "count": len(scores), "scores": scores}
    _json(Path(args.save_debug_rollout_data).parent / f"eval-{completed}.json", result)
    return False


def _compare_scores(
    left: torch.Tensor, right: torch.Tensor, mask: torch.Tensor, *, allow_empty_shard: bool = False
) -> dict:
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError("Bitwise log-prob acceptance requires original F32 values")
    left, right, mask = (x.detach().reshape(-1).cpu().contiguous() for x in (left, right, mask))
    if left.shape != right.shape or left.shape != mask.shape or (not left.numel() and not allow_empty_shard):
        raise ValueError("Missing or misaligned log-prob coverage")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected binary valid-token mask")
    valid = mask.bool()
    if (
        (not valid.any() and not allow_empty_shard)
        or not torch.isfinite(left[valid]).all()
        or not torch.isfinite(right[valid]).all()
    ):
        raise ValueError("Empty or nonfinite valid log-probs")
    different = left.view(torch.int32) != right.view(torch.int32)
    return {
        "tokens": left.numel(),
        "valid_tokens": int(valid.sum()),
        "bit_mismatches": int((different & valid).sum()),
        "all_response_bit_mismatches": int(different.sum()),
        "max_abs": float((left[valid] - right[valid]).abs().max()) if valid.any() else 0.0,
        "coverage": "valid_tokens" if valid.any() else "empty_local_shard_requires_group_audit",
    }


# Fingerprints only localize a divergence. Acceptance always compares raw FP32 bits.
@triton.jit
def _mix_words(words, out, n, width, stride, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(words + (i // width) * stride + (i % width), i < n, other=0)
    # Mix position and bits before the modulo-2**32 reduction. No FP reductions.
    h = val.to(tl.uint32) ^ (i.to(tl.uint32) * 0x9E3779B1).to(tl.uint32)
    h = ((h ^ (h >> 16)) * 0x7FEB352D).to(tl.uint32)
    h = (h ^ (h >> 15)).to(tl.int32)
    tl.atomic_add(out + tile % 128, tl.sum(h, 0), sem="relaxed")


def _fingerprint(tensor: torch.Tensor, dst: torch.Tensor) -> None:
    # Use a view even for row-strided outputs. Never materialize contiguous activations.
    x = tensor.detach()
    if x.numel():
        words = x.view(torch.int32).view(-1, x.shape[-1] * x.element_size() // 4)
        if words.stride(1) != 1:
            raise ValueError(f"Unsupported word strides {words.stride()}")
        _mix_words[(triton.cdiv(words.numel(), 2048),)](
            words, dst, words.numel(), words.shape[1], words.stride(0), BLOCK=2048
        )


def _install_layer_witness(root: torch.nn.Module):
    global _ACTOR
    _ACTOR = weakref.ref(root)
    old = deque()
    stage_trace = None
    next_stage = 0
    live = current = None
    phase = None
    sequence = 0
    errors = []

    def begin(module, inputs, kwargs):
        nonlocal live, phase, sequence
        if live is not None or current is not None:
            errors.append("Overlapping model forwards")
        if module.training != phase:
            if not module.training and old:
                errors.append("Unconsumed Old microbatches at step boundary")
            phase, sequence = module.training, 0
        ids = kwargs.get("input_ids", inputs[0] if inputs else None)
        offsets = tuple(map(int, kwargs["packed_seq_params"].cu_seqlens_q_cpu))
        token_hash = hashlib.sha256(ids.detach().cpu().numpy().tobytes()).hexdigest()
        live = ((sequence, offsets, token_hash), {}, torch.zeros((512, 128), dtype=torch.int32, device=ids.device))
        sequence += 1

    @torch.no_grad()
    def mark(name, x):
        nonlocal stage_trace, next_stage
        if live is None or errors:
            return
        try:
            _, meta, buf = live
            if name in meta:
                raise ValueError(f"Repeated {name}")
            _fingerprint(x, buf[len(meta)])
            if name.endswith((".GDN.input", ".QSA.input", ".MoE.input")):
                stage = 2 * int(name[1:3]) + int(name.endswith(".MoE.input"))
                if stage != next_stage or x.ndim != 3 or x.shape[1:] != (1, 2048):
                    raise RuntimeError(f"Invalid layer input {stage} at {next_stage}: {x.shape}")
                if stage == 0:
                    stage_trace = torch.empty((len(x), 80, 2), device=x.device, dtype=torch.int32)
                stage_trace[:, stage].copy_(score_probe.row_bits(x[:, 0]))
                next_stage += 1
            meta[name] = (tuple(x.shape), str(x.dtype))
        except Exception as exc:
            errors.append(f"{name}: {exc!r}")

    def end(module, inputs, output):
        nonlocal live, current, stage_trace, next_stage
        identity, meta, buf = live
        score_probe.begin(module.training)
        # Store 16 bytes per boundary separately from the token-by-stage trace.
        cpu = buf[: len(meta)].cpu().numpy()
        values = {name: hashlib.blake2b(row, digest_size=16).hexdigest() for name, row in zip(meta, cpu)}
        if next_stage != 80:
            errors.append(f"Missing layer observations: {next_stage}/80")
        entry = (identity, meta, values, stage_trace.cpu() if next_stage == 80 else None)
        stage_trace, next_stage = None, 0
        if module.training:
            current = entry
        else:
            old.append(entry)
        live = None

    def attach(module, name):
        def enter(_, inputs, kwargs):
            if live is not None:
                mark(name + ".input", kwargs.get("hidden_states", inputs[0] if inputs else None))

        def leave(_, inputs, output):
            if live is not None:
                mark(name + ".output", output[0] if isinstance(output, tuple) else output)

        module.register_forward_pre_hook(enter, with_kwargs=True)
        module.register_forward_hook(leave)

    def router(name):
        def leave(_, inputs, output):
            if live is not None:
                mark(name + ".weights", output[0])
                mark(name + ".ids", output[1])

        return leave

    def selection(name):
        def enter(module, inputs, kwargs):
            if live is None:
                return
            sel = kwargs.get("qsa_selection")
            if sel is None:
                sel = getattr(module, "_selection", None)
            ids = getattr(sel, "selected_ids", None)
            if ids is None:
                ids = getattr(sel, "selected_bits", None)
            mark(name, ids)

        return enter

    def finish(mb, spans, count):
        nonlocal current
        if current is None or not old:
            raise RuntimeError("Missing Old/Grad pass")
        identity, meta, left, old_stage = old.popleft()
        other, right_meta, right, grad_stage = current
        current = None
        if identity != other or identity[0] != mb:
            errors.append("Mismatch in packed input ids, offsets or microbatch order")
        if list(meta.items()) != list(right_meta.items()) or len(meta) != 334:
            errors.append(f"Boundary coverage mismatch: Old={len(meta)}, Grad={len(right_meta)}")
        changed = [name for name in meta if left[name] != right.get(name)]

        def select(trace):
            rows = torch.cat([trace[a:b] for a, b in spans]) if spans else trace[:0]
            if rows.shape != (count, 80, 2):
                raise RuntimeError(f"CP2 trace coverage {rows.shape}, expected {count}")
            return rows

        stages = {} if errors else {"old": select(old_stage), "grad": select(grad_stage)}
        return stages, dict(
            micro_batch_index=mb,
            packed_identity=identity,
            boundaries=meta,
            old=left,
            grad=right,
            first_changed=next(iter(changed), None),
            changed=changed,
            errors=list(errors),
            scope="Old vs Grad in execution order; hashes can collide",
        )

    root.register_forward_pre_hook(begin, with_kwargs=True)
    root.register_forward_hook(end)
    for i, layer in enumerate(root.language_model.decoder.layers):
        label = f"l{i:02d}"
        attach(layer, label)
        if i == 1:
            attach(layer.per_layer_embedding, label + ".PLE")
        kind = "QSA" if i % 4 == 3 else "GDN"
        attach(layer.self_attention, label + "." + kind)
        if kind == "QSA":
            layer.self_attention.core_attention.register_forward_pre_hook(
                selection(label + ".QSA.selection"), with_kwargs=True
            )
        attach(layer.mlp, label + ".MoE")
        layer.mlp.router.register_forward_hook(router(label + ".MoE.router"))
    attach(root.language_model.decoder.final_layernorm, "final_mixer")
    return finish


def _guard_step(step, theta: int | None) -> None:
    if theta is None or step is None or step.actor_step_id != (theta, 0):
        raise ValueError("Missing native replay for the current single-update rollout")


@torch.no_grad()
def _capture_theta(root, folder, rank, ep_rank, step, buffers):
    """Failure only.

    No optimizer state, no replay, no collectives inside a rank.
    """
    from itertools import chain

    folder = folder / f"theta-{step}-evidence" / f"rank-{rank:04d}"
    folder.mkdir(parents=True, exist_ok=False)
    files, skip = [], []
    chunk = {}
    size = experts = 0

    def flush():
        nonlocal chunk, size
        if not chunk:
            return
        dst = folder / f"part-{len(files):04d}.pt"
        tmp = dst.with_suffix(".tmp")
        torch.save(chunk, tmp)
        tmp.replace(dst)
        files.append(dict(path=dst.name, bytes=size, tensors=list(chunk)))
        chunk, size = {}, 0

    for name, tensor in chain(root.named_parameters(), buffers):
        if ".mlp.experts." in "." + name:
            experts += 1
        elif rank:
            continue
        if name.endswith("ple_embedding.ngram_embedding.weight"):
            skip.append(name)
            continue
        # Avoid retaining any slice of a multi-gigabyte flat DDP storage.
        chunk[name] = tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        size += tensor.numel() * tensor.element_size()
        if size >= 256 << 20:
            flush()
    flush()
    _json(
        folder / "manifest.json",
        dict(
            rank=rank,
            ep_rank=ep_rank,
            theta=step,
            experts=experts,
            expert_offset=32 * ep_rank,
            frozen_from_original=skip,
            files=files,
        ),
    )


def _capture_failure(destination: Path) -> None:
    from megatron.core import mpu

    from relax.backends.megatron.weight_update.common import _named_buffers_for_weight_update

    root = _ACTOR()
    if root is None:
        raise RuntimeError("Failed to access the observed training model")
    _capture_theta(
        root,
        destination.parents[2],
        dist.get_rank(group=dist.group.WORLD),
        mpu.get_expert_model_parallel_rank(),
        _ACTIVE_THETA,
        _named_buffers_for_weight_update(root, True),
    )


def _check_before_update(record: dict, destination: Path, group: dist.ProcessGroup, witness=None, stages=None) -> None:
    # One PP stage and a DP-wide, equal number of microbatches in this recipe.
    status = {"error": record.get("error")}
    if not status["error"]:
        try:
            keys = ("old_vs_rollout", "grad_vs_rollout", "old_vs_grad")
            status.update(
                step=record["actor_step_id"],
                mb=record["micro_batch_index"],
                pair=record["cp_group_ranks"],
                valid=record["old_vs_grad"]["valid_tokens"],
                expected=sum(record["global_valid_tokens"]),
                dummy=record["is_dummy"],
                mismatches=[record[k]["all_response_bit_mismatches"] for k in keys],
                first_changed=record.get("first_changed"),
            )
        except Exception as exc:
            status["error"] = repr(exc)
    peers = [None] * dist.get_world_size(group)
    dist.all_gather_object(peers, status, group=group)
    errors = []
    for rank, data in enumerate(peers):
        if data["error"]:
            errors.append((rank, data["error"]))
        elif any(data["mismatches"]):
            errors.append((rank, data["mismatches"]))
    if not errors:
        if len(peers) != 8 or any((p["step"], p["mb"]) != (peers[0]["step"], peers[0]["mb"]) for p in peers):
            errors.append("Expected the same step and microbatch on eight ranks")
        for rank, data in enumerate(peers):
            pair = data["pair"]
            if (
                len(set(pair)) != 2
                or rank not in pair
                or any(i not in range(len(peers)) or peers[i]["pair"] != pair for i in pair)
                or sum(peers[i]["valid"] for i in pair) != data["expected"]
                or (not data["dummy"] and not data["expected"])
            ):
                errors.append((rank, "Incomplete CP2 coverage"))
    if not errors:
        return

    # All ranks preserve their own evidence, even when only a peer diverged.
    write_error = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if witness is not None:
            _json(destination.with_suffix(".layers.json"), witness)
        if stages and not destination.with_suffix(".stages.pt").exists():
            torch.save(stages, destination.with_suffix(".stages.pt"))
        _json(destination.with_suffix(".stop.json"), dict(errors=errors, ranks=peers))
        if any(status.get("mismatches", ())):
            try:
                detail = score_probe.first_difference(destination, record)
            except Exception as exc:
                detail = {"error": repr(exc)}
            _json(destination.with_suffix(".scores.json"), detail)
    except Exception as exc:
        write_error = repr(exc)
    if any(any(p.get("mismatches", ())) for p in peers):
        # All ranks enter only after the stop decision. No new collective here.
        try:
            _capture_failure(destination)
        except Exception as exc:
            write_error = f"{write_error}, weight evidence: {exc!r}"
    acks = [None] * len(peers)
    dist.all_gather_object(acks, write_error, group=group)
    raise RuntimeError(f"QWEN4_PRE_UPDATE_BITWISE_MISMATCH: {errors}; write errors={acks}; {destination}")


def policy_loss_guard(args, batch, logits, sum_of_sample_mean, *, lm_head_forward=None):
    from megatron.core import mpu

    from relax.backends.megatron.cp_utils import get_cp_local_loss_masks
    from relax.backends.megatron.loss import policy_loss_function
    from relax.models.qwen4.policy_scores import response_layout
    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.replay import capture

    step = capture.current_step()
    keys = ("old_log_probs", "log_probs")
    pre_error = None
    try:
        if (
            args.advantage_estimator != "grpo"
            or args.true_on_policy_mode
            or args.recompute_loss_function
            or args.use_rollout_logprobs
        ):
            raise ValueError("This observer qualifies the existing non-TOP, non-loss-checkpoint GRPO recipe")
        cp_size, cp_rank = mpu.get_context_parallel_world_size(), mpu.get_context_parallel_rank()
        if args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1 or cp_size != 2:
            raise ValueError("This observer qualifies TP1/CP2/PP1")
        if not torch.is_grad_enabled() or not logits.requires_grad:
            raise ValueError("Expected the actual grad-enabled actor forward")
        _guard_step(step, _ACTIVE_THETA)
        before = {k: step.tensors[k].numel() if k in step.tensors else 0 for k in keys}
        mb = int(batch["micro_batch_index"])
        mb_id = capture.format_micro_batch_id(mb)
        if mb_id in step.captured_micro_batch_ids:
            raise ValueError("Unexpected repeated loss invocation")
    except Exception as exc:
        pre_error = repr(exc)

    # Never replace, replay, or recompute policy scores in the observer.
    result = policy_loss_function(args, batch, logits, sum_of_sample_mean, lm_head_forward=lm_head_forward)
    destination = (
        Path(args.save_debug_train_data).parent
        / "pre-update-gate"
        / f"rollout-{_ACTIVE_THETA}-rank-{dist.get_rank(group=dist.group.WORLD):04d}"
        / f"mb-{batch.get('micro_batch_index', -1):04d}.json"
    )
    witness = stages = None
    record = {}
    try:
        if pre_error:
            raise RuntimeError(pre_error)
        folder = destination.parent
        folder.mkdir(parents=True, exist_ok=True)
        masks = get_cp_local_loss_masks(
            batch["total_lengths"],
            batch["response_lengths"],
            batch["loss_masks"],
            qkv_format="thd",
            padded_total_lengths=batch.get("padded_total_lengths"),
            dynamic_cp_size=cp_size,
            dynamic_cp_rank=cp_rank,
        )
        count = sum(mask.numel() for mask in masks)
        if capture.current_step() is not step or any(
            k not in step.tensors or step.tensors[k].numel() - before[k] != count for k in keys
        ):
            raise ValueError("Native loss did not capture exactly this microbatch")
        old, grad = (step.tensors[k][before[k] :] for k in keys)
        rollout = torch.cat(batch["rollout_log_probs"])
        mask = torch.cat(masks)
        spans, _, target_ranges = response_layout(
            batch["total_lengths"],
            batch["response_lengths"],
            batch.get("padded_total_lengths"),
            cp_size,
            cp_rank,
        )
        if destination.exists():
            raise FileExistsError(destination)
        rows = score_probe.finish(old, grad)
        torch.save(
            {
                **rows,
                "old": old.detach().cpu(),
                "grad": grad.detach().cpu(),
                "rollout": rollout.detach().cpu(),
                "mask": mask.detach().cpu(),
                "tokens": [x.detach().cpu() for x in batch["unconcat_tokens"]],
            },
            folder / f"{mb_id}.pt",
        )
        record = {
            "actor_step_id": list(step.actor_step_id),
            "micro_batch_index": mb,
            "grad_enabled": torch.is_grad_enabled(),
            "logits_requires_grad": logits.requires_grad,
            "model_output": "response_hidden_states" if lm_head_forward is not None else "response_logits",
            "old_vs_rollout": _compare_scores(old, rollout, mask, allow_empty_shard=cp_size > 1),
            "grad_vs_rollout": _compare_scores(grad, rollout, mask, allow_empty_shard=cp_size > 1),
            "old_vs_grad": _compare_scores(old, grad, mask, allow_empty_shard=cp_size > 1),
            "cp_rank": cp_rank,
            "cp_size": cp_size,
            "cp_group_ranks": dist.get_process_group_ranks(mpu.get_context_parallel_group()),
            "dp_rank": mpu.get_data_parallel_rank(),
            "padded_total_lengths": batch.get("padded_total_lengths"),
            "local_target_intervals": target_ranges,
            "global_valid_tokens": [int(x.sum()) for x in batch["loss_masks"]],
            "local_response_lengths": [x.numel() for x in masks],
            "response_lengths": batch["response_lengths"],
            "total_lengths": batch["total_lengths"],
            "scope": "Native GRPO loss, before backward/optimizer; no recomputed substitute scores",
            "is_dummy": bool(batch.get("__is_dummy__", False)),
            "counts_as_real_sample": not bool(batch.get("__is_dummy__", False)),
        }
        stages, witness = _LAYER_FINISH(mb, spans, count)
        if _ACTIVE_THETA == 0 and stages:
            torch.save(stages, destination.with_suffix(".stages.pt"))
        record["first_changed"] = witness["first_changed"]
        record["boundary_count"] = len(witness["boundaries"])
        if witness["errors"]:
            raise RuntimeError(witness["errors"])
        _json(destination, record)
    except Exception as exc:
        record["error"] = repr(exc)
    _check_before_update(record, destination, get_gloo_group(), witness, stages)
    return result


def before_train_step(args, rollout_id: int, step_id: int, model, optimizer, opt_param_scheduler) -> None:
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    global _ACTIVE_THETA
    theta = int(rollout_id)
    _ACTIVE_THETA = theta
    # Sample optimizer state at startup only. The loss gate remains active at every step.
    if step_id == 0 and theta >= 3:
        return
    if step_id != 0 or theta not in (0, 1, 2):
        raise RuntimeError("Unexpected step layout for theta0/1/2 evidence")
    children = getattr(optimizer, "chained_optimizers", [optimizer])
    candidates = []
    for chunk_id, chunk in enumerate(model):
        for name, param in chunk.named_parameters():
            if not param.requires_grad:
                continue
            router = name.endswith(".mlp.router.weight")
            norm = param.ndim == 1 and "norm" in name.lower()
            # With larger DP, a rank may own no router/norm shard at all.
            # Prefer experts over sparse embeddings for a useful fallback probe.
            priority = 0 if router else 1 if norm else 2 if ".experts." in name else 3
            candidates.append((priority, chunk_id, name, param))
    for _, chunk_id, name, param in sorted(candidates, key=lambda x: x[:3]):
        owners = [
            (i, child)
            for i, child in enumerate(children)
            if param in getattr(child, "model_param_group_index_map", {})
        ]
        if not owners:
            continue
        if len(owners) != 1:
            raise RuntimeError(f"Ambiguous optimizer owner: {name}")
        child_id, child = owners[0]
        owned = child._get_model_param_range_map(param)["param"]
        start, end = int(owned.start), int(owned.end)
        if end - start < 64:
            continue
        hdo = child.optimizer
        if not isinstance(hdo, HybridDeviceOptimizer):
            raise RuntimeError(f"Unexpected optimizer: {type(hdo)}")
        group_id, group_order = child.model_param_group_index_map[param]
        shard = hdo.param_groups[group_id]["params"][group_order]
        master = hdo.param_to_inner_param[shard]
        if master.device.type != "cpu" or master.dtype != torch.float32:
            raise RuntimeError("Unexpected master placement or dtype")
        if not master.is_contiguous() or master.numel() != end - start:
            raise RuntimeError("Master does not match native owned range")
        break
    else:
        raise RuntimeError("No owned trainable parameter with a 64-element master shard")
    indices = torch.arange(64, dtype=torch.int64) * (master.numel() - 1) // 63
    master64 = master.detach().view(-1).index_select(0, indices).clone()
    if not torch.isfinite(master64).all():
        raise RuntimeError("Nonfinite master sample")
    state = hdo.state.get(shard, {})
    initialized = "master_param" in state
    if initialized and child._get_main_param_and_optimizer_states(param)["param"].data_ptr() != master.data_ptr():
        raise RuntimeError("Native state accessor and HDO master disagree")
    exp_avg, native_step = state.get("exp_avg"), state.get("step")
    if theta > 0 and (not initialized or exp_avg is None or native_step is None):
        raise RuntimeError("Post-update optimizer evidence is missing")
    exp64 = None
    if exp_avg is not None:
        if exp_avg.device.type != "cpu" or exp_avg.numel() != master.numel():
            raise RuntimeError("Unexpected exp_avg placement or shape")
        exp64 = exp_avg.detach().view(-1).index_select(0, indices).float().clone()
        if not torch.isfinite(exp64).all():
            raise RuntimeError("Nonfinite exp_avg sample")
    if isinstance(native_step, torch.Tensor):
        if native_step.numel() != 1 or native_step.device.type != "cpu":
            raise RuntimeError("Unexpected optimizer step representation")
        native_step = native_step.item()
    if theta == 0:
        model_slice = param.detach().view(-1)[start:end]
        model64 = model_slice.index_select(0, indices.to(model_slice.device)).cpu()
        if not torch.equal(master64.to(model64.dtype), model64):
            raise RuntimeError("Initial master and loaded model disagree")
    directory = Path(args.save_debug_train_data).parent / "master-evidence"
    directory.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank(group=dist.group.WORLD)
    path = directory / f"rank-{rank:04d}-theta-{theta:02d}.json"
    if path.exists():
        raise FileExistsError(path)
    record = {
        "rank": rank,
        "theta": theta,
        "rollout_id": rollout_id,
        "step_id": step_id,
        "chunk_id": chunk_id,
        "parameter": name,
        "optimizer_child": child_id,
        "optimizer_type": type(child).__qualname__,
        "inner_optimizer_type": type(hdo).__qualname__,
        "owned_range": [start, end],
        "indices": indices.tolist(),
        "master": master64.tolist(),
        "exp_avg": None if exp64 is None else exp64.tolist(),
        "optimizer_state_initialized": initialized,
        "optimizer_step": native_step,
        "previous_native_train_step": None if theta == 0 else theta - 1,
        "capture_only": True,
        "note": "Gradients were zeroed before this hook; use native grad_norm evidence",
    }
    if theta:
        previous = json.loads((directory / f"rank-{rank:04d}-theta-{theta - 1:02d}.json").read_text())
        for key in ("parameter", "optimizer_child", "owned_range", "indices"):
            if record[key] != previous[key]:
                raise RuntimeError(f"Evidence identity changed: {key}")
        delta = master64 - torch.tensor(previous["master"], dtype=torch.float32)
        record["sample_changed_elements"] = int(torch.count_nonzero(delta))
        record["sample_max_abs_delta"] = float(delta.abs().max())
    _json(path, record)


def install_cp2_score_probe(args, model) -> None:
    """Install read-only hooks once on the shared training model."""
    from megatron.core import mpu

    global _LAYER_FINISH
    if (
        mpu.get_context_parallel_world_size() != 2
        or mpu.get_tensor_model_parallel_world_size() != 1
        or mpu.get_expert_model_parallel_world_size() != 8
        or args.pipeline_model_parallel_size != 1
    ):
        raise ValueError("The Qwen4 layer witness requires TP1/CP2/PP1/EP8")
    chunks = list(model) if isinstance(model, (list, tuple)) else [model]
    if len(chunks) != 1:
        raise ValueError("The Qwen4 layer witness needs one model chunk")
    root = chunks[0]
    while hasattr(root, "module"):
        root = root.module
    if not getattr(root, "_cp2_score_probe_installed", False):
        _LAYER_FINISH = _install_layer_witness(root)
        root._cp2_score_probe_installed = True
