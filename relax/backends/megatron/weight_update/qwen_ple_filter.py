# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Eligibility and verified HF direct preload for frozen CPU PLE tables shared
by Qwen3.8 and Qwen4."""

import hashlib
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

QWEN_PLE_TABLE_PATTERN = r"(?:^|\.)(?:per_layer_embedding|ple)\.ple_embedding\.ngram_embedding\.weight$"
_PLE_LAYER_RE = re.compile(
    r"(?:^|\.)(layers\.\d+)\.(?:per_layer_embedding|ple)\.ple_embedding\.ngram_embedding\.weight$"
)
_PLE_SHARD_SUFFIX_RE = re.compile(r"\.ngram_embedding\.shard_\d+\.weight$")


def compute_ple_row_digest(row: torch.Tensor) -> str:
    """Return a deterministic 64-bit hex digest of a single PLE row's raw
    bytes."""
    raw = row.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


def normalize_hf_ple_module_prefix(name: str) -> str:
    """Normalize an HF shard/module prefix to SGLang's runtime module name."""
    if "language_model" in name:
        name = name.replace("model.language_model.", "model.")
    return _PLE_SHARD_SUFFIX_RE.sub("", name)


def resolve_ple_table_key(name: str, bridge_converter: Any = None) -> str:
    """Map a Megatron PLE table parameter name to its SGLang module prefix."""
    if bridge_converter is not None:
        try:
            from relax.backends.megatron.weight_update.bridge_converter import _normalize_global_name

            global_name = _normalize_global_name(name)
            _, task = bridge_converter._lookup_task(global_name)
            mapping = task.mapping if task is not None else bridge_converter._lookup_mapping(global_name)[1]
            hf_param = getattr(mapping, "hf_param", None)
            if isinstance(hf_param, Mapping) and hf_param:
                first_hf = next(iter(hf_param.values()))
                if isinstance(first_hf, str) and ".ngram_embedding.shard_" in first_hf:
                    return normalize_hf_ple_module_prefix(first_hf)
        except Exception:
            pass
    match = _PLE_LAYER_RE.search(name)
    if match is not None:
        return f"model.{match.group(1)}.ple.ple_embedding"
    return name


def _select_sample_rows(total_rows: int, num_samples: int = 128) -> list[int]:
    """Select deterministic global row indices spanning `[0, total_rows)`."""
    if total_rows <= 0:
        return []
    count = max(2, min(total_rows, int(num_samples)))
    rows = {0, total_rows - 1}
    for i in range(count):
        rows.add(min(total_rows - 1, int((i + 0.5) * total_rows / count)))
    return sorted(rows)


def collect_actor_frozen_ple_specs(
    local_weights: Iterable[tuple[str, torch.Tensor]],
    *,
    tp_rank: int,
    tp_size: int,
    gloo_group: Any,
    bridge_converter: Any = None,
    num_samples: int = 128,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Build per-table global row-fingerprint specs across Actor ranks.

    Each rank hashes only the deterministic sample rows that fall inside its
    TP-local slice `[tp_rank * rows_per_rank, (tp_rank + 1) * rows_per_rank)`,
    then merges tiny dicts over `gloo_group` while checking DP/CP agreement.
    """
    local_tables: dict[str, dict[str, Any]] = {}
    for name, tensor in local_weights:
        if not re.search(QWEN_PLE_TABLE_PATTERN, name):
            continue
        if tensor.ndim != 2 or tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
            continue
        rows_per_rank = int(tensor.shape[0])
        total_rows = rows_per_rank * max(1, int(tp_size))
        dim = int(tensor.shape[1])
        row_start = int(tp_rank) * rows_per_rank
        row_end = row_start + rows_per_rank
        sample_rows = _select_sample_rows(total_rows, num_samples=num_samples)
        local_samples: dict[int, str] = {}
        for g_row in sample_rows:
            if row_start <= g_row < row_end:
                local_samples[g_row] = compute_ple_row_digest(tensor[g_row - row_start])
        table_key = resolve_ple_table_key(name, bridge_converter=bridge_converter)
        local_tables[table_key] = {
            "total_rows": total_rows,
            "dim": dim,
            "dtype": str(tensor.dtype),
            "expected_rows": sample_rows,
            "samples": local_samples,
        }

    if gloo_group is not None and dist.is_initialized() and dist.get_world_size(gloo_group) > 1:
        gathered: list[Any] = [None] * dist.get_world_size(gloo_group)
        dist.all_gather_object(gathered, local_tables, group=gloo_group)
    else:
        gathered = [local_tables]

    merged: dict[str, dict[str, Any]] = {}
    for part in gathered:
        if not isinstance(part, Mapping):
            continue
        for tkey, info in part.items():
            entry = merged.get(tkey)
            if entry is None:
                merged[tkey] = {
                    "total_rows": info["total_rows"],
                    "dim": info["dim"],
                    "dtype": info["dtype"],
                    "expected_rows": list(info["expected_rows"]),
                    "samples": dict(info["samples"]),
                }
                continue
            if (
                entry["total_rows"] != info["total_rows"]
                or entry["dim"] != info["dim"]
                or entry["dtype"] != info["dtype"]
            ):
                return {}, f"inconsistent Actor PLE metadata for {tkey}"
            for g_row, digest in info["samples"].items():
                prev = entry["samples"].get(g_row)
                if prev is not None and prev != digest:
                    return {}, f"divergent Actor DP/CP PLE row digest at {tkey}[{g_row}]"
                entry["samples"][g_row] = digest

    specs: dict[str, dict[str, Any]] = {}
    for tkey, entry in sorted(merged.items()):
        expected = entry["expected_rows"]
        samples_map = entry["samples"]
        if any(g_row not in samples_map for g_row in expected):
            return {}, f"incomplete Actor PLE sample coverage for {tkey}"
        specs[tkey] = {
            "total_rows": entry["total_rows"],
            "dim": entry["dim"],
            "dtype": entry["dtype"],
            "samples": [[g_row, samples_map[g_row]] for g_row in expected],
        }
    return specs, None


def try_preload_frozen_ple_on_rollout(
    *,
    param_filter: Any,
    consumers: Sequence[str],
    hf_checkpoint: str | None,
    local_weights: Iterable[tuple[str, torch.Tensor]],
    tp_rank: int,
    tp_size: int,
    rank: int,
    gloo_group: Any,
    dispatch_control: Callable[[list[tuple[str, torch.Tensor]], str], list[list[dict[str, Any]]]],
    bridge_converter: Any = None,
    label: str = "Shard P2P",
) -> bool:
    """Attempt verified direct HF checkpoint loading of frozen PLE tables on
    Rollout.

    Returns ``True`` only when every Rollout engine and worker loaded from
    ``hf_checkpoint`` and verified 100% of Actor's sampled row digests in
    memory. On any mismatch or I/O error, returns ``False`` without raising so
    the caller seamlessly falls back to native PLE weight transfer.
    """
    if not param_filter.needs_bootstrap("rollout"):
        return False
    if not hf_checkpoint or "://" in str(hf_checkpoint):
        return False

    t0 = time.monotonic()
    specs, spec_err = collect_actor_frozen_ple_specs(
        local_weights,
        tp_rank=tp_rank,
        tp_size=tp_size,
        gloo_group=gloo_group,
        bridge_converter=bridge_converter,
    )
    if spec_err is not None or not specs:
        if rank == 0 and spec_err is not None:
            logger.warning("[%s] frozen PLE HF preload skipped (%s); falling back to native transfer", label, spec_err)
        return False

    from relax.backends.sglang.shard_p2p_loader import encode_command

    cmd = encode_command(
        "load_frozen_ple_from_hf",
        {"hf_checkpoint": str(hf_checkpoint), "tables": specs},
    )
    replies: list[list[dict[str, Any]]] = []
    rpc_err: str | None = None
    try:
        replies = dispatch_control(cmd, f"{label} frozen PLE HF preload failed")
    except Exception as exc:
        rpc_err = str(exc) or type(exc).__name__

    verdict: list[tuple[bool, str | None, float, int]] = [(False, rpc_err, 0.0, 0)]
    if rank == 0 and rpc_err is None:
        if not replies:
            verdict = [(False, "empty Rollout replies", 0.0, 0)]
        else:
            expected_by_table = {tkey: {int(r) for r, _ in info["samples"]} for tkey, info in specs.items()}
            ok = True
            reason: str | None = None
            max_load_s = 0.0
            total_bytes = 0
            for eng_idx, eng_replies in enumerate(replies):
                if not eng_replies:
                    ok, reason = False, f"engine {eng_idx} returned empty replies"
                    break
                covered_by_table: dict[str, set[int]] = {tkey: set() for tkey in specs}
                for rep in eng_replies:
                    if not isinstance(rep, Mapping) or not rep.get("loaded", False):
                        ok = False
                        reason = f"engine {eng_idx} tp{rep.get('tp_rank', '?') if isinstance(rep, Mapping) else '?'}: "
                        reason += str(rep.get("reason", "not loaded") if isinstance(rep, Mapping) else rep)
                        break
                    max_load_s = max(max_load_s, float(rep.get("load_s", 0.0)))
                    total_bytes += int(rep.get("bytes_read", 0))
                    rep_tables = rep.get("tables") or {}
                    if not set(rep_tables.keys()).issubset(specs.keys()):
                        ok = False
                        reason = f"engine {eng_idx} unexpected PLE tables: {sorted(set(rep_tables.keys()) - set(specs.keys()))}"
                        break
                    for tkey, verified_rows in rep_tables.items():
                        covered_by_table[tkey].update(int(r) for r in verified_rows)
                if not ok:
                    break
                for tkey, expected_rows in expected_by_table.items():
                    if covered_by_table[tkey] != expected_rows:
                        ok = False
                        reason = (
                            f"engine {eng_idx} verified {len(covered_by_table[tkey])}/{len(expected_rows)} "
                            f"samples for {tkey}"
                        )
                        break
                if not ok:
                    break
            verdict = [(ok, reason, max_load_s, total_bytes)]

    if gloo_group is not None and dist.is_initialized() and dist.get_world_size(gloo_group) > 1:
        dist.broadcast_object_list(verdict, src=0, group=gloo_group)

    ok_final, reason_final, max_load_s, total_bytes = verdict[0]
    if not ok_final:
        if rank == 0:
            logger.warning(
                "[%s] frozen PLE direct HF preload fell back to native transfer: %s",
                label,
                reason_final or "unknown",
            )
        return False

    param_filter.complete(("rollout",))
    if gloo_group is not None and dist.is_initialized():
        param_filter.begin(consumers, gloo_group)
    else:
        param_filter.active = bool(param_filter.patterns) and all(role in param_filter.completed for role in consumers)
    if rank == 0:
        total_gib = total_bytes / 1024**3
        n_samples = sum(len(info["samples"]) for info in specs.values())
        logger.info(
            "[%s] frozen PLE loaded directly from HF in %.2fs (max_worker_io=%.2fs, read=%.2fGiB, "
            "tables=%d, verified_samples=%d, engines=%d); skipping rollout PLE transfer",
            label,
            time.monotonic() - t0,
            max_load_s,
            total_gib,
            len(specs),
            n_samples,
            len(replies),
        )
    return True


def frozen_qwen_ple_skip_pattern(
    model: Sequence[torch.nn.Module], process_group: dist.ProcessGroup, *, fsdp_turbo: bool = False
) -> str | None:
    found = trainable = False
    if fsdp_turbo or os.environ.get("QWEN38_PLE_CPU_OFFLOAD", "0") == "1":
        for chunk in model:
            # Host PLE tables are persistent buffers rather than Parameters.
            for name, tensor in (*chunk.named_parameters(), *chunk.named_buffers()):
                if re.search(QWEN_PLE_TABLE_PATTERN, name):
                    found = True
                    trainable |= tensor.requires_grad or tensor.device.type != "cpu"
    status = torch.tensor([found, trainable], dtype=torch.int32)
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=process_group)
    return QWEN_PLE_TABLE_PATTERN if status[0].item() and not status[1].item() else None
