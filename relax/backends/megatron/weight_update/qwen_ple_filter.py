# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Eligibility and verified HF direct preload for frozen CPU PLE tables shared
by Qwen3.8 and Qwen4."""

import ctypes
import hashlib
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import torch.distributed as dist

from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import ShardP2PRpcTimeoutError
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

QWEN_PLE_TABLE_PATTERN = r"(?:^|\.)(?:per_layer_embedding|ple)\.ple_embedding\.ngram_embedding\.weight$"
_PLE_LAYER_RE = re.compile(
    r"(?:^|\.)(layers\.\d+)\.(?:per_layer_embedding|ple)\.ple_embedding\.ngram_embedding\.weight$"
)
_PLE_SHARD_SUFFIX_RE = re.compile(r"\.ngram_embedding\.shard_\d+\.weight$")
_PLE_DIGEST_TARGET_BYTES = 32 * 1024 * 1024  # ~32 MiB per chunk => ~3.2K chunks for 102.4 GB
_ACTOR_PLE_DIGEST_CACHE: dict[
    tuple[int, int, tuple[int, ...], torch.dtype, int, int, int],
    tuple[dict[tuple[int, int], str], dict[int, str]],
] = {}
_ACTOR_PLE_DIGEST_CACHE_MAX = 32


def compute_ple_row_digest(row: torch.Tensor) -> str:
    """Return a deterministic 64-bit hex digest of a single PLE row's raw bytes
    (used for fast `<5ms` boundary preflight)."""
    t = row.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    nbytes = t.numel() * t.element_size()
    if nbytes == 0:
        return hashlib.blake2b(b"", digest_size=8).hexdigest()
    mv = memoryview((ctypes.c_char * nbytes).from_address(t.data_ptr()))
    return hashlib.blake2b(mv, digest_size=8).hexdigest()


def compute_ple_slice_digest(rows: torch.Tensor) -> str:
    """Return a deterministic 128-bit BLAKE2b hex digest over all raw bytes of
    `rows` with zero heap copy on contiguous CPU tensors."""
    t = rows.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    nbytes = t.numel() * t.element_size()
    if nbytes == 0:
        return hashlib.blake2b(b"", digest_size=16).hexdigest()
    mv = memoryview((ctypes.c_char * nbytes).from_address(t.data_ptr()))
    return hashlib.blake2b(mv, digest_size=16).hexdigest()


def _choose_ple_chunk_rows(
    actor_local_rows: int,
    total_rows: int,
    row_bytes: int,
    rollout_tp_size: int | None = None,
    target_bytes: int = _PLE_DIGEST_TARGET_BYTES,
) -> int:
    """Choose a chunk row count dividing Actor's local TP slice (and Rollout's
    TP slice when evenly divisible) so full-table chunk hashes align without
    boundary straddling."""
    base = max(1, int(actor_local_rows))
    if rollout_tp_size is not None and rollout_tp_size > 0 and total_rows % rollout_tp_size == 0:
        base = math.gcd(base, total_rows // int(rollout_tp_size))
    if base * max(1, int(row_bytes)) <= target_bytes:
        return base
    max_rows = max(1, target_bytes // max(1, int(row_bytes)))
    best = 1
    limit = math.isqrt(base)
    for d in range(1, limit + 1):
        if base % d == 0:
            if d <= max_rows and d > best:
                best = d
            q = base // d
            if q <= max_rows and q > best:
                best = q
    return best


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
        except Exception as exc:
            logger.debug("resolve_ple_table_key bridge lookup fell back for %s: %s", name, exc)
    match = _PLE_LAYER_RE.search(name)
    if match is not None:
        return f"model.{match.group(1)}.ple.ple_embedding"
    return name


def _hash_local_ple_tensor(
    tensor: torch.Tensor,
    *,
    row_start: int,
    chunk_rows: int,
) -> tuple[dict[tuple[int, int], str], dict[int, str]]:
    """Compute (and cache) full-slice chunk BLAKE2b digests plus boundary
    preflight row digests for a frozen local PLE tensor."""
    t_cpu = tensor.detach()
    if t_cpu.device.type != "cpu":
        t_cpu = t_cpu.cpu()
    t_cpu = t_cpu.contiguous()
    cache_key = (
        id(tensor),
        t_cpu.data_ptr(),
        tuple(t_cpu.shape),
        t_cpu.dtype,
        int(getattr(tensor, "_version", 0)),
        int(row_start),
        int(chunk_rows),
    )
    cached = _ACTOR_PLE_DIGEST_CACHE.get(cache_key)
    if cached is not None:
        return cached

    rows_per_rank = int(t_cpu.shape[0])
    spans = [(off, min(rows_per_rank, off + chunk_rows)) for off in range(0, rows_per_rank, chunk_rows)]

    def _hash_span(span: tuple[int, int]) -> tuple[tuple[int, int], str]:
        lo, hi = span
        return (row_start + lo, row_start + hi), compute_ple_slice_digest(t_cpu[lo:hi])

    chunk_digests: dict[tuple[int, int], str] = {}
    if len(spans) <= 1:
        for sp in spans:
            k, dg = _hash_span(sp)
            chunk_digests[k] = dg
    else:
        with ThreadPoolExecutor(max_workers=min(8, len(spans))) as ex:
            for k, dg in ex.map(_hash_span, spans):
                chunk_digests[k] = dg

    preflight_rows: dict[int, str] = {row_start: compute_ple_row_digest(t_cpu[0])}
    if rows_per_rank > 1:
        preflight_rows[row_start + rows_per_rank - 1] = compute_ple_row_digest(t_cpu[rows_per_rank - 1])

    if len(_ACTOR_PLE_DIGEST_CACHE) >= _ACTOR_PLE_DIGEST_CACHE_MAX:
        _ACTOR_PLE_DIGEST_CACHE.clear()
    _ACTOR_PLE_DIGEST_CACHE[cache_key] = (chunk_digests, preflight_rows)
    return chunk_digests, preflight_rows


def collect_actor_frozen_ple_specs(
    local_weights: Iterable[tuple[str, torch.Tensor]],
    *,
    tp_rank: int,
    tp_size: int,
    gloo_group: Any,
    bridge_converter: Any = None,
    rollout_tp_size: int | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Build per-table full-coverage chunked BLAKE2b digest specs across Actor
    ranks.

    Each rank hashes 100% of its TP-local slice `[tp_rank * rows_per_rank,
    (tp_rank + 1) * rows_per_rank)` into Rollout-aligned chunks (cached for
    frozen tensors), plus boundary preflight row digests, then gathers tiny
    metadata dicts over `gloo_group` while verifying DP/CP agreement and
    complete `[0, total_rows)` coverage.
    """
    local_tables: dict[str, dict[str, Any]] = {}
    local_err: str | None = None
    try:
        for name, tensor in local_weights:
            if not re.search(QWEN_PLE_TABLE_PATTERN, name):
                continue
            if tensor.ndim != 2 or tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
                continue
            rows_per_rank = int(tensor.shape[0])
            total_rows = rows_per_rank * max(1, int(tp_size))
            dim = int(tensor.shape[1])
            row_start = int(tp_rank) * rows_per_rank
            chunk_rows = _choose_ple_chunk_rows(
                rows_per_rank, total_rows, dim * tensor.element_size(), rollout_tp_size=rollout_tp_size
            )
            chunk_digests, preflight_rows = _hash_local_ple_tensor(tensor, row_start=row_start, chunk_rows=chunk_rows)
            table_key = resolve_ple_table_key(name, bridge_converter=bridge_converter)
            local_tables[table_key] = {
                "total_rows": total_rows,
                "dim": dim,
                "dtype": str(tensor.dtype),
                "chunk_rows": chunk_rows,
                "preflight": preflight_rows,
                "chunks": chunk_digests,
            }
    except Exception as exc:
        local_tables = {}
        local_err = f"{type(exc).__name__}: {exc}"

    payload = (local_tables, local_err)
    if gloo_group is not None and dist.is_initialized() and dist.get_world_size(gloo_group) > 1:
        gathered: list[Any] = [None] * dist.get_world_size(gloo_group)
        dist.all_gather_object(gathered, payload, group=gloo_group)
    else:
        gathered = [payload]

    merged: dict[str, dict[str, Any]] = {}
    for rank_idx, item in enumerate(gathered):
        if not isinstance(item, tuple) or len(item) != 2:
            return {}, f"invalid PLE spec payload from rank {rank_idx}"
        part, r_err = item
        if r_err is not None:
            return {}, f"rank {rank_idx} PLE spec error: {r_err}"
        if not isinstance(part, Mapping):
            continue
        for tkey, info in part.items():
            entry = merged.get(tkey)
            if entry is None:
                merged[tkey] = {
                    "total_rows": info["total_rows"],
                    "dim": info["dim"],
                    "dtype": info["dtype"],
                    "chunk_rows": info["chunk_rows"],
                    "preflight": dict(info["preflight"]),
                    "chunks": dict(info["chunks"]),
                }
                continue
            if (
                entry["total_rows"] != info["total_rows"]
                or entry["dim"] != info["dim"]
                or entry["dtype"] != info["dtype"]
                or entry["chunk_rows"] != info["chunk_rows"]
            ):
                return {}, f"inconsistent Actor PLE metadata for {tkey}"
            for g_row, digest in info["preflight"].items():
                prev = entry["preflight"].get(g_row)
                if prev is not None and prev != digest:
                    return {}, f"divergent Actor DP/CP PLE preflight digest at {tkey}[{g_row}]"
                entry["preflight"][g_row] = digest
            for span, digest in info["chunks"].items():
                prev = entry["chunks"].get(span)
                if prev is not None and prev != digest:
                    return {}, f"divergent Actor DP/CP PLE chunk digest at {tkey}[{span[0]}:{span[1]}]"
                entry["chunks"][span] = digest

    specs: dict[str, dict[str, Any]] = {}
    for tkey, entry in sorted(merged.items()):
        total_rows = int(entry["total_rows"])
        chunks_sorted = sorted(entry["chunks"].items(), key=lambda kv: kv[0])
        cursor = 0
        for (c_start, c_end), _ in chunks_sorted:
            if c_start != cursor or c_end <= c_start:
                return {}, f"incomplete Actor PLE chunk coverage for {tkey} at row {cursor}"
            cursor = c_end
        if cursor != total_rows:
            return {}, f"incomplete Actor PLE chunk coverage for {tkey}: {cursor}/{total_rows}"
        specs[tkey] = {
            "total_rows": total_rows,
            "dim": entry["dim"],
            "dtype": entry["dtype"],
            "chunk_rows": entry["chunk_rows"],
            "preflight": [[g_row, dg] for g_row, dg in sorted(entry["preflight"].items())],
            "chunks": [[c_start, c_end, dg] for (c_start, c_end), dg in chunks_sorted],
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
    rollout_tp_size: int | None = None,
    commit_completed: bool = False,
    label: str = "Shard P2P",
) -> bool:
    """Attempt verified full-table direct HF checkpoint loading of frozen PLE
    tables on Rollout.

    Returns ``True`` only when every Rollout engine and worker loaded from
    ``hf_checkpoint`` and verified 100% of Actor's full-table chunk BLAKE2b
    digests in memory. Activates `param_filter` for the current sync step
    without prematurely committing ``"rollout"`` to ``completed`` (unless
    ``commit_completed=True``), so callers commit ``completed`` only after the
    full weight-sync step succeeds.

    On a confirmed mismatch or I/O error, returns ``False`` without raising so
    the caller seamlessly falls back to native PLE transfer. On an unconfirmed
    control RPC timeout (`ShardP2PRpcTimeoutError`), propagates the timeout on
    all ranks instead of concurrently overlapping fallback writes with an
    in-flight Rollout load.
    """
    hf_path = os.path.abspath(str(hf_checkpoint)) if hf_checkpoint and "://" not in str(hf_checkpoint) else ""
    local_need = int(
        callable(getattr(param_filter, "needs_bootstrap", None)) and param_filter.needs_bootstrap("rollout")
    )
    local_hf_missing = int(not hf_path)
    use_gloo = gloo_group is not None and dist.is_initialized() and dist.get_world_size(gloo_group) > 1
    if use_gloo:
        gate = torch.tensor([local_need, local_hf_missing], dtype=torch.int32)
        dist.all_reduce(gate, op=dist.ReduceOp.MAX, group=gloo_group)
        need_any, hf_missing_any = bool(gate[0].item()), bool(gate[1].item())
    else:
        need_any, hf_missing_any = bool(local_need), bool(local_hf_missing)
    if not need_any or hf_missing_any:
        return False

    t0 = time.monotonic()
    specs, spec_err = collect_actor_frozen_ple_specs(
        local_weights,
        tp_rank=tp_rank,
        tp_size=tp_size,
        gloo_group=gloo_group,
        bridge_converter=bridge_converter,
        rollout_tp_size=rollout_tp_size,
    )
    if spec_err is not None or not specs:
        if rank == 0 and spec_err is not None:
            logger.warning("[%s] frozen PLE HF preload skipped (%s); falling back to native transfer", label, spec_err)
        return False

    from relax.backends.sglang.shard_p2p_loader import encode_command

    cmd = encode_command("load_frozen_ple_from_hf", {"hf_checkpoint": hf_path, "tables": specs})
    replies: list[list[dict[str, Any]]] = []
    rpc_err: str | None = None
    fatal_timeout = False
    try:
        replies = dispatch_control(cmd, f"{label} frozen PLE HF preload failed")
    except ShardP2PRpcTimeoutError as exc:
        rpc_err = str(exc) or type(exc).__name__
        fatal_timeout = True
    except Exception as exc:
        rpc_err = str(exc) or type(exc).__name__

    verdict: list[tuple[bool, str | None, float, int, bool]] = [(False, rpc_err, 0.0, 0, fatal_timeout)]
    if rank == 0 and rpc_err is None:
        try:
            if not replies:
                verdict = [(False, "empty Rollout replies", 0.0, 0, False)]
            else:
                expected_by_table = {tkey: {int(c[0]) for c in info["chunks"]} for tkey, info in specs.items()}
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
                            reason = (
                                f"engine {eng_idx} tp{rep.get('tp_rank', '?') if isinstance(rep, Mapping) else '?'}: "
                            )
                            reason += str(rep.get("reason", "not loaded") if isinstance(rep, Mapping) else rep)
                            break
                        max_load_s = max(max_load_s, float(rep.get("load_s", 0.0)))
                        total_bytes += int(rep.get("bytes_read", 0))
                        rep_tables = rep.get("tables") or {}
                        if not set(rep_tables.keys()).issubset(specs.keys()):
                            ok = False
                            reason = f"engine {eng_idx} unexpected PLE tables: {sorted(set(rep_tables.keys()) - set(specs.keys()))}"
                            break
                        for tkey, verified_chunks in rep_tables.items():
                            covered_by_table[tkey].update(int(c) for c in verified_chunks)
                    if not ok:
                        break
                    for tkey, expected_chunks in expected_by_table.items():
                        if covered_by_table[tkey] != expected_chunks:
                            ok = False
                            reason = (
                                f"engine {eng_idx} verified {len(covered_by_table[tkey])}/{len(expected_chunks)} "
                                f"chunks for {tkey}"
                            )
                            break
                    if not ok:
                        break
                verdict = [(ok, reason, max_load_s, total_bytes, False)]
        except Exception as exc:
            verdict = [(False, f"reply parse error: {type(exc).__name__}: {exc}", 0.0, 0, False)]

    if use_gloo:
        dist.broadcast_object_list(verdict, src=0, group=gloo_group)

    ok_final, reason_final, max_load_s, total_bytes, timed_out_final = verdict[0]
    if timed_out_final:
        raise ShardP2PRpcTimeoutError(
            f"[{label}] frozen PLE direct HF preload timed out ({reason_final}); aborting to avoid concurrent writes"
        )
    if not ok_final:
        if rank == 0:
            logger.warning(
                "[%s] frozen PLE direct HF preload fell back to native transfer: %s",
                label,
                reason_final or "unknown",
            )
        return False

    if commit_completed:
        param_filter.complete(("rollout",))
    other_ready = bool(param_filter.patterns) and all(
        role == "rollout" or role in param_filter.completed for role in consumers
    )
    if use_gloo:
        ready_t = torch.tensor([int(other_ready)], dtype=torch.int32)
        dist.all_reduce(ready_t, op=dist.ReduceOp.MIN, group=gloo_group)
        param_filter.active = bool(ready_t.item())
    else:
        param_filter.active = other_ready

    if rank == 0:
        total_gib = total_bytes / 1024**3
        n_chunks = sum(len(info["chunks"]) for info in specs.values())
        logger.info(
            "[%s] frozen PLE loaded directly from HF in %.2fs (max_worker_io=%.2fs, read=%.2fGiB, "
            "tables=%d, verified_chunks=%d, engines=%d); skipping rollout PLE transfer",
            label,
            time.monotonic() - t0,
            max_load_s,
            total_gib,
            len(specs),
            n_chunks,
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
