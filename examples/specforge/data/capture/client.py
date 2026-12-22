# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tokenize rendered rows, collect prefill chunks and publish offline feature
records."""

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import torch

from examples.specforge.data.capture import chunks as capture_chunks
from examples.specforge.data.capture.config import (
    capture_engine_options,
    validate_capture_server,
)
from examples.specforge.data.capture.preflight import preformatted_tokens
from examples.specforge.relax_adapter.corpus import iter_rows
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

DEFAULT_DSPARK_SLIDING_WINDOW = 128
DEFAULT_TOKENIZE_BATCH_SIZE = 8


def _wait_for_server(server_url: str, timeout: float = 3600.0, http=None) -> None:
    """Block until the capture server answers /health_generate.

    The first request after startup can take many minutes on this cluster: the
    W4A16 Marlin MoE kernels JIT-compile on first use, which is also why the
    server runs with `--watchdog-timeout 3600`.
    """
    import requests

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if (http or requests).get(f"{server_url}/health_generate", timeout=30).status_code == 200:
                logger.info(f"capture server ready at {server_url}")
                return
        except requests.RequestException:
            pass
        time.sleep(10)
    raise RuntimeError(f"capture server at {server_url} not ready within {timeout}s")


def load_draft_capture_layers(draft_config_path: str) -> List[int]:
    with open(draft_config_path) as f:
        config = json.load(f)
    layer_ids = (config.get("dflash_config") or {}).get("target_layer_ids")
    if not layer_ids:
        raise ValueError(f"{draft_config_path} has no dflash_config.target_layer_ids")
    return list(layer_ids)


def load_draft_sliding_window(draft_config_path: str) -> Optional[int]:
    """Read the capture window, not the model's per-layer attention window.

    DFlash retains complete context, including for mixed attention drafts;
    SpecForge applies each layer's attention mask during training.
    """
    with open(draft_config_path) as f:
        config = json.load(f)
    architectures = config.get("architectures") or []
    if architectures == ["DFlashDraftModel"]:
        from examples.specforge.training.draft_config import validate_dflash_config

        validate_dflash_config(config)
        return None
    if architectures and "DSparkV4DraftModel" not in architectures:
        raise ValueError(f"{draft_config_path} is not a DSparkV4 native-attention config; compact capture is unsafe")
    window = config.get("sliding_window", DEFAULT_DSPARK_SLIDING_WINDOW)
    if type(window) is not int or window < 1:
        raise ValueError(f"{draft_config_path} has invalid sliding_window={window!r}")
    return window


def iter_preformatted_rows(data_path: str, limit):
    """Yield non-empty preformatted rows with their stable output index."""
    yield from iter_rows(data_path, limit)


def load_preformatted_metadata(data_path: str, limit) -> List[Dict]:
    """Scan declared lengths without retaining the multi-gigabyte text rows."""
    return [{"tokens": row.get("tokens")} for _, row in iter_preformatted_rows(data_path, limit)]


def resolve_max_length(rows: list, requested: Optional[int]) -> int:
    declared_lengths = [row.get("tokens") for row in rows]
    if not declared_lengths or any(type(length) is not int or length < 1 for length in declared_lengths):
        raise ValueError("preformatted rows must declare positive `tokens` for faithful compact capture")
    required = max(declared_lengths)
    if requested is not None and requested < required:
        raise ValueError(
            f"--max-length {requested} would truncate preformatted rows whose declared maximum is {required}; "
            "omit --max-length to infer it, or regenerate the corpus with intentional turn-boundary trimming"
        )
    return requested if requested is not None else required


def build_compact_capture_plan(loss_mask: torch.Tensor, sliding_window: Optional[int]) -> tuple:
    """Keep every trainable run plus the exact left context DSpark reads.

    Runs shorter than two tokens cannot produce a valid anchor and are omitted.
    Overlapping expanded ranges are merged; disjoint ranges can then be
    concatenated safely because every later run retains a full unsupervised
    window before its first anchor. DFlash passes None and keeps the original
    sequence and mask instead.
    """
    if loss_mask.ndim != 1:
        raise ValueError("loss_mask must be one-dimensional")
    if sliding_window is None:
        # DFlash needs the original positions and all context,
        # including gaps between assistant turns and the complete prompt.
        if has_consecutive_supervised_tokens(loss_mask):
            return [(0, loss_mask.numel())], loss_mask.clone()
        return [], torch.zeros_like(loss_mask)
    if sliding_window < 1:
        raise ValueError("sliding_window must be positive")

    selected_mask = torch.zeros_like(loss_mask)
    keep_ranges = []
    supervised_indices = torch.nonzero(loss_mask, as_tuple=False).flatten()
    if not supervised_indices.numel():
        return keep_ranges, selected_mask

    run_breaks = (
        torch.nonzero(
            supervised_indices[1:] != supervised_indices[:-1] + 1,
            as_tuple=False,
        ).flatten()
        + 1
    )
    run_starts = torch.cat((supervised_indices[:1], supervised_indices[run_breaks]))
    run_ends = torch.cat((supervised_indices[run_breaks - 1] + 1, supervised_indices[-1:] + 1))
    for run_start, run_end in zip(run_starts.tolist(), run_ends.tolist()):
        if run_end - run_start < 2:
            continue
        selected_mask[run_start:run_end] = loss_mask[run_start:run_end]
        keep_start = max(0, run_start - sliding_window)
        if keep_ranges and keep_start <= keep_ranges[-1][1]:
            keep_ranges[-1] = (keep_ranges[-1][0], run_end)
        else:
            keep_ranges.append((keep_start, run_end))
    return keep_ranges, selected_mask


def compact_tensor_ranges(tensor: torch.Tensor, keep_ranges: list) -> torch.Tensor:
    """Concatenate source ranges along the one-dimensional sequence axis."""
    if tensor.ndim != 1:
        raise ValueError("compact source tensor must be one-dimensional")
    if not keep_ranges:
        raise ValueError("compact capture requires at least one keep range")
    return torch.cat([tensor[start:end] for start, end in keep_ranges])


def _tokenize_preformatted_batch(
    indexed_rows: List[tuple],
    tokenizer,
    max_length: int,
    sliding_window: Optional[int],
    vocab_size: Optional[int] = None,
) -> tuple:
    """Prepare a bounded batch and preserve each row's source index."""
    prepared = []
    skipped = 0
    # Keep the fast tokenizer's batched path for text-only shards. K3 passes IDs unchanged.
    encoded = None
    if tokenizer is not None and all(isinstance(row.get("text"), str) for _, row in indexed_rows):
        batch = tokenizer(
            [row["text"] for _, row in indexed_rows], add_special_tokens=False, return_offsets_mapping=True
        )
        encoded = list(zip(batch["input_ids"], batch["offset_mapping"], strict=True))
        if len(encoded) != len(indexed_rows):
            raise ValueError("tokenizer returned a different number of rows")
    for position, (index, row) in enumerate(indexed_rows):
        input_ids, loss_mask = preformatted_tokens(
            index,
            row,
            tokenizer,
            max_length,
            vocab_size=vocab_size,
            encoded=encoded[position] if encoded is not None else None,
        )
        loss_mask = torch.tensor(loss_mask, dtype=torch.uint8)
        keep_ranges, loss_mask = build_compact_capture_plan(loss_mask, sliding_window)
        if not keep_ranges:
            skipped += 1
            continue
        # Keep the bounded producer/consumer working set compact. The final
        # record is widened to SpecForge's int64 format by `assemble_record`.
        prepared.append((index, torch.tensor(input_ids, dtype=torch.int32), loss_mask, keep_ranges))
    return prepared, skipped


def iter_tokenized_preformatted_batches(
    data_path: str,
    limit,
    tokenizer,
    max_length: int,
    sliding_window: Optional[int],
    tokenize_batch_size: int,
    *,
    vocab_size: Optional[int] = None,
):
    """Stream bounded tokenizer batches without retaining the whole corpus."""
    if tokenize_batch_size < 1:
        raise ValueError("tokenize_batch_size must be positive")
    indexed_rows = []
    for indexed_row in iter_preformatted_rows(data_path, limit):
        indexed_rows.append(indexed_row)
        if len(indexed_rows) < tokenize_batch_size:
            continue
        current_rows, indexed_rows = indexed_rows, []
        yield _tokenize_preformatted_batch(current_rows, tokenizer, max_length, sliding_window, vocab_size)
    if indexed_rows:
        yield _tokenize_preformatted_batch(indexed_rows, tokenizer, max_length, sliding_window, vocab_size)


def has_consecutive_supervised_tokens(loss_mask: torch.Tensor) -> bool:
    """SpecForge requires two adjacent supervised tokens for a valid anchor."""
    values = loss_mask.tolist()
    return any(bool(a) and bool(b) for a, b in zip(values, values[1:]))


def capture_preformatted(args: argparse.Namespace, first_index: int, headers: dict[str, str]) -> None:
    import requests

    with requests.Session() as http:
        http.trust_env = False
        http.headers.update(headers)
        capture_records(args, None, http=http, first_index=first_index, require_records=False)


def capture_records(
    args: argparse.Namespace, tokenizer, *, http=None, first_index: int = 0, require_records: bool = True
) -> None:
    # SpecForge recursively discovers both formats. Reusing a directory can
    # silently mix this run with leftover samples from a longer previous run.
    for directory, _, filenames in os.walk(args.output_path):
        for filename in filenames:
            if filename.endswith((".ckpt", ".ckpt.gz")):
                raise ValueError(
                    f"Capture output already contains features: {Path(directory) / filename}; use a new directory"
                )

    layer_ids = load_draft_capture_layers(args.draft_model_config)
    sliding_window = load_draft_sliding_window(args.draft_model_config)
    inflight_dir = args.capture_dir or os.path.abspath(args.output_path).rstrip(os.sep) + "_inflight"

    # Read the same local checkpoint metadata as the driver. Token-native K3
    # capture needs neither the Hugging Face config class nor a tokenizer.
    with (Path(args.target_model_path) / "config.json").open() as stream:
        target_config = json.load(stream)
    args.capture_algorithm = "dflash" if sliding_window is None else "dspark"
    args.capture_model_type = target_config["model_type"]
    if args.capture_algorithm == "dflash":
        from examples.specforge.training.draft_config import load_draft_config, validate_dflash_target

        validate_dflash_target(load_draft_config(args.draft_model_config), target_config)
    if args.capture_model_type == "kimi_k3":
        if sliding_window is not None:
            raise ValueError("Kimi-K3 capture requires full-context DFlash")
        tokenizer = None
    elif tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.target_model_path, trust_remote_code=args.trust_remote_code, local_files_only=True
        )
    text_config = target_config.get("text_config") or target_config
    hidden_size = text_config["hidden_size"]
    expected_aux_width = hidden_size * len(layer_ids)
    logger.info(
        f"capture layers={layer_ids}, hidden_size={hidden_size}, expected aux width={expected_aux_width}, "
        f"retained left window={sliding_window}"
    )

    rows = load_preformatted_metadata(args.data_path, args.num_samples)
    logger.info(f"scanned metadata for {len(rows)} rendered rows from {args.data_path}")
    args.max_length = resolve_max_length(rows, args.max_length)
    capture_engine_options(args.max_length, args.batch_size, args.prefill_tokens, algorithm=args.capture_algorithm)
    logger.info(f"full-request max length={args.max_length}")

    import requests

    http = http or requests
    _wait_for_server(args.server_url, args.server_wait_timeout, http)
    response = http.get(f"{args.server_url}/server_info", timeout=30)
    response.raise_for_status()
    info = response.json()
    validate_capture_server(info, args.max_length, algorithm=args.capture_algorithm)
    server_model_path = info.get("model_path")
    if (
        not isinstance(server_model_path, str)
        or not server_model_path.strip()
        or os.path.realpath(server_model_path) != os.path.realpath(args.target_model_path)
    ):
        raise ValueError("Capture server model_path must match --target-model-path")

    def run_prefill(rids: list, token_batches: list) -> None:
        sampling_params = {"max_new_tokens": 1, "temperature": 0.0}
        response = http.post(
            f"{args.server_url}/generate",
            json={"rid": rids, "input_ids": token_batches, "sampling_params": sampling_params},
            timeout=args.request_timeout,
        )
        response.raise_for_status()

    skipped_short = 0
    full_tokens = retained_tokens = max_retained_length = 0

    written = skipped_nan = 0
    stats = capture_chunks.CaptureStats()

    def capture_batch(batch: list) -> None:
        nonlocal written, skipped_nan
        rids = []
        try:
            for _, input_ids, _, keep_ranges in batch:
                rids.append(
                    capture_chunks.register(
                        inflight_dir,
                        len(input_ids),
                        keep_ranges,
                        sliding_window=sliding_window,
                        aux_layer_ids=layer_ids,
                        model_type=args.capture_model_type,
                    )
                )
            started = time.monotonic()
            run_prefill(rids, [input_ids.tolist() for _, input_ids, _, _ in batch])
            stats.prefill_s += time.monotonic() - started
            # Materialize and publish ONE sample at a time, not the whole
            # multi-GB batch. Completion requires exact retained-range coverage.
            for rid, (index, input_ids, loss_mask, keep_ranges) in zip(rids, batch):
                staged = capture_chunks.collect(inflight_dir, rid, args.request_timeout, stats)
                compact_input_ids = compact_tensor_ranges(input_ids, keep_ranges)
                compact_loss_mask = compact_tensor_ranges(loss_mask, keep_ranges)
                record = _assemble_record(
                    staged,
                    compact_input_ids,
                    compact_loss_mask,
                    expected_aux_width,
                )
                if record is None:
                    skipped_nan += 1
                else:
                    started = time.monotonic()
                    _write_record(record, args.output_path, first_index + index, args.file_group_size)
                    stats.feature_write_s += time.monotonic() - started
                    written += 1
                del staged, compact_input_ids, compact_loss_mask, record
                capture_chunks.cleanup(inflight_dir, rid)
        except BaseException:
            # Abort only requests owned by this capture batch.
            for rid in rids:
                capture_chunks.cleanup(inflight_dir, rid)
                try:
                    response = http.post(
                        f"{args.server_url}/abort_request",
                        json={"rid": rid},
                        timeout=5,
                    )
                    response.raise_for_status()
                except requests.RequestException as error:
                    logger.warning(f"could not abort capture request {rid}: {error}")
            raise
        finally:
            for rid in rids:
                capture_chunks.cleanup(inflight_dir, rid)

    tokenize_batch_size = getattr(args, "tokenize_batch_size", DEFAULT_TOKENIZE_BATCH_SIZE)
    tokenized_batches = iter_tokenized_preformatted_batches(
        args.data_path,
        args.num_samples,
        tokenizer,
        args.max_length,
        sliding_window,
        tokenize_batch_size,
        vocab_size=text_config.get("vocab_size"),
    )
    sentinel = object()
    processed_rows = usable_rows = 0
    try:
        # Overlap tokenization of one bounded batch with target prefill.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="specforge-tokenizer") as executor:
            future = executor.submit(next, tokenized_batches, sentinel)
            while True:
                result = future.result()
                if result is sentinel:
                    break
                future = executor.submit(next, tokenized_batches, sentinel)
                tokenized_batch, batch_skipped = result
                processed_rows += len(tokenized_batch) + batch_skipped
                usable_rows += len(tokenized_batch)
                skipped_short += batch_skipped
                full_tokens += sum(len(input_ids) for _, input_ids, _, _ in tokenized_batch)
                retained_lengths = [
                    sum(end - start for start, end in keep_ranges) for _, _, _, keep_ranges in tokenized_batch
                ]
                retained_tokens += sum(retained_lengths)
                if retained_lengths:
                    max_retained_length = max(max_retained_length, max(retained_lengths))
                # The tokenizer batch is independent of the request
                # batch so CPU parallelism need not enlarge SGLang's
                # in-flight hidden-state working set.
                for offset in range(0, len(tokenized_batch), args.batch_size):
                    capture_batch(tokenized_batch[offset : offset + args.batch_size])
                    logger.info(f"captured {written}; tokenized {processed_rows}/{len(rows)} preformatted rows")
    finally:
        tokenized_batches.close()
        logger.info("Capture shard %s: %s", args.data_path, stats)
    if usable_rows != len(rows):
        raise RuntimeError(f"Expected {len(rows)} preformatted samples, prepared {usable_rows}")
    logger.info(f"tokenized {usable_rows} usable samples ({skipped_short} skipped)")
    if usable_rows:
        logger.info(
            f"compact capture retains {retained_tokens}/{full_tokens} feature rows "
            f"({100 * retained_tokens / full_tokens:.2f}%); target prefill processed every full request"
        )
        logger.info(
            f"maximum compact record length is {max_retained_length}; set offline training data.max_length "
            "to at least this value to preserve every anchor"
        )
    if require_records and written == 0:
        raise RuntimeError(f"Capture produced no feature records ({skipped_nan} samples contained NaN/inf)")

    logger.info(
        f"capture done: wrote {written}, skipped {skipped_short} (no 2 consecutive supervised tokens "
        f"or empty), skipped {skipped_nan} (NaN/inf); incomplete/replayed chunks fail the run"
    )


def _assemble_record(
    staged: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    expected_aux_width: int,
) -> dict[str, torch.Tensor] | None:
    """Pair captured hidden states with client-side ids into the 4-tensor
    record.

    Returns None when the features contain non-finite values — the upstream
    capture script drops those silently; callers here count them so a corrupted
    subset is visible rather than inferred.

    Shape errors raise: they mean the capture layer set and the draft config
    disagree, or the slicing is wrong, and every subsequent sample would be
    wrong the same way.
    """
    aux = staged["hidden_states"]
    last_hidden = staged["target_last_hidden_states"]

    if aux.shape[-1] != expected_aux_width:
        raise RuntimeError(
            f"captured aux width {aux.shape[-1]} != len(target_layer_ids) * hidden_size "
            f"({expected_aux_width}); the capture layer set and draft config disagree"
        )
    seq_len = int(input_ids.shape[-1])
    if loss_mask.shape != input_ids.shape:
        raise RuntimeError("loss_mask shape must match input_ids")
    if aux.ndim != 3 or last_hidden.ndim != 3 or aux.shape[0] != 1 or last_hidden.shape[0] != 1:
        raise RuntimeError("captured tensors must have shape [1, sequence, hidden]")
    if aux.shape[1] != seq_len or last_hidden.shape[1] != seq_len:
        raise RuntimeError(
            f"captured sequence length {aux.shape[1]}/{last_hidden.shape[1]} != len(input_ids) {seq_len}"
        )
    for tensor in (aux, last_hidden):
        # `torch.isfinite` is native for bf16; an intermediate `.float()` would
        # double a multi-GB feature tensor for nothing (3 GB per sample at 64K
        # context, on the host, while the engine still holds its own arenas).
        for start in range(0, seq_len, 32768):
            if not torch.isfinite(tensor[:, start : start + 32768]).all():
                return None

    return {
        "input_ids": input_ids.to(torch.int64),
        "loss_mask": loss_mask.to(torch.int64),
        "hidden_states": aux,
        "target_last_hidden_states": last_hidden,
    }


def _write_record(record, output_path: str, index: int, file_group_size: int) -> None:
    group = (index // file_group_size) * file_group_size
    group_dir = os.path.join(output_path, f"rows_{group}-{group + file_group_size}")
    os.makedirs(group_dir, exist_ok=True)
    path = os.path.join(group_dir, f"data_{index}.ckpt")
    # Temp suffix is not discoverable by SpecForge's feature reader.
    descriptor, tmp_path = tempfile.mkstemp(prefix=f"data_{index}.", suffix=".tmp", dir=group_dir)
    os.close(descriptor)
    try:
        torch.save(record, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
