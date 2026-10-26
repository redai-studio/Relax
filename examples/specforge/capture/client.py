# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Offline DSpark feature capture driver (v1 data path).

Produces SpecForge's offline feature files — one `torch.save` dict per sample
with exactly `input_ids` / `loss_mask` / `hidden_states` /
`target_last_hidden_states`, laid out as
`<output>/rows_<G>-<G+group>/data_<i>.ckpt` — which the SpecForge offline
trainer consumes with no SGLang dependency at all.

Split of responsibilities:

- **client side (this file)**: renders normalized messages with the model Jinja
  or DSv4 Python encoder, preserving tools and per-message learn flags. A CPU
  preflight writes bounded, temporary text/loss_spans rows before any server
  connection. Existing --preformatted corpora can also be consumed directly;
- **scheduler side (`patch.py`)**: stashes the two hidden-state
  tensors straight out of the model forward.

Why not SpecForge's `scripts/prepare_hidden_states.py`: its capture backend
forks SGLang's `ModelRunner` internals against 0.5.14, and upstream never ran
that path for DeepSeek-V4 (all 10 DSv4 recipes use online capture). See
`patch.py` for details.

Requires a running `examples.specforge.capture.server` (the model deliberately
outlives this client — see that module for why). Usage:

    python -m examples.specforge.capture \\
      --target-model-path <DSv4-Flash-0731 dir> \\
      --data-path <sharegpt_train.jsonl> \\
      --output-path <features dir> \\
      --draft-model-config <deepseek-v4-flash-dspark-official.json> \\
      --server-url http://127.0.0.1:31000 --max-length 131072 --num-samples 8

Each full sample is submitted as one request. The dedicated capture server uses
a separate `--prefill-tokens` budget (default 32768), so samples exceeding 65535
tokens retain their context across multiple forwards. Only the union of every
trainable span and its draft-model left context window is copied to the CPU and
stored; disjoint ranges are compacted back into one record so the original
sample's anchor pool is preserved. Preformatted rows are batch-tokenized in a
bounded one-batch-lookahead pipeline, so target prefill starts without retaining
the whole corpus in client memory. The client and server must use the same shared
`--capture-dir`; the default client directory is the sibling
`<output-path>_inflight`. The server must be restarted with the chunk-aware hook;
an existing single-forward server cannot produce this format.

One complete sample is assembled at a time; final `.ckpt` files are published
atomically. Missing, overlapping or replayed chunks fail the attempt and its
staging files are cleaned up. Rerunning creates fresh request identities and
requires an output directory without existing feature files.
"""

import argparse
import asyncio
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import torch

from examples.specforge.capture import chunks as capture_chunks
from examples.specforge.capture import staging as capture_staging
from examples.specforge.capture.config import (
    DEFAULT_PREFILL_TOKENS,
    capture_engine_options,
    validate_capture_server,
)
from examples.specforge.capture.config import (
    DSV4_MAX_PREFILL_TOKENS as DSV4_MAX_PREFILL_TOKENS,
)
from examples.specforge.capture.config import (
    DSV4_PAGE_SIZE as DSV4_PAGE_SIZE,
)
from examples.specforge.common.rendering import project_loss_spans
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

# Kept for callers of the original single-forward capture helpers.
DSV4_SWA_FULL_TOKENS_RATIO = 0.1
DEFAULT_DSPARK_SLIDING_WINDOW = 128
DEFAULT_TOKENIZE_BATCH_SIZE = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture DSpark offline features for DeepSeek-V4.")
    parser.add_argument("--target-model-path", required=True)
    parser.add_argument(
        "--data-path",
        required=True,
        help="Canonical JSONL produced by prepare_data (or rendered rows with --preformatted)",
    )
    parser.add_argument(
        "--preformatted",
        action="store_true",
        help="read existing {id, text, loss_spans, tokens} rows without rendering again",
    )
    parser.add_argument("--output-path", help="Feature output directory (required unless --validate-only)")
    parser.add_argument("--draft-model-config", help="draft config JSON (source of target_layer_ids)")
    parser.add_argument("--chat-template", help=argparse.SUPPRESS)
    parser.add_argument("--renderer", choices=("hf-jinja", "deepseek-v4-encoding"), default="hf-jinja")
    parser.add_argument("--encoding-path", help="DSv4 reference Python file; default: model/encoding/encoding_dsv4.py")
    parser.add_argument("--thinking-mode", choices=("chat", "thinking"), default=None, help="DSv4 encoding mode")
    parser.add_argument(
        "--drop-thinking", action="store_true", help="DSv4 encoding: drop unsupervised history reasoning"
    )
    parser.add_argument(
        "--reasoning-effort", choices=("low", "high", "max"), default=None, help="DSv4 encoding effort"
    )
    parser.add_argument("--template-kwargs", default="{}", help="JSON object passed to the model Jinja")
    parser.add_argument(
        "--validate-only", action="store_true", help="CPU rendering and loss-mask checks; no model server"
    )
    parser.add_argument("--rendered-output", help="Optional preformatted JSONL audit file produced during rendering")
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help=(
            "full request token limit; inferred from rendered data when omitted. Overlong samples fail without truncation"
        ),
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument(
        "--prefill-tokens",
        type=int,
        default=DEFAULT_PREFILL_TOKENS,
        help="in-process forward token budget, independent of --max-length",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help=(
            "requests per prefill batch. Raise for throughput; each retained in-flight token holds "
            "~32 KiB of captured features in the staging directory."
        ),
    )
    parser.add_argument(
        "--tokenize-batch-size",
        type=int,
        default=DEFAULT_TOKENIZE_BATCH_SIZE,
        help=(
            "texts per fast-tokenizer call. This is independent of the SGLang request batch and only bounds "
            "the client's CPU tokenization working set"
        ),
    )
    parser.add_argument("--file-group-size", type=int, default=2000)
    parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:31000",
        help="capture server started by examples.specforge.capture.server",
    )
    parser.add_argument(
        "--capture-dir",
        default=None,
        help="shared staging directory (default: sibling <output-path>_inflight); use the same path on server",
    )
    parser.add_argument("--request-timeout", type=float, default=1800.0)
    parser.add_argument("--server-wait-timeout", type=float, default=3600.0)
    parser.add_argument(
        "--in-process",
        action="store_true",
        help=(
            "build the SGLang engine in this process instead of calling a capture server. "
            "Simpler for one-shot/small captures, but the model dies with the driver."
        ),
    )
    parser.add_argument("--tp-size", type=int, default=8, help="only used with --in-process")
    parser.add_argument("--mem-fraction-static", type=float, default=0.85, help="only used with --in-process")
    args = parser.parse_args()
    if not args.validate_only and (not args.output_path or not args.draft_model_config):
        parser.error("capture requires --output-path and --draft-model-config (or use --validate-only)")
    if args.chat_template is not None:
        parser.error("--chat-template registry rendering was replaced by --renderer hf-jinja (model template)")
    if args.encoding_path and args.renderer != "deepseek-v4-encoding":
        parser.error("--encoding-path requires --renderer deepseek-v4-encoding")
    if args.preformatted and (args.rendered_output or args.encoding_path or args.renderer != "hf-jinja"):
        parser.error("--preformatted bypasses rendering; do not combine it with renderer options or --rendered-output")
    if args.max_length is not None and args.max_length < 1:
        parser.error("--max-length must be positive")
    if args.num_samples is not None and args.num_samples < 1:
        parser.error("--num-samples must be positive")
    try:
        args.template_kwargs = json.loads(args.template_kwargs)
    except json.JSONDecodeError as error:
        parser.error(f"invalid --template-kwargs: {error}")
    if not isinstance(args.template_kwargs, dict):
        parser.error("--template-kwargs must be a JSON object")
    if args.renderer == "hf-jinja" and (args.thinking_mode or args.reasoning_effort or args.drop_thinking):
        parser.error(
            "encoding thinking options require --renderer deepseek-v4-encoding; use --template-kwargs for Jinja"
        )
    if args.preformatted and args.template_kwargs:
        parser.error("--preformatted bypasses --template-kwargs")
    if args.renderer == "deepseek-v4-encoding" and args.template_kwargs:
        parser.error("--template-kwargs only applies to hf-jinja")
    algorithm = (
        "dflash"
        if args.draft_model_config and load_draft_sliding_window(args.draft_model_config) is None
        else "dspark"
    )
    capture_engine_options(args.max_length or 1, args.batch_size, args.prefill_tokens, algorithm=algorithm)
    if args.file_group_size < 1:
        parser.error("--file-group-size must be positive")
    if args.tokenize_batch_size < 1:
        parser.error("--tokenize-batch-size must be positive")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    return args


def _wait_for_server(server_url: str, timeout: float = 3600.0) -> None:
    """Block until the capture server answers /health_generate.

    The first request after startup can take many minutes on this cluster: the
    W4A16 Marlin MoE kernels JIT-compile on first use, which is also why the
    server runs with `--watchdog-timeout 3600`.
    """
    import time

    import requests

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{server_url}/health_generate", timeout=30).status_code == 200:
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
        from examples.specforge.common.draft_config import validate_dflash_config

        validate_dflash_config(config)
        return None
    if architectures and "DSparkV4DraftModel" not in architectures:
        raise ValueError(f"{draft_config_path} is not a DSparkV4 native-attention config; compact capture is unsafe")
    window = config.get("sliding_window", DEFAULT_DSPARK_SLIDING_WINDOW)
    if type(window) is not int or window < 1:
        raise ValueError(f"{draft_config_path} has invalid sliding_window={window!r}")
    return window


def load_conversations(data_path: str, limit) -> List[List[Dict[str, str]]]:
    conversations = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            conversation = row.get("conversations")
            if conversation:
                conversations.append(conversation)
            if limit is not None and len(conversations) >= limit:
                break
    return conversations


def load_preformatted(data_path: str, limit) -> List[Dict]:
    """Load rendered rows containing text and loss_spans.

    `loss_spans` are character offsets into `text`, not a token mask, so this
    file stays valid for any tokenizer-side change that does not alter the
    rendered string.
    """
    return [row for _, row in iter_preformatted_rows(data_path, limit)]


def iter_preformatted_rows(data_path: str, limit):
    """Yield non-empty preformatted rows with their stable output index."""
    index = 0
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("text"):
                yield index, row
                index += 1
            if limit is not None and index >= limit:
                return


def load_preformatted_metadata(data_path: str, limit) -> List[Dict]:
    """Scan declared lengths without retaining the multi-gigabyte text rows."""
    return [{"tokens": row.get("tokens")} for _, row in iter_preformatted_rows(data_path, limit)]


def resolve_max_length(preformatted: bool, rows: list, requested: Optional[int]) -> int:
    if not preformatted:
        return requested if requested is not None else 2048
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
        # DFlash's full attention needs the original positions and all context,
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
    indexed_rows: List[tuple], tokenizer, max_length: int, sliding_window: Optional[int]
) -> tuple:
    """Tokenize one bounded text batch and preserve each row's source index."""
    prepared = []
    skipped = 0
    encoded = tokenizer(
        [row["text"] for _, row in indexed_rows],
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    input_id_batches = encoded["input_ids"]
    offset_batches = encoded["offset_mapping"]
    if len(input_id_batches) != len(indexed_rows) or len(offset_batches) != len(indexed_rows):
        raise RuntimeError(
            f"tokenizer returned {len(input_id_batches)} id rows and {len(offset_batches)} offset rows "
            f"for a batch of {len(indexed_rows)} texts"
        )
    for (index, row), input_ids, offset_mapping in zip(
        indexed_rows,
        input_id_batches,
        offset_batches,
    ):
        if len(input_ids) != len(offset_mapping):
            raise RuntimeError(
                f"preformatted row {index} has {len(input_ids)} token ids but {len(offset_mapping)} tokenizer offsets"
            )
        expected = row.get("tokens")
        if expected is not None and len(input_ids) < max_length and len(input_ids) != expected:
            # A systematic mismatch means this tokenizer is not the one that
            # produced the file (wrong --target-model-path, or a model dir whose
            # chat_template.jinja changed), which would silently shift every
            # supervised span. Fail rather than capture garbage features.
            raise RuntimeError(
                f"preformatted row {index} tokenizes to {len(input_ids)} tokens but was written with "
                f"{expected}. The corpus was prepared with a different tokenizer than "
                "--target-model-path."
            )
        loss_mask = project_loss_spans(row.get("loss_spans") or [], offset_mapping)
        loss_mask = torch.tensor(loss_mask, dtype=torch.uint8)
        keep_ranges, loss_mask = build_compact_capture_plan(loss_mask, sliding_window)
        if not keep_ranges:
            skipped += 1
            continue
        # Keep the bounded producer/consumer working set compact. The final
        # record is widened to SpecForge's int64 format by `assemble_record`.
        prepared.append((index, torch.tensor(input_ids, dtype=torch.int32), loss_mask, keep_ranges))
    return prepared, skipped


def tokenize_preformatted(
    rows: List[Dict],
    tokenizer,
    max_length: int,
    sliding_window: Optional[int] = DEFAULT_DSPARK_SLIDING_WINDOW,
    tokenize_batch_size: int = DEFAULT_TOKENIZE_BATCH_SIZE,
) -> tuple:
    """Build ``(index, ids, eligible_mask, capture_ranges)`` records in bounded
    tokenizer batches."""
    if tokenize_batch_size < 1:
        raise ValueError("tokenize_batch_size must be positive")
    prepared = []
    skipped = 0
    indexed_rows = list(enumerate(rows))
    for offset in range(0, len(indexed_rows), tokenize_batch_size):
        batch, batch_skipped = _tokenize_preformatted_batch(
            indexed_rows[offset : offset + tokenize_batch_size],
            tokenizer,
            max_length,
            sliding_window,
        )
        prepared.extend(batch)
        skipped += batch_skipped
    return prepared, skipped


def iter_tokenized_preformatted_batches(
    data_path: str,
    limit,
    tokenizer,
    max_length: int,
    sliding_window: Optional[int],
    tokenize_batch_size: int,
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
        yield _tokenize_preformatted_batch(current_rows, tokenizer, max_length, sliding_window)
    if indexed_rows:
        yield _tokenize_preformatted_batch(indexed_rows, tokenizer, max_length, sliding_window)


def _fail_if_all_preformatted_skipped(rows: List[Dict], skipped: int, max_length: int, truncation_side: str) -> None:
    """Turn a zero-feature run into an actionable error."""
    if not rows or skipped != len(rows):
        return

    declared_lengths = [row.get("tokens") for row in rows if type(row.get("tokens")) is int]
    message = (
        f"all {len(rows)} preformatted samples have fewer than two consecutive supervised tokens after "
        f"{truncation_side} truncation to --max-length {max_length}"
    )
    if declared_lengths:
        over_limit = sum(length > max_length for length in declared_lengths)
        minimum, maximum = min(declared_lengths), max(declared_lengths)
        message += (
            f"; declared token lengths range from {minimum} to {maximum}, and {over_limit}/{len(declared_lengths)} "
            "rows exceed this limit"
        )
        if over_limit:
            message += (
                f". Increase --max-length to at least {maximum} to preserve every full row, or regenerate the "
                "corpus by selecting shorter complete conversations, then run prepare_data and capture again"
            )
        else:
            message += ". Check that loss_spans contain valid character ranges for the selected tokenizer"
    raise RuntimeError(message)


def batch_by_token_budget(prepared: List, max_requests: int, budget: int):
    """Pack single-forward requests; the chunked offline driver does not use
    this."""
    if max_requests < 1 or budget < 1:
        raise ValueError("max_requests and budget must be positive")
    batch: List = []
    batch_tokens = 0
    for item in prepared:
        tokens = int(item[1].shape[-1])
        if tokens > budget:
            raise ValueError("sample exceeds single-forward budget; use chunked capture")
        if batch and (len(batch) >= max_requests or batch_tokens + tokens > budget):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(item)
        batch_tokens += tokens
    if batch:
        yield batch


def squeeze_batch_dim(tensor: torch.Tensor) -> torch.Tensor:
    """`preprocess_conversations` returns per-sample tensors shaped `[1, seq]`.

    The offline feature format stores `input_ids` / `loss_mask` as 1-D `[seq]`
    (matching SpecForge's own `prepare_hidden_states.py`), and the supervision
    check below needs a flat sequence — a `[1, seq]` tensor would make
    `zip(values, values[1:])` empty and silently reject every sample.
    """
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        return tensor.squeeze(0)
    return tensor


def has_consecutive_supervised_tokens(loss_mask: torch.Tensor) -> bool:
    """DSpark needs at least two adjacent supervised tokens.

    Mirrors SpecForge's `specforge/data/loss_mask.py` check. It is re-applied
    here because the trainer-side check raises at *load* time, and truncation
    to `--max-length` can invalidate a sample that passed at conversation
    level.
    """
    values = loss_mask.tolist()
    return any(bool(a) and bool(b) for a, b in zip(values, values[1:]))


def _build_in_process_engine(args, inflight_dir: str, layer_ids: list):
    """In-process engine for one-shot captures (`--in-process`)."""
    import sglang
    from sglang.srt.entrypoints.engine import Engine as SGLangEngineClass

    from examples.specforge.capture.patch import (
        ENV_LAYER_IDS,
        ENV_OUTPUT_DIR,
        run_scheduler_process_with_capture,
    )

    os.environ[ENV_OUTPUT_DIR] = inflight_dir
    os.environ[ENV_LAYER_IDS] = ",".join(str(i) for i in layer_ids)
    os.environ["RELAX_SPECFORGE_CAPTURE_MODEL_TYPE"] = args.capture_model_type
    os.makedirs(inflight_dir, exist_ok=True)

    # Relax's SGLang patch exposes this as an overridable class attribute — the
    # seam through which the hook reaches each scheduler subprocess.
    SGLangEngineClass.run_scheduler_process_func = staticmethod(run_scheduler_process_with_capture)

    return sglang.Engine(
        model_path=args.target_model_path,
        tp_size=args.tp_size,
        trust_remote_code=True,
        mem_fraction_static=args.mem_fraction_static,
        **capture_engine_options(
            args.max_length, args.batch_size, args.prefill_tokens, algorithm=args.capture_algorithm
        ),
        **({"moe_runner_backend": "marlin"} if args.capture_algorithm == "dspark" else {}),
        watchdog_timeout=3600,
        skip_server_warmup=True,
        # The Engine default is log_level="error", which hides scheduler
        # progress — including the mHC TileLang prewarm and the first-call
        # Marlin MoE JIT, the two slow phases worth watching on a cold cache.
        log_level="info",
    )


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer

    from examples.specforge.capture.data import render_corpus, validate_preformatted
    from examples.specforge.common.rendering import DeepSeekV4Encoder, HFJinjaRenderer

    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path, trust_remote_code=True)
    if not tokenizer.is_fast:
        raise ValueError("Capture supervision projection requires a fast tokenizer")
    # This scope outlives capture's lookahead worker and cleans up on all exits.
    with tempfile.TemporaryDirectory(prefix="specforge-render-") as staging:
        if args.preformatted:
            report = validate_preformatted(
                args.data_path, tokenizer, limit=args.num_samples, max_length=args.max_length
            )
        else:
            if args.renderer == "deepseek-v4-encoding":
                path = args.encoding_path or str(Path(args.target_model_path) / "encoding" / "encoding_dsv4.py")
                renderer = DeepSeekV4Encoder(
                    path,
                    thinking_mode=args.thinking_mode or "thinking",
                    drop_thinking=args.drop_thinking,
                    reasoning_effort=args.reasoning_effort or "low",
                )
            else:
                renderer = HFJinjaRenderer(tokenizer, args.template_kwargs)
            rendered_path = args.rendered_output or str(Path(staging) / "corpus.jsonl")
            report = render_corpus(
                args.data_path, rendered_path, tokenizer, renderer, limit=args.num_samples, max_length=args.max_length
            )
            args.data_path = rendered_path
            # The source sample limit was applied before filtering, not to output rows.
            args.num_samples = None
        args.max_length = args.max_length or report["max_tokens"]
        logger.info(f"CPU capture validation: {json.dumps(report, ensure_ascii=False)}")
        if args.validate_only:
            return
        output_dir = Path(args.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        _capture(args, tokenizer)
        (output_dir / "render_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def _capture(args: argparse.Namespace, tokenizer) -> None:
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

    from transformers import AutoConfig

    target_config = AutoConfig.from_pretrained(args.target_model_path, trust_remote_code=True)
    args.capture_algorithm = "dflash" if sliding_window is None else "dspark"
    args.capture_model_type = target_config.model_type
    if args.capture_algorithm == "dflash":
        from examples.specforge.common.draft_config import load_draft_config, validate_dflash_target

        validate_dflash_target(load_draft_config(args.draft_model_config), target_config.to_dict())
    hidden_size = getattr(target_config, "text_config", target_config).hidden_size
    expected_aux_width = hidden_size * len(layer_ids)
    logger.info(
        f"capture layers={layer_ids}, hidden_size={hidden_size}, expected aux width={expected_aux_width}, "
        f"retained left window={sliding_window}"
    )

    rows = load_preformatted_metadata(args.data_path, args.num_samples)
    logger.info(f"scanned metadata for {len(rows)} rendered rows from {args.data_path}")
    args.max_length = resolve_max_length(True, rows, args.max_length)
    capture_engine_options(args.max_length, args.batch_size, args.prefill_tokens, algorithm=args.capture_algorithm)
    logger.info(f"full-request max length={args.max_length}")

    import requests

    engine = None
    if not args.in_process:
        _wait_for_server(args.server_url, args.server_wait_timeout)
        response = requests.get(f"{args.server_url}/server_info", timeout=30)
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
        if engine is not None:
            # Use the engine's existing loop, just as Engine.generate does,
            # with a deadline so a lost hook/worker cannot hang this driver.
            engine.loop.run_until_complete(
                asyncio.wait_for(
                    engine.async_generate(input_ids=token_batches, sampling_params=sampling_params, rid=rids),
                    timeout=args.request_timeout,
                )
            )
            return
        response = requests.post(
            f"{args.server_url}/generate",
            json={"rid": rids, "input_ids": token_batches, "sampling_params": sampling_params},
            timeout=args.request_timeout,
        )
        response.raise_for_status()

    skipped_short = 0
    full_tokens = retained_tokens = max_retained_length = 0

    written = skipped_nan = 0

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
            run_prefill(rids, [input_ids.tolist() for _, input_ids, _, _ in batch])
            # Materialize and publish ONE sample at a time, not the whole
            # multi-GB batch. Completion requires exact retained-range coverage.
            for rid, (index, input_ids, loss_mask, keep_ranges) in zip(rids, batch):
                staged = capture_chunks.collect(inflight_dir, rid, args.request_timeout)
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
                    _write_record(record, args.output_path, index, args.file_group_size)
                    written += 1
                del staged, compact_input_ids, compact_loss_mask, record
                capture_chunks.cleanup(inflight_dir, rid)
        except BaseException:
            # In-process engines are shut down below. For a shared HTTP
            # engine cancel only this attempt's requests, never other work.
            for rid in rids:
                capture_chunks.cleanup(inflight_dir, rid)
                if engine is None:
                    try:
                        response = requests.post(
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

    try:
        if args.in_process:
            engine = _build_in_process_engine(args, inflight_dir, layer_ids)

        tokenize_batch_size = getattr(args, "tokenize_batch_size", DEFAULT_TOKENIZE_BATCH_SIZE)
        tokenized_batches = iter_tokenized_preformatted_batches(
            args.data_path,
            args.num_samples,
            tokenizer,
            args.max_length,
            sliding_window,
            tokenize_batch_size,
        )
        sentinel = object()
        processed_rows = usable_rows = 0
        try:
            # Start tokenization only after the in-process engine has forked
            # its scheduler workers. A single one-batch lookahead overlaps
            # CPU tokenization with the current target-model prefill while
            # keeping the client memory bound independent of corpus size.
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
        _fail_if_all_preformatted_skipped(
            rows,
            skipped_short,
            args.max_length,
            getattr(tokenizer, "truncation_side", "right"),
        )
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
    finally:
        if engine is not None:
            engine.shutdown()

    if written == 0:
        raise RuntimeError(f"Capture produced no feature records ({skipped_nan} samples contained NaN/inf)")

    logger.info(
        f"capture done: wrote {written}, skipped {skipped_short} (no 2 consecutive supervised tokens "
        f"or empty), skipped {skipped_nan} (NaN/inf); incomplete/replayed chunks fail the run"
    )


def _assemble_record(payload, input_ids, loss_mask, expected_aux_width):
    """Thin wrapper over the shared implementation.

    Kept so the offline driver reads the same as before while there is exactly
    one copy of the pairing/validation logic
    (`capture_staging.assemble_record`), shared with the online capture pass.
    """
    return capture_staging.assemble_record(payload, input_ids, loss_mask, expected_aux_width=expected_aux_width)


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


if __name__ == "__main__":
    main()
