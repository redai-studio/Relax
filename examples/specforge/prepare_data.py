# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Convert an explicit local dataset to canonical SFT JSONL for capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.specforge.relax_adapter.corpus import iter_rows, normalize_row, validate_canonical_row
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from collections.abc import Sequence


logger = get_logger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-format", required=True, choices=("alpaca", "sharegpt", "openai-chat"))
    parser.add_argument("--data-path", required=True, type=Path, help="JSON/JSONL/Parquet file or dataset directory")
    parser.add_argument("--output-file", required=True, type=Path, help="Canonical messages JSONL for capture")
    parser.add_argument("--input-key", help="Override instruction/messages/conversations field")
    parser.add_argument("--label-key", help="SFT label field for Alpaca (default: output)")
    parser.add_argument("--metadata-key", default="metadata")
    parser.add_argument("--system-prompt", help="System prompt text, as in SFT")
    parser.add_argument("--conversation-key-map", type=json.loads, help="SFT JSON field/role mapping for chat formats")
    parser.add_argument("--tool-key", default="tools")
    parser.add_argument("--id-key")
    parser.add_argument("--on-error", choices=("error", "skip"), default="error")
    parser.add_argument("--sample-size", type=int, help="Maximum number of source rows to process")
    parser.add_argument("--split-eval", action="store_true", help="Write a deterministic 5%% evaluation split")
    args = parser.parse_args(argv)
    if args.label_key is not None and args.input_format != "alpaca":
        parser.error("--label-key is only used by --input-format alpaca")
    if args.conversation_key_map is not None and (
        not isinstance(args.conversation_key_map, dict)
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in args.conversation_key_map.items())
    ):
        parser.error("--conversation-key-map must be a JSON object mapping strings to strings")
    if args.sample_size is not None and args.sample_size <= 0:
        parser.error("--sample-size must be greater than zero")
    return args


def prepare_data(
    source: Path,
    output: Path,
    *,
    input_format: str,
    normalization_options: dict[str, Any] | None = None,
    sample_size: int | None = None,
    eval_output: Path | None = None,
    on_error: str = "error",
) -> None:
    """Normalize once; publish only after the complete conversion succeeds."""
    destinations = [output] if eval_output is None else [output, eval_output]
    source = source.resolve()
    if any(
        destination.resolve() == source or (source.is_dir() and source in destination.resolve().parents)
        for destination in destinations
    ):
        raise ValueError(
            "Training and evaluation outputs must differ from the input path and be outside input directories"
        )
    if len({destination.resolve() for destination in destinations}) != len(destinations):
        raise ValueError("Training and evaluation outputs must differ")
    temporary = []
    written = skipped = 0

    def skip_error(index: int, error: Exception) -> None:
        nonlocal skipped
        skipped += 1
        logger.warning(f"skipped sample {index}: {error}")

    rows = iter_rows(source, sample_size, on_error=skip_error if on_error == "skip" else None)
    try:
        with ExitStack() as stack:
            handles = []
            for destination in destinations:
                destination.parent.mkdir(parents=True, exist_ok=True)
                handle = stack.enter_context(
                    tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", dir=destination.parent, prefix=".prepare-", delete=False
                    )
                )
                temporary.append(Path(handle.name))
                handles.append(handle)
            for index, raw in rows:
                try:
                    row = normalize_row(raw, input_format, row_index=index, **(normalization_options or {}))
                    validate_canonical_row(row)
                except (ValueError, TypeError, KeyError) as error:
                    if on_error == "error":
                        raise ValueError(f"Invalid sample {index}: {error}") from error
                    skip_error(index, error)
                    continue
                split = int(
                    eval_output is not None and int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % 20 == 0
                )
                handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
        if written == 0:
            raise ValueError("No valid samples were prepared")
        for source_path, destination in zip(temporary, destinations):
            os.replace(source_path, destination)
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    logger.info(f"prepared {written} rows ({skipped} skipped) to {output}; render with capture")


def main(argv: Sequence[str] | None = None) -> Path:
    args = parse_args(argv)
    options = {
        key: getattr(args, key)
        for key in (
            "input_key",
            "label_key",
            "metadata_key",
            "system_prompt",
            "conversation_key_map",
            "tool_key",
            "id_key",
        )
    }
    prepare_data(
        args.data_path,
        args.output_file,
        input_format=args.input_format,
        normalization_options=options,
        sample_size=args.sample_size,
        eval_output=args.output_file.with_name(args.output_file.stem + "_test.jsonl") if args.split_eval else None,
        on_error=args.on_error,
    )
    return args.output_file


if __name__ == "__main__":
    main()
