# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Offline feature capture, with lazy access to the original client helpers.

Run ``python -m examples.specforge.capture`` for the client and ``python -m
examples.specforge.capture.server`` for the dedicated server.
"""

from importlib import import_module
from typing import Any


__all__ = [
    "DEFAULT_DSPARK_SLIDING_WINDOW",
    "DEFAULT_PREFILL_TOKENS",
    "DEFAULT_TOKENIZE_BATCH_SIZE",
    "DSV4_MAX_PREFILL_TOKENS",
    "DSV4_PAGE_SIZE",
    "DSV4_SWA_FULL_TOKENS_RATIO",
    "batch_by_token_budget",
    "build_compact_capture_plan",
    "capture_engine_options",
    "compact_tensor_ranges",
    "has_consecutive_supervised_tokens",
    "iter_preformatted_rows",
    "iter_tokenized_preformatted_batches",
    "load_conversations",
    "load_draft_capture_layers",
    "load_draft_sliding_window",
    "load_preformatted",
    "load_preformatted_metadata",
    "main",
    "parse_args",
    "resolve_max_length",
    "squeeze_batch_dim",
    "tokenize_preformatted",
    "validate_capture_server",
]


def __getattr__(name: str) -> Any:
    # Keep imports such as ``from examples.specforge.capture import main``
    # working without loading the client when importing server/config helpers.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    client = import_module(f"{__name__}.client")
    return getattr(client, name)
