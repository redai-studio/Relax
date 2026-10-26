# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Driver-side reader for the rid-keyed capture staging directory.

The scheduler process writes `{rid}.pt` (captured) or `{rid}.skipped` (chunked,
so unusable) — see `examples/specforge/capture/patch.py`. This module is the
other half: it waits for one of the two to appear for each rid of a batch, then
assembles SpecForge's four-tensor record by pairing the captured hidden states
with the `input_ids` / `loss_mask` the driver computed client-side.

Shared by both drivers (offline `capture/client.py`, online
`online/capture_pass.py`) so the staging contract has one implementation.

Why polling a directory rather than a queue or a return value: the scheduler runs
in a separate OS process that Relax does not own the entry point of, and the
capture hook sits inside a model `forward` — the only cheap channel out is the
filesystem. The single-rename publish in the hook is what makes polling safe.

The one failure mode this must not have is waiting forever: an engine that never
runs the hook (wrong model, patch not installed, a request that errored before
prefill) would otherwise hang the driver with no diagnosis. Hence a per-batch
deadline and an explicit list of which rids never arrived.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from examples.specforge.capture.patch import capture_path, skipped_path
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class CaptureTimeout(RuntimeError):
    """Some rids produced neither a capture nor a skip marker in time."""


@dataclass
class BatchCaptures:
    """Outcome of collecting one batch."""

    captured: Dict[str, Any] = field(default_factory=dict)
    skipped: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)


def collect(
    staging_dir: str,
    rids: Sequence[str],
    *,
    timeout_s: float = 600.0,
    poll_interval_s: float = 0.05,
    clock=time.monotonic,
    sleep=time.sleep,
    load=None,
) -> BatchCaptures:
    """Wait for every rid in `rids` to resolve, then return the results.

    `load` is injectable so the polling logic is testable without torch.
    `timeout_s=0` means a single non-blocking pass.
    """
    if load is None:
        import torch

        def load(path):
            return torch.load(path, weights_only=False)

    pending = list(dict.fromkeys(rids))  # de-dup, preserve order
    result = BatchCaptures()
    deadline = clock() + timeout_s

    while pending:
        still_pending = []
        for rid in pending:
            path = capture_path(staging_dir, rid)
            if os.path.exists(path):
                result.captured[rid] = load(path)
                continue
            if os.path.exists(skipped_path(staging_dir, rid)):
                result.skipped.append(rid)
                continue
            still_pending.append(rid)
        pending = still_pending
        if not pending:
            break
        # `>=`, not `>`: with `timeout_s=0` (meaning "one non-blocking pass")
        # a strict comparison never fires when the clock has not ticked, and the
        # loop spins forever.
        if clock() >= deadline:
            result.missing = pending
            break
        sleep(poll_interval_s)

    if result.missing:
        raise CaptureTimeout(
            f"{len(result.missing)} of {len(rids)} requests produced no capture within {timeout_s}s "
            f"(first few: {result.missing[:4]}). Either the capture hook is not installed in the "
            f"scheduler process, or those requests never reached a prefill forward."
        )
    return result


def cleanup(staging_dir: str, rids: Sequence[str]) -> None:
    """Delete a batch's staging files.

    Not optional housekeeping: at ~32 KiB per token per sample the staging
    directory would outgrow the feature store it feeds. Errors are logged and
    swallowed — a leaked temp file must not fail a capture run.
    """
    for rid in rids:
        for path in (capture_path(staging_dir, rid), skipped_path(staging_dir, rid)):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning(f"could not remove staging file {path}: {e}")


def assemble_record(
    staged: Dict[str, Any],
    input_ids,
    loss_mask,
    *,
    expected_aux_width: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Pair captured hidden states with client-side ids into the 4-tensor
    record.

    Returns None when the features contain non-finite values — the upstream
    capture script drops those silently; callers here count them so a corrupted
    subset is visible rather than inferred.

    Shape errors raise: they mean the capture layer set and the draft config
    disagree, or the slicing is wrong, and every subsequent sample would be
    wrong the same way.
    """
    import torch

    aux = staged["hidden_states"]
    last_hidden = staged["target_last_hidden_states"]

    if expected_aux_width is not None and aux.shape[-1] != expected_aux_width:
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
