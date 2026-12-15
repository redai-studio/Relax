# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run-local, read-only score diagnostics.

No rescore or probability substitution.
"""

import os
import struct
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from itertools import count
from pathlib import Path

import torch
import triton
import triton.language as tl


# Signed int32 bit patterns. Logits and hidden use the exact FP32 promotion
# so a BF16 head and the server's FP32 copy compare on the same representation.
COLUMNS = (
    "token",
    "score",
    "hidden_a",
    "hidden_b",
    "logits_a",
    "logits_b",
    "log_probs_a",
    "log_probs_b",
    "target_logit",
    "max_logit",
    "max_log_prob",
)
KEY = "q4_score_rows"


@triton.jit
def _row_bits(X, OUT, STRIDE, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(X + row * STRIDE + col, col < WIDTH, 0.0).to(tl.float32)
    word = val.to(tl.uint32, bitcast=True)
    salt = col.to(tl.uint32) * 0x9E3779B1
    mix = word ^ salt
    mix = (mix ^ (mix >> 16)) * 0x7FEB352D
    mix = (mix ^ (mix >> 15)) * 0x846CA68B
    mix = mix ^ (mix >> 16)
    # Exact modular sums, without floating-point atomics.
    pos = (row * tl.num_programs(1) + tile) * 2
    tl.store(OUT + pos, tl.sum(tl.where(col < WIDTH, mix, 0).to(tl.int32), 0))
    tl.store(OUT + pos + 1, tl.sum(tl.where(col < WIDTH, mix * (salt | 1), 0).to(tl.int32), 0))


def row_bits(x: torch.Tensor) -> torch.Tensor:
    n, width = x.shape
    if not n or x.stride(1) != 1:
        raise ValueError(f"Unexpected probe rows {x.shape} {x.stride()}")
    tiles = triton.cdiv(width, 2048)
    parts = torch.empty((n, tiles, 2), device=x.device, dtype=torch.int32)
    _row_bits[(n, tiles)](x, parts, x.stride(0), width, 2048)
    return parts.sum(1, dtype=torch.int32)


@torch.no_grad()
def summarize(hidden: torch.Tensor, logits: torch.Tensor, log_probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    ids = ids.reshape(-1, 1).long()
    if hidden.ndim != 2 or len(hidden) != len(ids) or logits.shape != log_probs.shape or len(logits) != len(ids):
        raise ValueError("Inconsistent score row alignment")
    # With x-max-log(sum(exp(x-max))), max(log_probs) is the native
    # negative log of the shifted denominator. Never recompute logsumexp here.
    scalars = torch.cat(
        (logits.gather(1, ids).float(), logits.amax(1, keepdim=True).float(), log_probs.amax(1, keepdim=True).float()),
        1,
    )
    selected = log_probs.gather(1, ids).float()
    return torch.cat(
        (
            ids.int(),
            selected.view(torch.int32),
            row_bits(hidden),
            row_bits(logits),
            row_bits(log_probs),
            scalars.view(torch.int32),
        ),
        1,
    )


@dataclass
class CommittedRows:
    rows: torch.Tensor
    stages: torch.Tensor

    def copy_to_host(self, copy_tensor):
        return CommittedRows(copy_tensor(self.rows), copy_tensor(self.stages))

    def consume(self, batch, commits):
        # The scheduler has already discarded speculative/overlap surplus and
        # unfinished prefill chunks. Requeued requests retain committed offsets.
        serial = next(_batch_id)
        inputs = zip(batch.reqs, commits, self.rows.tolist(), self.stages.numpy(), strict=True)
        for slot, (req, commit, row, stages) in enumerate(inputs):
            if commit is None:
                continue
            if req.customized_info is None:
                req.customized_info = {}
            rows = req.customized_info.setdefault(KEY, [])
            if commit.output_index != len(rows) or commit.token_ids != (row[0],):
                raise RuntimeError(f"Score probe out of order for {req.rid} at {commit.output_index}")
            rows.append(row)
            append_stage(req, commit, row, stages, serial, len(batch.reqs), slot)


def save_response(sample, meta: dict, ids, scores) -> None:
    import numpy as np

    rows = np.asarray(meta.pop(KEY), dtype=np.int32)
    if (
        rows.shape != (len(ids), len(COLUMNS))
        or not np.array_equal(rows[:, 0], ids)
        or not np.array_equal(rows[:, 1], np.asarray(scores, dtype=np.float32).view(np.int32))
    ):
        raise RuntimeError(f"Missing or shifted score evidence for {sample.index}")
    sample.metadata[KEY] = rows
    sample.metadata["q4_score_rid"] = meta.get("id")


# PP1: each model forward precedes its own compact response-head blocks.
# Old and Grad are paired by the existing independent packed-input witness.
_old = deque()
_active = None
_hidden = None


def begin(training: bool) -> None:
    global _active
    _active = []
    if not training:
        _old.append(_active)


def head_input(hidden: torch.Tensor) -> None:
    global _hidden
    if _active is not None:
        _hidden = hidden.detach()


def observe(logits: torch.Tensor, log_probs: torch.Tensor, ids: torch.Tensor) -> None:
    global _hidden
    if _active is not None and _hidden is not None:
        if len(ids):
            _active.append(summarize(_hidden, logits, log_probs, ids))
        _hidden = None


def finish(old: torch.Tensor, grad: torch.Tensor) -> dict[str, torch.Tensor]:
    global _active, _hidden
    blocks, _active, _hidden = _active, None, None
    pair = {}
    for key, parts, native in (("old_rows", _old.popleft(), old), ("grad_rows", blocks, grad)):
        rows = torch.cat(parts).cpu() if parts else torch.empty((0, len(COLUMNS)), dtype=torch.int32)
        if not torch.equal(rows[:, 1], native.detach().reshape(-1).cpu().view(torch.int32)):
            raise RuntimeError(f"{key} does not match native logprob bits")
        pair[key] = rows
    if not torch.equal(pair["old_rows"][:, 0], pair["grad_rows"][:, 0]):
        raise RuntimeError("Old/Grad probe target order differs")
    return pair


def first_difference(path: Path, record: dict) -> dict:
    """On error only: join one CP-local row to the actual generation, without
    scoring."""
    import numpy as np

    mb = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=False)
    rolled, old, grad = (mb[k].reshape(-1).view(torch.int32) for k in ("rollout", "old", "grad"))
    disagree = (old != rolled) | (grad != rolled)
    row = int(disagree.nonzero()[0].item())
    remaining = row
    for sample, intervals in enumerate(record["local_target_intervals"]):
        for lo, hi in intervals:
            if remaining < hi - lo:
                break
            remaining -= hi - lo
        else:
            continue
        break
    else:
        raise ValueError("Disagreement outside target ranges")
    ids = mb["tokens"][sample].reshape(-1).tolist()
    response_index = lo + remaining - len(ids) + record["response_lengths"][sample]
    if not 0 <= response_index < record["response_lengths"][sample]:
        raise ValueError("Not a response position")
    step = record["actor_step_id"][0]
    dump = path.parents[2] / f"rollout-{step}.pt"
    data = torch.load(dump, map_location="cpu", weights_only=False, mmap=True)
    matches = []
    for x in data["samples"]:
        if x["tokens"] == ids and x["response_length"] == record["response_lengths"][sample]:
            probe = x["metadata"][KEY][response_index]
            if int(probe[1]) == int(rolled[row]):
                matches.append((x, probe))
    if len(matches) != 1:
        return dict(error="Ambiguous or missing rollout trace", matches=len(matches), local_row=row)
    item, server = matches[0]
    obs = {"rollout": server, "old": mb["old_rows"][row].numpy(), "grad": mb["grad_rows"][row].numpy()}
    token = ids[lo + remaining]
    if any(int(a[0]) != token for a in obs.values()):
        raise ValueError("Disagreement in target token identity")
    stages = (
        ("head_input", (2, 3)),
        ("logits", (4, 5, 8, 9)),
        ("log_softmax", (6, 7, 10)),
        ("selected_logprob", (1,)),
    )
    changed = [name for name, cols in stages if any(len({int(a[j]) for a in obs.values()}) != 1 for j in cols)]
    values = {
        k: {name: float(a[j].view(np.float32)) for j, name in enumerate(COLUMNS) if j in (1, 8, 9, 10)}
        for k, a in obs.items()
    }
    return dict(
        sample_index=item["index"],
        response_index=response_index,
        token=token,
        rid=item["metadata"].get("q4_score_rid"),
        changed=changed,
        values=values,
        columns=list(COLUMNS),
        bits={k: a.tolist() for k, a in obs.items()},
        note="Diagnostic hashes may collide. The stop decision uses native FP32 score bits only.",
    )


# TP0 observes the last row of each extend, or each decode row. Graphs
# share this allocation. Each result snapshots its own prefix before overlap.
_STAGES = 80
_stage_bits = None
_stage_index = None


@torch.no_grad()
def stage_sample(stage: int, x: torch.Tensor, batch) -> None:
    global _stage_bits, _stage_index
    if x.ndim != 2 or x.stride(1) != 1 or not 0 <= stage < _STAGES:
        raise ValueError(f"Invalid stage {stage}, input shape {x.shape}, strides {x.stride()}")
    if _stage_bits is None:
        _stage_bits = torch.empty((64, _STAGES + 2, 2), dtype=torch.int32, device=x.device)
    extend = batch.forward_mode.is_extend()
    if stage == 0:
        if len(batch.req_pool_indices) > len(_stage_bits):
            raise ValueError("The Qwen4 trace covers at most 64 concurrent sequences")
        loc = batch.out_cache_loc
        if extend:
            _stage_index = (batch.extend_start_loc + batch.extend_seq_lens - 1).long()
            loc = loc.index_select(0, _stage_index)
        current = _stage_bits[: len(loc)]
        current[:, _STAGES, 0].copy_(batch.req_pool_indices)
        current[:, _STAGES, 1].copy_(loc)
        current[:, _STAGES + 1, 0].copy_(batch.seq_lens)
        if extend:
            current[:, _STAGES + 1, 1].copy_(batch.extend_seq_lens)
        else:
            current[:, _STAGES + 1, 1].zero_()
    if extend:
        x = x.index_select(0, _stage_index)
    _stage_bits[: len(x), stage].copy_(row_bits(x))


def sampled_stages(n: int) -> torch.Tensor:
    return _stage_bits[:n].clone()


# Persist scheduler observations only after a committed final token. No extra
# response metadata, scores or tensors are passed back to the training code.
_batch_id = count()
TRACE_WIDTH = 2 * _STAGES + 4 + 5 + len(COLUMNS)


def trace_path(rid: str) -> Path:
    stem = sha256(str(rid).encode()).hexdigest()
    return Path(os.environ["QWEN4_STAGE_EVIDENCE_DIR"]) / stem[:2] / (stem + ".bin")


def append_stage(req, commit, row, stages, serial: int, size: int, slot: int) -> None:
    buf = getattr(req, "_q4_trace_bytes", None)
    if buf is None:
        buf = req._q4_trace_bytes = bytearray()
    if len(buf) != commit.output_index * TRACE_WIDTH * 4:
        raise RuntimeError(f"Stage offset mismatch {req.rid}")
    buf.extend(stages.tobytes())
    buf.extend(struct.pack("=5i", os.getpid(), serial, size, slot, req.retraction_count))
    buf.extend(struct.pack("=11i", *row))
    if req.finished():
        dst = trace_path(req.rid)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as f:
            f.write(buf)
        del req._q4_trace_bytes
