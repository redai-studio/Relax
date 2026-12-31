# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Use the existing GDN training dispatch in both passes of a MoK-output
checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch


class GDNTrainingPath:
    """Keep the real autograd replay intact.

    Match its FlashQLA branch in the checkpoint's no-grad call.
    """

    def __init__(self, chunks: tuple, gdn_indices: tuple[int, ...]) -> None:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from flash_qla.ops.gated_delta_rule import chunk

        src = Path(chunk.__file__).resolve().parent
        expected = {
            "__init__.py": "23920e8e506ad21ede7a021fcbf387505054030111cf79369ab270ebdb352f16",
            "cp/context.py": "69272d6c1a71f6759ffd966e508fa159243e0c306c3516c7cbbb5a6d43c4b66a",
            "cp/preprocess.py": "33ef18369b1acfaea325203f543bf12086608473e42a3b0389bb6af7770de107",
            "blackwell/cp_fwd.py": "34f55d456b713424236c2d822c36f37756a0ffb673827ca2a0404b28b5b5f615",
        }
        for rel, sha in expected.items():
            if hashlib.sha256((src / rel).read_bytes()).hexdigest() != sha:
                raise RuntimeError("Unqualified FlashQLA source on worker")
        self.update = 1
        self.checks = []
        self.counts = Counter()
        self.sha = expected
        self.targets = []
        for part in chunks:
            for name, attn in part.named_modules():
                if ".language_model.decoder.layers." not in name or not name.endswith(".self_attention"):
                    continue
                i = int(name.split(".")[-2])
                if type(attn).__name__ != "GatedDeltaNet":
                    if i in gdn_indices:
                        raise RuntimeError("Unexpected full attention layer")
                    continue
                if i not in gdn_indices or attn.gated_delta_rule is not chunk_gated_delta_rule:
                    raise RuntimeError("Unrecognized GDN policy")
                self.targets.append(i)
                attn.gated_delta_rule = self.wrap(i, attn.gated_delta_rule)
        if tuple(self.targets) != gdn_indices:
            raise RuntimeError(f"Expected local GDN indices {gdn_indices}, got {self.targets}")

    def wrap(self, layer: int, original: Any) -> Any:
        from flash_qla.ops.gated_delta_rule.chunk import ChunkGatedDeltaRuleFunction

        from relax.models.qwen3_8.qsa_cp import _active_tape

        from .checkpoint import _FrozenIndexerTape

        def run(**kw):
            tape = _active_tape.get()
            if tape is None:
                return original(**kw)
            if type(tape) is not _FrozenIndexerTape or kw.get("cp_context") is not None:
                raise RuntimeError("Expected native single-layer TE checkpoint without inter-card GDN CP")
            q = kw["q"]
            if q.dtype != torch.bfloat16 or q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128:
                raise RuntimeError("Unsupported GDN query for the measured FlashQLA backend")
            if kw["initial_state"] is not None or kw["output_final_state"] or kw.get("cu_seqlens") is None:
                raise RuntimeError("Expected stateless packed GDN")
            # Match the verified FlashQLA expanded-head training call without constructing an autograd graph.
            if (
                kw["use_qk_l2norm_in_kernel"]
                or q.shape[2:] != (24, 128)
                or kw["v"].shape[2:] != (24, 128)
                or kw["k"].shape != q.shape
            ):
                raise RuntimeError("GDN expanded geometry or external normalization differs")
            if tape.replay:
                if not torch.is_grad_enabled() or not any(kw[k].requires_grad for k in ("q", "k", "v", "beta", "g")):
                    raise RuntimeError("Missing gradients on native checkpoint replay")
                self.counts[layer, "R"] += 1
                return original(**kw)
            if torch.is_grad_enabled() or torch.is_inference_mode_enabled():
                raise RuntimeError("Malformed first checkpoint invocation")
            self.counts[layer, "F"] += 1
            out, state = ChunkGatedDeltaRuleFunction.apply(
                q,
                kw["k"],
                kw["v"],
                kw["g"],
                kw["beta"],
                q.shape[-1] ** -0.5,
                None,
                False,
                kw["cu_seqlens"],
                False,
                False,
                True,
                True,
                None,
                False,
                True,
            )
            if state is not None or out.requires_grad:
                raise RuntimeError("Unexpected state or graph in checkpoint forward")
            if layer == self.targets[0] and self.update == 1:
                # Extra reference call on identical Q,K,V,g,beta. This output is diagnostic only.
                reference, end = original(**kw)
                if end is not None or out.shape != reference.shape or out.dtype != reference.dtype:
                    raise RuntimeError("Unexpected GDN reference format")
                self.compare(reference, out)
            return out, None

        return run

    @torch.no_grad()
    def compare(self, lhs: torch.Tensor, rhs: torch.Tensor) -> None:
        a, b = lhs.contiguous().view(-1), rhs.contiguous().view(-1)
        stats = []
        for start in range(0, a.numel(), 1 << 23):
            x = a[start : start + (1 << 23)]
            y = b[start : start + (1 << 23)]
            diff = x.float() - y.float()
            stats.append(
                torch.stack(
                    [
                        torch.count_nonzero(x != y).double(),
                        diff.abs().max().double(),
                        diff.square().sum().double(),
                        y.float().square().sum().double(),
                    ]
                )
            )
        totals = torch.stack(stats)
        final = torch.stack([totals[:, 0].sum(), totals[:, 1].max(), totals[:, 2].sum(), totals[:, 3].sum()])
        host = torch.empty(4, dtype=torch.float64, device="cpu", pin_memory=True)
        host.copy_(final, non_blocking=True)
        self.checks.append((torch.cuda.current_stream(a.device).record_event(), host, a.numel()))

    def finish(self, rank: int, update: int, n: int) -> dict:
        if self.update != update or self.counts != Counter({(i, t): n for i in self.targets for t in ("F", "R")}):
            raise RuntimeError("Missing aligned GDN forward or replay")
        calls = len(self.targets) * n
        summary = dict(F=calls, R=calls, qk_heads=24, v_heads=24, rank=rank, update=update, checksum=self.sha)
        if update == 1:
            if len(self.checks) != n or any(not e.query() for e, _, _ in self.checks):
                raise RuntimeError("Incomplete paired FlashQLA checks at optimizer entry")
            samples = [
                dict(
                    elements=numel,
                    mismatches=int(h.numpy()[0]),
                    max_abs=float(h.numpy()[1]),
                    squared_error=float(h.numpy()[2]),
                    squared_norm=float(h.numpy()[3]),
                )
                for _, h, numel in self.checks
            ]
            directory = Path(os.environ["QWEN38_RUN_DIR"]) / "gdn-alignment"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"rank-{rank}.json").write_text(
                json.dumps(dict(summary, samples=samples), allow_nan=False) + "\n"
            )
        self.reset_window()
        self.update += 1
        return summary

    def reset_window(self) -> None:
        self.checks.clear()
        self.counts.clear()
