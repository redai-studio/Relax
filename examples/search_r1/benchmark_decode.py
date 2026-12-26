# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Replay a ready set of Search-R1 turns on one local full-attention Transformers replica."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from statistics import median
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


@dataclass(frozen=True)
class Turn:
    prompt: tuple[int, ...]
    steps: int


@dataclass(frozen=True)
class Result:
    ids: torch.Tensor
    logprobs: torch.Tensor


def _pack(caches: list[DynamicCache], widths: list[int]) -> DynamicCache:
    """Left-pad private copies. A request's cached keys retain their original rotary positions."""
    width = max(widths)
    merged = DynamicCache()
    for i, layers in enumerate(zip(*caches, strict=True)):
        keys, values = [], []
        for layer, length in zip(layers, widths, strict=True):
            key, value = layer[:2]
            if key.shape[-2] != length or value.shape[-2] != length:
                raise ValueError("Expected full prompt KV at every layer")
            pad = (0, 0, width - length, 0)
            keys.append(torch.nn.functional.pad(key, pad))
            values.append(torch.nn.functional.pad(value, pad))
        merged.update(torch.cat(keys), torch.cat(values), i)
    return merged


@dataclass(frozen=True)
class _Group:
    rows: list[int]
    width: int
    prefix: int = 0

    @property
    def prefill_positions(self) -> int:
        return self.prefix + len(self.rows) * (self.width - self.prefix)


def _prefill_plan(turns: list[Turn], share_prefix: bool) -> list[_Group]:
    """Split at the first different token if padding would cancel the savings."""
    groups = []

    def visit(rows: list[int]) -> None:
        if not share_prefix or len(rows) == 1:
            groups.extend(_Group([i], len(turns[i].prompt)) for i in rows)
            return
        prompts = [turns[i].prompt for i in rows]
        common = 0
        for tokens in zip(*prompts, strict=False):
            if len(set(tokens)) != 1:
                break
            common += 1
        lengths = [len(prompt) for prompt in prompts]
        # Each suffix needs a real last token for its first logits.
        group = _Group(rows, max(lengths), min(common, min(lengths) - 1))
        if group.prefill_positions < sum(lengths):
            groups.append(group)
            return

        # Each child is strictly smaller, including when a prompt ends at the split.
        children: dict[int, list[int]] = {}
        for i, prompt in zip(rows, prompts, strict=True):
            if len(prompt) == common:
                groups.append(_Group([i], len(prompt)))
            else:
                children.setdefault(prompt[common], []).append(i)
        for child in children.values():
            visit(child)

    visit(list(range(len(turns))))
    return groups


def _prefill(
    model: Any, turns: list[Turn], groups: list[_Group], mask: torch.Tensor
) -> tuple[torch.Tensor, DynamicCache]:
    # Avoid materializing a full prompt by vocabulary matrix on models with last-token logits support.
    parameters = signature(model.forward).parameters
    last = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in parameters), None)
    kwargs = {last: 1} if last else {}

    def forward(rows: list[tuple[int, ...]], **options: Any) -> tuple[torch.Tensor, DynamicCache]:
        output = model(input_ids=torch.tensor(rows, device=model.device), use_cache=True, **kwargs, **options)
        if not isinstance(output.past_key_values, DynamicCache):
            raise ValueError("Expected a Transformers DynamicCache")
        return output.logits[:, -1].clone(), output.past_key_values

    scores, caches = [], []
    offset = 0
    for group in groups:
        prompts = [turns[i].prompt for i in group.rows]
        prefix = group.prefix
        if prefix:
            _, cache = forward([prompts[0][:prefix]])
            cache.batch_repeat_interleave(len(prompts))
            suffixes = [(0,) * (group.width - len(p)) + p[prefix:] for p in prompts]
            local_mask = mask[offset : offset + len(prompts), -group.width :]
            positions = local_mask.cumsum(-1)[:, prefix:] - 1
            logits, cache = forward(suffixes, past_key_values=cache, attention_mask=local_mask, position_ids=positions)
        else:
            logits, cache = forward(prompts)
        offset += len(prompts)
        scores.append(logits)
        caches.append(cache)
    cache = caches[0] if len(caches) == 1 else _pack(caches, [g.width for g in groups])
    return torch.cat(scores), cache


@torch.inference_mode()
def decode(model: Any, turns: list[Turn], *, share_prefix: bool = False) -> list[Result]:
    """Generate exactly the requested number of greedy tokens per row, including any EOS inside the replay."""
    if not turns or any(not t.prompt or t.steps < 1 for t in turns):
        raise ValueError("Expected nonempty prompts and positive replay lengths")
    if model.training or getattr(model.config, "is_encoder_decoder", False):
        raise ValueError("Expected an eval-mode causal decoder")
    types = getattr(model.config, "layer_types", None) or []
    if getattr(model.config, "use_sliding_window", False) or any(t != "full_attention" for t in types):
        raise ValueError("Only full attention is supported")
    lengths = [len(t.prompt) for t in turns]
    width, steps = max(lengths), max(t.steps for t in turns)
    if width + steps > model.config.max_position_embeddings:
        raise ValueError("Padded replay exceeds model context")
    device = model.device
    groups = _prefill_plan(turns, share_prefix)
    active = [i for g in groups for i in g.rows]
    positions = torch.tensor([lengths[i] for i in active], device=device)[:, None]
    columns = torch.arange(width + steps, device=device)[None, :]
    # Physical order is group padding, prefix, suffix padding, suffix and generated tokens.
    if any(g.prefix for g in groups):
        layout = [(width - g.width, g.prefix) for g in groups for _ in g.rows]
        start, prefix = torch.tensor(layout, device=device).split(1, dim=1)
        mask = ((columns >= start) & (columns < start + prefix)) | (columns >= width - positions + prefix)
    else:
        mask = columns >= width - positions
    mask = mask.long()
    scores, cache = _prefill(model, turns, groups, mask[:, :width])
    ids = torch.empty((len(turns), steps), device=device, dtype=torch.long)
    logprobs = torch.empty_like(ids, dtype=torch.float32)
    rows = torch.tensor(active, device=device) if share_prefix else torch.arange(len(turns), device=device)
    for step in range(steps):
        chosen = scores.argmax(dim=-1, keepdim=True)
        ids[rows, step] = chosen[:, 0]
        logprobs[rows, step] = scores.float().log_softmax(-1).gather(1, chosen)[:, 0]
        keep = [i for i, row in enumerate(active) if step + 1 < turns[row].steps]
        if not keep:
            break
        if len(keep) != len(active):
            selected = torch.tensor(keep, device=device)
            cache.batch_select_indices(selected)
            active = [active[i] for i in keep]
            rows, chosen, positions, mask = (
                tensor.index_select(0, selected) for tensor in (rows, chosen, positions, mask)
            )
        output = model(
            input_ids=chosen,
            attention_mask=mask[:, : width + step + 1],
            position_ids=positions + step,
            past_key_values=cache,
            use_cache=True,
        )
        scores = output.logits[:, -1]
        cache = output.past_key_values
    return [Result(ids[i, : t.steps], logprobs[i, : t.steps]) for i, t in enumerate(turns)]


def benchmark(model: Any, turns: list[Turn], repeats: int, *, compare_prefix: bool = False) -> dict[str, Any]:
    if not 2 <= len(turns) <= 8 or repeats < 1:
        raise ValueError("Use 2 to 8 ready turns and at least one timed pair")

    def sync() -> None:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elif model.device.type == "mps":
            torch.mps.synchronize()

    control, candidate = ("batch", "shared") if compare_prefix else ("serial", "batch")
    pairs = []
    for trial in range(repeats + 1):
        outputs, times = {}, {}
        for mode in (control, candidate) if trial % 2 else (candidate, control):
            sync()
            start = time.perf_counter()
            if mode == "serial":
                outputs[mode] = [decode(model, [t])[0] for t in turns]
            else:
                outputs[mode] = decode(model, turns, share_prefix=mode == "shared")
            sync()
            times[mode] = time.perf_counter() - start
        for left, right in zip(outputs[control], outputs[candidate], strict=True):
            if not torch.equal(left.ids, right.ids):
                raise ValueError("Different output token IDs, refusing to compare throughput")
            torch.testing.assert_close(left.logprobs, right.logprobs, rtol=0, atol=1e-3)
        if trial:
            pairs.append(times)
    baseline = median(p[control] for p in pairs)
    elapsed = median(p[candidate] for p in pairs)
    report = {
        "device": str(model.device),
        "prompt_tokens": [len(t.prompt) for t in turns],
        "decode_tokens": [t.steps for t in turns],
        "paired_seconds": pairs,
        f"{candidate}_wins": sum(p[candidate] < p[control] for p in pairs),
        "median_speedup": baseline / elapsed,
    }
    if compare_prefix:
        groups = _prefill_plan(turns, True)
        report["shared_groups"] = [{"rows": g.rows, "prefix_tokens": g.prefix} for g in groups if g.prefix]
        report["prefill_positions"] = {
            "batch": sum(len(t.prompt) for t in turns),
            "shared": sum(g.prefill_positions for g in groups),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--turns", type=Path, required=True, help="JSON list of chat prompts and replay lengths")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--compare-prefix", action="store_true", help="Compare independent and shared prefill with batched decoding"
    )
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    turns = []
    for row in json.loads(args.turns.read_text()):
        text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        turns.append(Turn(tuple(tokens), row["steps"]))
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        )
        .float()
        .eval()
        .to(args.device)
    )
    json.dump(benchmark(model, turns, args.repeats, compare_prefix=args.compare_prefix), sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
