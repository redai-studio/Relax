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


def _pack(caches: list[DynamicCache], lengths: list[int]) -> DynamicCache:
    """Left-pad private copies. A request's cached keys retain their original rotary positions."""
    width = max(lengths)
    merged = DynamicCache()
    for i, layers in enumerate(zip(*caches, strict=True)):
        keys, values = [], []
        for layer, length in zip(layers, lengths, strict=True):
            key, value = layer[:2]
            if key.shape[-2] != length or value.shape[-2] != length:
                raise ValueError("Expected full prompt KV at every layer")
            pad = (0, 0, width - length, 0)
            keys.append(torch.nn.functional.pad(key, pad))
            values.append(torch.nn.functional.pad(value, pad))
        merged.update(torch.cat(keys), torch.cat(values), i)
    return merged


@torch.inference_mode()
def decode(model: Any, turns: list[Turn]) -> list[Result]:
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
    # Avoid materializing a full prompt by vocabulary matrix on models with last-token logits support.
    parameters = signature(model.forward).parameters
    last = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in parameters), None)
    kwargs = {last: 1} if last else {}
    caches, initial = [], []
    for turn in turns:
        # Keep prefill identical for the serial control and the batched candidate.
        output = model(input_ids=torch.tensor([turn.prompt], device=device), use_cache=True, **kwargs)
        if not isinstance(output.past_key_values, DynamicCache):
            raise ValueError("Expected a Transformers DynamicCache")
        initial.append(output.logits[0, -1].clone())
        caches.append(output.past_key_values)
        del output
    cache = caches[0] if len(caches) == 1 else _pack(caches, lengths)
    del caches
    scores = torch.stack(initial)
    positions = torch.tensor(lengths, device=device)[:, None]
    mask = (torch.arange(width + steps, device=device)[None, :] >= width - positions).long()
    active = list(range(len(turns)))
    ids = torch.empty((len(turns), steps), device=device, dtype=torch.long)
    logprobs = torch.empty_like(ids, dtype=torch.float32)
    rows = torch.arange(len(turns), device=device)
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


def benchmark(model: Any, turns: list[Turn], repeats: int) -> dict[str, Any]:
    if not 2 <= len(turns) <= 8 or repeats < 1:
        raise ValueError("Use 2 to 8 ready turns and at least one timed pair")

    def sync() -> None:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elif model.device.type == "mps":
            torch.mps.synchronize()

    pairs = []
    for trial in range(repeats + 1):
        outputs, times = {}, {}
        for mode in ("serial", "batch") if trial % 2 else ("batch", "serial"):
            sync()
            start = time.perf_counter()
            outputs[mode] = decode(model, turns) if mode == "batch" else [decode(model, [t])[0] for t in turns]
            sync()
            times[mode] = time.perf_counter() - start
        for left, right in zip(outputs["serial"], outputs["batch"], strict=True):
            if not torch.equal(left.ids, right.ids):
                raise ValueError("Different output token IDs, refusing to compare throughput")
            torch.testing.assert_close(left.logprobs, right.logprobs, rtol=0, atol=1e-3)
        if trial:
            pairs.append(times)
    serial = median(p["serial"] for p in pairs)
    batch = median(p["batch"] for p in pairs)
    return {
        "device": str(model.device),
        "prompt_tokens": [len(t.prompt) for t in turns],
        "decode_tokens": [t.steps for t in turns],
        "paired_seconds": pairs,
        "batch_wins": sum(p["batch"] < p["serial"] for p in pairs),
        "median_speedup": serial / batch,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--turns", type=Path, required=True, help="JSON list of chat prompts and replay lengths")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=4)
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
    json.dump(benchmark(model, turns, args.repeats), sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
