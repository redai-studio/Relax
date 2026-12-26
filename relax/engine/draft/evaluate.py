# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Greedy speculative-decoding acceptance evaluation for exported EAGLE-3 drafts.

Proposal recursion mirrors the training alignment exactly: at each draft depth
the full draft sequence is shifted left, the depth cache is reused, and the
last-position logits propose the next token. The target then verifies the
proposal and contributes one bonus token per round unless EOS ends generation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from relax.engine.draft.export import load_draft_asset
from relax.engine.draft.feature_extract import (
    load_jsonl_samples,
    load_target_model,
    tokenize_prompt_only,
)
from relax.models.eagle3.model import Eagle3DraftModel


@dataclass(frozen=True)
class AcceptanceMetrics:
    samples: int
    drafted_tokens: int
    accepted_tokens: int
    completion_tokens: int
    verify_rounds: int

    @property
    def micro_accept_rate(self) -> float:
        return self.accepted_tokens / self.drafted_tokens if self.drafted_tokens else 0.0

    @property
    def micro_accept_length(self) -> float:
        return self.completion_tokens / self.verify_rounds if self.verify_rounds else 0.0

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["micro_accept_rate"] = self.micro_accept_rate
        result["micro_accept_length"] = self.micro_accept_length
        return result


def _accept_draft_round(
    proposals: list[int],
    target_tokens: list[int],
    *,
    eos_token_id: int | None,
    budget: int,
) -> tuple[list[int], int, bool]:
    """Return ``(new_tokens, accepted_count, finished)`` for one verify round."""

    accepted = 0
    hit_eos = False
    for offset, proposal in enumerate(proposals):
        if proposal != target_tokens[offset]:
            break
        accepted += 1
        if eos_token_id is not None and proposal == eos_token_id:
            hit_eos = True
            break
    new_tokens = proposals[:accepted]
    if not hit_eos:
        bonus_token = int(target_tokens[accepted])
        new_tokens.append(bonus_token)
        if eos_token_id is not None and bonus_token == eos_token_id:
            hit_eos = True
    return new_tokens[:budget], accepted, hit_eos


@torch.no_grad()
def propose_eagle3_tokens(
    draft_model: Eagle3DraftModel,
    prefix_ids: torch.Tensor,
    aux_hidden_states: torch.Tensor,
    ttt_length: int,
) -> list[int]:
    """Greedily propose ``ttt_length`` tokens for a ``[1, L]`` prefix."""

    if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1:
        raise ValueError(f"prefix_ids must have shape [1, L], got {tuple(prefix_ids.shape)}")
    prefix_len = int(prefix_ids.shape[1])
    if prefix_len < 2:
        raise ValueError(f"prefix must contain at least 2 tokens, got {prefix_len}")
    if aux_hidden_states.shape[:2] != (1, prefix_len):
        raise ValueError(
            f"aux_hidden_states shape {tuple(aux_hidden_states.shape)} does not match prefix length {prefix_len}"
        )
    if aux_hidden_states.shape[-1] != draft_model.fc.in_features:
        raise ValueError(
            f"aux_hidden_states last dim {aux_hidden_states.shape[-1]} != required {draft_model.fc.in_features}"
        )
    if ttt_length < 1:
        raise ValueError(f"ttt_length must be >= 1, got {ttt_length}")
    seq_len = prefix_len - 1
    config = draft_model.config
    if seq_len + ttt_length - 1 > config.max_position_embeddings:
        raise ValueError(
            f"prefix_len={prefix_len} with ttt_length={ttt_length} exceeds "
            f"max_position_embeddings={config.max_position_embeddings}"
        )

    device = prefix_ids.device
    compute_dtype = next(draft_model.parameters()).dtype
    sequence = [int(token_id) for token_id in prefix_ids[0].tolist()]
    proposals: list[int] = []
    hidden_states = draft_model.project_hidden_states(aux_hidden_states[:, :-1].to(dtype=compute_dtype))
    position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    cache_keys: torch.Tensor | None = None
    cache_values: torch.Tensor | None = None
    for depth in range(ttt_length):
        step_tokens = sequence[depth + 1 : depth + 1 + seq_len]
        if len(step_tokens) != seq_len:
            raise RuntimeError(f"Draft step {depth} needs {seq_len} tokens, got {len(step_tokens)}")
        step_ids = torch.tensor([step_tokens], dtype=torch.long, device=device)
        input_embeds = draft_model.embed_input_ids(step_ids).to(hidden_states.dtype)
        hidden_out, cache_keys, cache_values = draft_model.backbone(
            input_embeds=input_embeds,
            hidden_states=hidden_states,
            position_ids=position_ids,
            attention_mask=None,
            cache_keys=cache_keys,
            cache_values=cache_values,
        )
        logits = draft_model.compute_logits(hidden_out[:, -1, :])
        next_token = int(logits.argmax(dim=-1).item())
        proposals.append(next_token)
        sequence.append(next_token)
        hidden_states = draft_model.next_depth_hidden(hidden_out)
    return proposals


@torch.no_grad()
def evaluate_eagle3_draft(
    target_checkpoint: str | Path,
    draft_asset_dir: str | Path,
    data_path: str | Path,
    *,
    ttt_length: int = 3,
    max_new_tokens: int = 16,
    max_samples: int | None = None,
    device: str | torch.device = "cpu",
    model_dtype: torch.dtype = torch.float32,
    log_fn: Callable[[str], None] | None = None,
) -> AcceptanceMetrics:
    """Measure micro accept rate/length of an exported draft against the target."""

    if ttt_length < 1:
        raise ValueError(f"ttt_length must be >= 1, got {ttt_length}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    draft_model, draft_config = load_draft_asset(draft_asset_dir)
    draft_model.to(device)
    draft_model.eval()
    target_model, tokenizer = load_target_model(target_checkpoint, device=device, torch_dtype=model_dtype)
    target_config = getattr(target_model, "config", None)
    target_max_position = getattr(target_config, "max_position_embeddings", draft_config.max_position_embeddings)
    max_position = min(draft_config.max_position_embeddings, int(target_max_position))
    max_prompt_tokens = max_position - max_new_tokens - ttt_length - 1
    if max_prompt_tokens < 2:
        raise ValueError(
            f"max_position={max_position} leaves no room for max_new_tokens={max_new_tokens} "
            f"and ttt_length={ttt_length}"
        )
    samples_in = load_jsonl_samples(data_path)
    layer_ids = draft_config.target_layer_ids

    total_samples = 0
    total_drafted = 0
    total_accepted = 0
    total_completion = 0
    total_rounds = 0
    for sample_index, sample in enumerate(samples_in):
        if max_samples is not None and total_samples >= max_samples:
            break
        prompt_ids = tokenize_prompt_only(tokenizer, sample, max_prompt_tokens=max_prompt_tokens)
        if prompt_ids is None:
            continue
        tokens = list(prompt_ids)
        drafted = 0
        accepted = 0
        completion = 0
        rounds = 0
        while completion < max_new_tokens:
            prefix_len = len(tokens)
            if prefix_len < 2:
                break
            prefix_ids = torch.tensor([tokens], dtype=torch.long, device=device)
            target_output = target_model(
                input_ids=prefix_ids,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden_states = target_output.hidden_states
            if hidden_states is None:
                raise RuntimeError("Target model did not return hidden states during evaluation")
            if max(layer_ids) + 1 >= len(hidden_states) - 1:
                raise ValueError(
                    f"draft target_layer_ids={layer_ids} exceed intermediate hidden states available in "
                    f"{len(hidden_states)} entries"
                )
            if target_output.logits.shape[-1] != draft_config.vocab_size:
                raise ValueError(
                    f"draft vocab_size={draft_config.vocab_size} does not match target vocab "
                    f"{target_output.logits.shape[-1]}"
                )
            aux = torch.cat([hidden_states[layer_id + 1] for layer_id in layer_ids], dim=-1)
            steps = min(ttt_length, max_new_tokens - completion)
            proposals = propose_eagle3_tokens(draft_model, prefix_ids, aux, steps)
            candidate_ids = torch.tensor([tokens + proposals], dtype=torch.long, device=device)
            verify_output = target_model(
                input_ids=candidate_ids,
                use_cache=False,
                return_dict=True,
            )
            verify_logits = verify_output.logits
            target_tokens = verify_logits[0, prefix_len - 1 : prefix_len + steps, :].argmax(dim=-1).tolist()
            budget = max_new_tokens - completion
            new_tokens, accepted_this_round, finished = _accept_draft_round(
                proposals,
                target_tokens,
                eos_token_id=tokenizer.eos_token_id,
                budget=budget,
            )
            tokens.extend(new_tokens)
            drafted += steps
            accepted += accepted_this_round
            completion += len(new_tokens)
            rounds += 1
            if finished:
                break
        total_samples += 1
        total_drafted += drafted
        total_accepted += accepted
        total_completion += completion
        total_rounds += rounds
        if log_fn is not None:
            log_fn(f"sample {sample_index}: accepted={accepted}/{drafted} completion={completion} rounds={rounds}")
    if total_samples == 0:
        raise ValueError("No evaluation samples produced a usable prompt")
    return AcceptanceMetrics(
        samples=total_samples,
        drafted_tokens=total_drafted,
        accepted_tokens=total_accepted,
        completion_tokens=total_completion,
        verify_rounds=total_rounds,
    )
