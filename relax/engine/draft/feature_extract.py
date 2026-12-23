# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Extract EAGLE-3 target features with a HuggingFace target model.

This is the dev/debug feature producer for the standalone draft trainer. It is
not the production streaming path: features are materialized into the debug
fixture format so they can be trained, replayed and validated without a live
SGLang target service.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from relax.engine.draft.dataset import save_debug_feature_dataset
from relax.engine.draft.feature_contract import FeatureContract, hash_target_checkpoint
from relax.models.eagle3.config import Eagle3DraftConfig


TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_torch_dtype(name: str) -> torch.dtype:
    if name not in TORCH_DTYPES:
        raise ValueError(f"Unknown torch dtype={name!r}; expected one of {sorted(TORCH_DTYPES)}")
    return TORCH_DTYPES[name]


def load_jsonl_samples(path: str | Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    path_obj = Path(path)
    with path_obj.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                sample = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path_obj}:{line_number}: {error}") from error
            if not isinstance(sample, dict):
                raise ValueError(f"Line {line_number} in {path_obj} must decode to a JSON object")
            samples.append(sample)
    if not samples:
        raise ValueError(f"Data file contains no samples: {path_obj}")
    return samples


def resolve_target_aux_layers(
    target_checkpoint: str | Path,
    aux_layer_ids: tuple[int, ...] | list[int] | None,
) -> tuple[tuple[int, ...], int, int]:
    """Validate aux layer ids against the target config and return identity fields."""

    config = Eagle3DraftConfig.from_target_checkpoint(
        target_checkpoint,
        target_layer_ids=aux_layer_ids,
    )
    return config.target_layer_ids, config.target_hidden_size, config.vocab_size


def resolve_final_norm(model: torch.nn.Module) -> torch.nn.Module:
    """Locate the target's final norm module for teacher hidden states."""

    for attribute_path in ("model.norm", "transformer.ln_f", "model.final_layernorm", "norm"):
        module: Any = model
        for attribute in attribute_path.split("."):
            module = getattr(module, attribute, None)
            if module is None:
                break
        if module is not None:
            return module
    raise ValueError(
        "Cannot locate target final norm layer; expected model.norm, transformer.ln_f or model.final_layernorm"
    )


def load_target_model(
    target_checkpoint: str | Path,
    *,
    device: str | torch.device = "cpu",
    torch_dtype: torch.dtype = torch.float32,
) -> tuple[torch.nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = str(target_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            dtype=torch_dtype,
            trust_remote_code=False,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            torch_dtype=torch_dtype,
            trust_remote_code=False,
        )
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def tokenize_prompt_response(
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    max_seq_length: int,
    append_eos: bool,
) -> tuple[list[int], list[int]] | None:
    """Tokenize one sample into ``(input_ids, loss_mask)``."""

    if "prompt" in sample and "response" in sample:
        prompt_ids = tokenizer.encode(str(sample["prompt"]), add_special_tokens=False)
        response_ids = tokenizer.encode(str(sample["response"]), add_special_tokens=False)
        if (
            append_eos
            and tokenizer.eos_token_id is not None
            and (not response_ids or response_ids[-1] != tokenizer.eos_token_id)
        ):
            response_ids.append(tokenizer.eos_token_id)
        if not prompt_ids and tokenizer.bos_token_id is not None:
            prompt_ids = [tokenizer.bos_token_id]
        input_ids = [int(token_id) for token_id in prompt_ids + response_ids]
        loss_mask = [0] * len(prompt_ids) + [1] * len(response_ids)
    elif "text" in sample:
        input_ids = [int(token_id) for token_id in tokenizer.encode(str(sample["text"]), add_special_tokens=False)]
        loss_mask = [1] * len(input_ids)
    else:
        raise ValueError("Each feature sample must contain prompt/response or text")
    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        loss_mask = loss_mask[:max_seq_length]
    if len(input_ids) < 3 or sum(loss_mask) == 0:
        return None
    return input_ids, loss_mask


def tokenize_prompt_only(
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    max_prompt_tokens: int | None = None,
) -> list[int] | None:
    if "prompt" in sample:
        text = str(sample["prompt"])
    elif "text" in sample:
        text = str(sample["text"])
    else:
        raise ValueError("Each evaluation sample must contain prompt or text")
    token_ids = [int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False)]
    if len(token_ids) < 2 and tokenizer.bos_token_id is not None:
        token_ids = [int(tokenizer.bos_token_id)] + token_ids
    if max_prompt_tokens is not None and len(token_ids) > max_prompt_tokens:
        token_ids = token_ids[-max_prompt_tokens:]
    if len(token_ids) < 2:
        return None
    return token_ids


@torch.no_grad()
def extract_eagle3_features(
    target_checkpoint: str | Path,
    data_path: str | Path,
    *,
    output_dir: str | Path,
    aux_layer_ids: tuple[int, ...] | list[int] | None = None,
    max_seq_length: int = 1024,
    max_samples: int | None = None,
    contract_dtype: str = "float32",
    append_eos: bool = False,
    device: str | torch.device = "cpu",
    model_dtype: torch.dtype = torch.float32,
    shard_max_samples: int = 64,
    store_lm_head: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Materialize EAGLE-3 features for a JSONL dataset into a debug fixture."""

    if max_seq_length < 3:
        raise ValueError(f"max_seq_length must be >= 3, got {max_seq_length}")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    if contract_dtype not in ("float32", "float16"):
        raise ValueError(f"Debug feature fixtures support float32/float16, got {contract_dtype!r}")
    layer_ids, hidden_size, _ = resolve_target_aux_layers(target_checkpoint, aux_layer_ids)
    model, tokenizer = load_target_model(target_checkpoint, device=device, torch_dtype=model_dtype)
    final_norm = resolve_final_norm(model)
    samples_in = load_jsonl_samples(data_path)
    feature_dtype = np.dtype(contract_dtype)
    extracted: list[dict[str, Any]] = []
    skipped = 0
    for sample_index, sample in enumerate(samples_in):
        if max_samples is not None and len(extracted) >= max_samples:
            break
        tokenized = tokenize_prompt_response(
            tokenizer,
            sample,
            max_seq_length=max_seq_length,
            append_eos=append_eos,
        )
        if tokenized is None:
            skipped += 1
            continue
        input_ids, loss_mask = tokenized
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        outputs = model(
            input_ids=input_tensor,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Target model did not return hidden states")
        if max(layer_ids) + 1 >= len(hidden_states):
            raise ValueError(
                f"target_layer_ids={layer_ids} exceed available hidden_states length {len(hidden_states)}"
            )
        aux = torch.cat([hidden_states[layer_id + 1] for layer_id in layer_ids], dim=-1)[0]
        teacher = final_norm(hidden_states[-1][0])
        seq_len = len(input_ids)
        if aux.shape[0] != seq_len or teacher.shape[0] != seq_len:
            raise RuntimeError(
                f"Target feature length mismatch: aux={tuple(aux.shape)}, teacher={tuple(teacher.shape)}, "
                f"seq_len={seq_len}"
            )
        extracted.append(
            {
                "id": f"sample-{sample_index:06d}",
                "input_ids": np.asarray(input_ids, dtype=np.int64),
                "loss_mask": np.asarray(loss_mask, dtype=np.float32),
                "attention_mask": np.ones(seq_len, dtype=np.uint8),
                "aux_hidden_states": aux.detach().to(torch.float32).cpu().numpy().astype(feature_dtype, copy=False),
                "teacher_hidden_states": teacher.detach()
                .to(torch.float32)
                .cpu()
                .numpy()
                .astype(feature_dtype, copy=False),
            }
        )
        if log_fn is not None and (len(extracted) == 1 or len(extracted) % 10 == 0):
            log_fn(f"Extracted {len(extracted)} samples (skipped={skipped})")
    if not extracted:
        raise ValueError("No usable feature samples were produced")
    tokenizer_name = str(getattr(tokenizer, "name_or_path", "") or "")
    contract = FeatureContract(
        target_checkpoint_hash=hash_target_checkpoint(target_checkpoint),
        target_layer_ids=layer_ids,
        target_hidden_size=hidden_size,
        num_aux_hidden_states=len(layer_ids),
        dtype=contract_dtype,
        teacher_hidden_normed=True,
        tokenizer_name=tokenizer_name or None,
    )
    target_lm_head = None
    if store_lm_head:
        output_embeddings = model.get_output_embeddings()
        if output_embeddings is None or output_embeddings.weight is None:
            raise RuntimeError("Target model has no output embeddings to store as target_lm_head")
        target_lm_head = output_embeddings.weight.detach().to(torch.float32).cpu().numpy()
    index = save_debug_feature_dataset(
        output_dir,
        contract,
        extracted,
        shard_max_samples=shard_max_samples,
        target_lm_head=target_lm_head,
    )
    return {
        "index": index,
        "written_samples": len(extracted),
        "skipped_samples": skipped,
    }
