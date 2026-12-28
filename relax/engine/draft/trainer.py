# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-process trainer for debug EAGLE-3 feature fixtures."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch

from relax.engine.draft.dataset import DebugFeatureDataset
from relax.models.eagle3.loss import Eagle3TTTModel


def _to_torch_batch(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.from_numpy(batch["input_ids"]).to(device=device, dtype=torch.long),
        "loss_mask": torch.from_numpy(batch["loss_mask"]).to(device=device, dtype=torch.float32),
        "attention_mask": torch.from_numpy(batch["attention_mask"].astype(np.bool_)).to(
            device=device, dtype=torch.bool
        ),
        "aux_hidden_states": torch.from_numpy(batch["aux_hidden_states"]).to(device=device, dtype=torch.float32),
        "teacher_hidden_states": torch.from_numpy(batch["teacher_hidden_states"]).to(
            device=device, dtype=torch.float32
        ),
    }


def _cycle_batches(dataset: DebugFeatureDataset, batch_size: int, seed: int) -> Iterator[dict[str, np.ndarray]]:
    epoch = 0
    while True:
        for batch in dataset.iter_batches(batch_size, shuffle=True, seed=seed + epoch):
            yield batch
        epoch += 1


def run_local_draft_training(
    dataset: DebugFeatureDataset,
    ttt_model: Eagle3TTTModel,
    target_lm_head_weight: torch.Tensor,
    *,
    steps: int,
    batch_size: int = 1,
    learning_rate: float = 1e-4,
    device: str | torch.device = "cpu",
    seed: int = 42,
    log_interval: int = 1,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run ``steps`` optimizer updates on a debug feature fixture."""

    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    if log_interval <= 0:
        raise ValueError(f"log_interval must be positive, got {log_interval}")
    torch.manual_seed(seed)
    device_obj = torch.device(device)
    ttt_model.to(device_obj)
    ttt_model.train()
    target_head = target_lm_head_weight.detach().to(device=device_obj, dtype=torch.float32)
    trainable_parameters = [parameter for parameter in ttt_model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("EAGLE-3 draft model has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate)
    stream = _cycle_batches(dataset, batch_size, seed)
    history: list[dict[str, Any]] = []
    for step in range(1, steps + 1):
        batch = _to_torch_batch(next(stream), device_obj)
        optimizer.zero_grad(set_to_none=True)
        output = ttt_model(
            input_ids=batch["input_ids"],
            aux_hidden_states=batch["aux_hidden_states"],
            teacher_hidden_states=batch["teacher_hidden_states"],
            loss_mask=batch["loss_mask"],
            target_lm_head_weight=target_head,
            attention_mask=batch["attention_mask"],
        )
        loss = output["loss"]
        loss.backward()
        optimizer.step()
        if step % log_interval == 0 or step == steps:
            depth_acc = output["acc"].detach()
            depth_counts = output["counts"].detach()
            record = {
                "step": step,
                "loss": float(loss.detach().to("cpu")),
                "plosses": [float(ploss.detach().to("cpu")) for ploss in output["plosses"]],
                "correct": float((depth_acc * depth_counts).sum().to("cpu")),
                "count": float(depth_counts.sum().to("cpu")),
            }
            history.append(record)
            if log_fn is not None:
                log_fn(
                    f"step {record['step']}: loss={record['loss']:.6f} "
                    f"plosses={[round(value, 6) for value in record['plosses']]} "
                    f"correct={record['correct']:.0f}/{record['count']:.0f}"
                )
    return history
