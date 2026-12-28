# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Rank-local, in-place restoration of a fresh Megatron SFT optimizer and
model."""

import copy
import hashlib
import random
from typing import Any

import numpy as np
import torch


def _model_tensors(model: list) -> dict:
    tensors = {}
    for index, chunk in enumerate(model):
        for name, module in chunk.named_modules():
            for key, value in (*module._parameters.items(), *module._buffers.items()):
                if value is not None and key not in module._non_persistent_buffers_set:
                    tensors[index, name, key] = value
    return tensors


def _optimizers(optimizer: Any):
    for child in getattr(optimizer, "chained_optimizers", [optimizer]):
        inner = getattr(child, "optimizer", child)
        if inner is not None:
            yield inner
            yield from getattr(inner, "sub_optimizers", ())


def _identity(tensor: torch.Tensor) -> tuple:
    return id(tensor), tensor.data_ptr(), tensor.shape, tensor.dtype, tensor.device


class InitialState:
    """Reuse live training storage and reload the original HF weights for each replay."""

    def __init__(self, actor: Any, tracker: Any) -> None:
        self.actor = actor
        self.source = actor.args.hf_checkpoint
        self.tracker = tracker
        self.random = random.getstate(), np.random.get_state(), torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None
        self.tracked = copy.deepcopy(tracker.get_states())
        self.steps = actor.opt_param_scheduler.num_steps
        self.counters = {
            k: getattr(actor.args, k)
            for k in ("iteration", "consumed_train_samples", "consumed_valid_samples")
            if hasattr(actor.args, k)
        }
        self.model = _model_tensors(actor.model)
        self.storage = {k: _identity(v) for k, v in self.model.items()}
        # Keep only bounded update witnesses, never a second model or optimizer.
        params = [p for p in self.model.values() if p.requires_grad and p.numel() and p.is_contiguous()]
        self.samples = {
            p: p.detach().view(-1)[:2048].to("cpu", copy=True) for p in params[:: max(1, len(params) // 16)][:16]
        }
        self.cpu_bytes = sum(t.nbytes for t in self.samples.values())
        self.groups = []
        self.optimizers = list(_optimizers(actor.optimizer))
        for opt in self.optimizers:
            for index, group in enumerate(opt.param_groups):
                params = list(group["params"])
                self.groups.append(
                    (
                        opt,
                        index,
                        [_identity(p) for p in params],
                        {k: copy.deepcopy(v) for k, v in group.items() if k != "params"},
                    )
                )

    def validate(self) -> None:
        if self.storage != {k: _identity(v) for k, v in _model_tensors(self.actor.model).items()}:
            raise RuntimeError("Model parameters, buffers or shared storage changed")
        if [id(opt) for opt in _optimizers(self.actor.optimizer)] != [id(opt) for opt in self.optimizers]:
            raise RuntimeError("Optimizer identity changed")
        if sum(len(opt.param_groups) for opt in self.optimizers) != len(self.groups):
            raise RuntimeError("Optimizer parameter groups changed")
        for opt, index, identities, _ in self.groups:
            group = opt.param_groups[index]
            if [_identity(p) for p in group["params"]] != identities:
                raise RuntimeError("Optimizer shard storage changed")

    @torch.no_grad()
    def restore_weights(self) -> None:
        from relax.backends.megatron.checkpoint import _load_checkpoint_hf

        self.validate()
        # Use the same Bridge import and master-weight refresh as a fresh HF start.
        _load_checkpoint_hf(self.actor.model, self.actor.optimizer, self.actor.args, self.source)
        self.validate()
        for param, sample in self.samples.items():
            if not torch.equal(param.view(-1)[: sample.numel()].cpu(), sample):
                raise RuntimeError("Reloaded HF weights differ from the initial training weights")

    @torch.no_grad()
    def restore_optimizer(self) -> None:
        for chunk in self.actor.model:
            if hasattr(chunk, "zero_grad_buffer"):
                chunk.zero_grad_buffer()
        self.actor.optimizer.zero_grad()
        for opt in self.optimizers:
            # HDO shares its state entries with its children. Reset them only once.
            if getattr(opt, "sub_optimizers", None):
                continue
            for param, state in opt.state.items():
                for name in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if name in state:
                        if isinstance(state[name], torch.Tensor):
                            state[name].zero_()
                        else:
                            state[name] = 0
                # Precision-aware Adam can own a master directly, including BF16
                # trailing bits. HDO aliases already point at the refreshed parameter.
                master = state.get("master_param")
                if master is not None and master is not param:
                    if master.dtype == torch.int16:
                        master.zero_()
                    else:
                        master.copy_(param)
        for opt, index, _, metadata in self.groups:
            group = opt.param_groups[index]
            params = group["params"]
            group.clear()
            group.update(copy.deepcopy(metadata), params=params)
        scheduler = self.actor.opt_param_scheduler
        scheduler.num_steps = self.steps
        scheduler.step(0)
        for k, v in self.counters.items():
            setattr(self.actor.args, k, v)

    def restore_rng(self) -> None:
        python, numpy, cpu = self.random
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda)
        self.tracker.set_states(copy.deepcopy(self.tracked))

    @torch.no_grad()
    def update_sample(self) -> dict:
        """Small deterministic BF16 samples across layers for independent
        trajectory comparisons."""
        digest = hashlib.blake2b(digest_size=20)
        changed = total = 0
        for param, sample in self.samples.items():
            value = param.view(-1)[:2048].cpu()
            digest.update(value.view(torch.uint8).numpy())
            changed += int((value != sample).sum())
            total += value.numel()
        return dict(digest=digest.hexdigest(), changed=changed, elements=total)

    @torch.no_grad()
    def check_masters(self) -> int:
        checked = 0
        for opt in self.optimizers:
            for shard, master in getattr(opt, "param_to_inner_param", {}).items():
                if master is not shard:
                    if not torch.equal(shard, master.to(device=shard.device, dtype=shard.dtype)):
                        raise RuntimeError("HDO master differs from its updated model shard")
                    checked += shard.numel()
        return checked
