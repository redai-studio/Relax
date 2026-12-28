# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Rank-local, in-place restoration of a fresh Megatron SFT optimizer and
model."""

import copy
import hashlib
import os
import random
import tempfile
from collections.abc import Iterator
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


def _blocks(tensor: torch.Tensor) -> Iterator[torch.Tensor]:
    """Bound host staging even for large embeddings and strided views."""
    block_bytes = 64 * 1024 * 1024
    if tensor.nbytes <= block_bytes:
        if tensor.numel():
            yield tensor
    else:
        dim = max(range(tensor.ndim), key=tensor.size)
        for part in tensor.chunk(2, dim=dim):
            yield from _blocks(part)


class InitialState:
    """Restore the actual post-import tensors without re-entering Bridge collectives."""

    def __init__(self, actor: Any, tracker: Any) -> None:
        self.actor = actor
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
        # Keep only bounded update witnesses in host memory.
        params = [p for p in self.model.values() if p.requires_grad and p.numel() and p.is_contiguous()]
        self.samples = {
            p: p.detach().view(-1)[:2048].to("cpu", copy=True) for p in params[:: max(1, len(params) // 16)][:16]
        }
        self.cpu_bytes = sum(t.nbytes for t in self.samples.values())
        self.groups = []
        self.optimizers = list(_optimizers(actor.optimizer))
        tensors = dict.fromkeys(self.model.values())
        self.masters = {}
        for opt in self.optimizers:
            for index, group in enumerate(opt.param_groups):
                params = list(group["params"])
                tensors.update(dict.fromkeys(params))
                self.groups.append(
                    (
                        opt,
                        index,
                        [_identity(p) for p in params],
                        {k: copy.deepcopy(v) for k, v in group.items() if k != "params"},
                    )
                )
            if getattr(opt, "sub_optimizers", None):
                continue
            for param, state in opt.state.items():
                master = state.get("master_param")
                if master is not None:
                    scale = getattr(opt, "_scales", {}).get(param, {}).get("master_param")
                    self.masters[opt, param] = (master, scale)
                    tensors[master] = None
                    if scale is not None:
                        tensors[scale] = None

        # Save each rank's local state, including task heads, adapters, persistent buffers
        # and unrounded optimizer shards. Never serialize the backing storage of a view.
        self.tensors = tuple(tensors)
        self.snapshot = tempfile.TemporaryFile()
        try:
            for tensor in self.tensors:
                for block in _blocks(tensor.detach()):
                    host = torch.empty(block.shape, dtype=block.dtype, device="cpu")
                    host.copy_(block)
                    self.snapshot.write(host.view(-1).view(torch.uint8).numpy())
            self.snapshot.flush()
            os.fsync(self.snapshot.fileno())
            self.disk_bytes = self.snapshot.tell()
        except Exception:
            self.snapshot.close()
            raise

    def close(self) -> None:
        self.snapshot.close()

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
        for (opt, param), (master, scale) in self.masters.items():
            if opt.state.get(param, {}).get("master_param") is not master or (
                getattr(opt, "_scales", {}).get(param, {}).get("master_param") is not scale
            ):
                raise RuntimeError("Optimizer master or scale changed storage")

    @torch.no_grad()
    def restore_weights(self) -> None:
        self.validate()
        self.snapshot.seek(0)
        for tensor in self.tensors:
            for block in _blocks(tensor.detach()):
                source = torch.empty(block.shape, dtype=block.dtype, device="cpu")
                if self.snapshot.readinto(source.view(-1).view(torch.uint8).numpy()) != block.nbytes:
                    raise EOFError("Incomplete rank-local SFT snapshot")
                block.copy_(source)
        for param, sample in self.samples.items():
            if not torch.equal(param.view(-1)[: sample.numel()].cpu(), sample):
                raise RuntimeError("Restored weights differ from the initial training weights")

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
                scales = getattr(opt, "_scales", {}).get(param, {})
                for name in ("exp_avg", "exp_avg_sq"):
                    if name in scales:
                        scales[name].fill_(1)
                # Preallocated masters and their scales were restored byte-for-byte.
                # Only lazy Adam state needs the optimizer's fresh-start conversion.
                master = state.get("master_param")
                if master is not None and master is not param and (opt, param) not in self.masters:
                    if master.dtype == torch.int16:
                        master.zero_()
                    elif hasattr(opt, "set_scaled_state"):
                        opt.set_scaled_state(param, "master_param", param.detach().to(torch.float32, copy=True))
                    elif master.dtype == torch.float32:
                        master.copy_(param)
                    else:
                        raise RuntimeError(f"Missing set_scaled_state for lazy {master.dtype} Adam master")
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
