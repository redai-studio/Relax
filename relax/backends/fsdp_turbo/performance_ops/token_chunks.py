# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Keep narrow GEMMs on globally aligned token blocks without changing
parameters."""

from types import MethodType

import torch
import torch.nn.functional as F


def _blocks(hidden_states, module):
    chunk_size = module._relax_token_chunk_size
    rank, size = module._relax_token_cp_rank, module._relax_token_cp_size
    length = hidden_states.shape[1]
    left = (rank * length) % chunk_size if size > 1 else 0
    right = (-(left + length)) % chunk_size
    padded = F.pad(hidden_states, (0, 0, left, right))
    return padded.split(chunk_size, dim=1), left, length


def _linear(self, hidden_states):
    blocks, left, length = _blocks(hidden_states, self)
    outputs = [F.linear(block, self.weight, self.bias) for block in blocks]
    return torch.cat(outputs, dim=1)[:, left : left + length]


def _qhc(self, hidden_states):
    blocks, left, length = _blocks(hidden_states, self)
    outputs = [self._relax_unchunked_forward(block) for block in blocks]
    if self.block_inject_weight is None:
        return torch.cat(outputs, dim=1)[:, left : left + length]
    mixed = torch.cat([out[0] for out in outputs], dim=1)[:, left : left + length]
    injection = torch.cat([out[2] for out in outputs], dim=1)[:, left : left + length]
    return mixed, hidden_states, injection


def _moe(self, hidden_states):
    batch, length, hidden = hidden_states.shape
    blocks, left, _ = _blocks(hidden_states, self)
    # Only the shared expert needs chunking. Routing stays on the full local
    # sequence so the sparse-MoE block records one complete router row per
    # token, as the auxiliary loss expects.
    shared = torch.cat(
        [torch.sigmoid(self.shared_expert_gate(block)) * self.shared_expert(block) for block in blocks], dim=1
    )[:, left : left + length]
    flat = hidden_states.reshape(batch * length, hidden)
    _, weights, indices = self.gate(flat)
    expert = self.experts(flat, indices, weights)
    return expert.reshape(batch, length, hidden) + shared


def _mark_repeated(module, attribute, include_self=False):
    for child in module.modules():
        if include_self or child is not module:
            setattr(child, attribute, True)


def install_token_chunks(model, chunk_size):
    counts = {"linear": 0, "qhc": 0, "moe": 0}
    for module in model.modules():
        name = type(module).__name__
        projections = ()
        if name == "Qwen4ExpTextAttention":
            projections = (module.k_proj, module.v_proj)
        elif name == "Qwen4ExpTextGatedDeltaNet":
            projections = (module.in_proj_a, module.in_proj_b)
        for projection in projections:
            projection._relax_token_chunk_size = chunk_size
            projection._relax_token_cp_rank = 0
            projection._relax_token_cp_size = 1
            projection.forward = MethodType(_linear, projection)
            counts["linear"] += 1
        if name == "Qwen4ExpTextGatedResidual":
            module._relax_unchunked_forward = module.forward
            module._relax_token_chunk_size = chunk_size
            module._relax_token_cp_rank = 0
            module._relax_token_cp_size = 1
            module.forward = MethodType(_qhc, module)
            # The original forward runs once per chunk, so its children would
            # run rank-dependent numbers of collectives if sharded alone.
            _mark_repeated(module, "_relax_repeated_token_call")
            counts["qhc"] += 1
        elif name == "Qwen4ExpTextSparseMoeBlock":
            module._relax_token_chunk_size = chunk_size
            module._relax_token_cp_rank = 0
            module._relax_token_cp_size = 1
            module.forward = MethodType(_moe, module)
            _mark_repeated(module.shared_expert, "_relax_repeated_token_call", include_self=True)
            _mark_repeated(module.shared_expert_gate, "_relax_repeated_token_call", include_self=True)
            counts["moe"] += 1
    return counts


def initialize_token_distribution(turbo):
    from fsdp_turbo.distributed.context_parallel.ulysses.utils import get_ulysses_context

    _, rank, size = get_ulysses_context()
    for module in turbo.model.modules():
        if hasattr(module, "_relax_token_chunk_size"):
            module._relax_token_cp_rank = rank
            module._relax_token_cp_size = size
