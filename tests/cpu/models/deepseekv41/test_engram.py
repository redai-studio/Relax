# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-only Engram tests; run in the remote Megatron environment."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch


pytest.importorskip("megatron.core.extensions.transformer_engine")

from relax.models.deepseekv41.engram import (  # noqa: E402
    DeepSeekV41Engram,
)


def _bare_engram() -> DeepSeekV41Engram:
    """Initialize only CPU helpers, without TE construction or CUDA."""
    module = DeepSeekV41Engram.__new__(DeepSeekV41Engram)
    torch.nn.Module.__init__(module)
    module.head_dim = 32
    module.rows = 4
    module.row_start = 0
    module.rows_avail = 4
    module.tp_size = 1
    module.tp_group = None
    module.cp_size = 1
    module.cp_group = None
    module.table = None
    module.table_scale = None
    module._stage = None
    module._stage_device = None
    module.max_ngram_size = 3
    module.pad_id = 0
    module.register_buffer("token_map", torch.tensor([0, 1, 2, 1]), persistent=False)
    module.register_buffer("multipliers", torch.tensor([3, 5, 7]), persistent=False)
    module.register_buffer("primes", torch.tensor([[5, 7], [11, 13]]), persistent=False)
    module.register_buffer("offsets", torch.tensor([0, 5, 12, 23]), persistent=False)
    return module


def test_hash_ids_match_independent_ngram_reference_and_sample_padding() -> None:
    module = _bare_engram()
    input_ids = torch.tensor([[1, 2, 3, 2], [2, 1, 0, 3]])
    actual = module.hash_ids(input_ids)
    expected = []
    for sample in input_ids.tolist():
        compressed = [module.token_map[token].item() for token in sample]
        sample_hashes = []
        for position in range(len(sample)):
            hashes, rolling = [], compressed[position] * 3
            for order, multiplier in enumerate((5, 7), start=1):
                token = compressed[position - order] if position >= order else module.pad_id
                rolling ^= token * multiplier
                primes = (5, 7) if order == 1 else (11, 13)
                offsets = (0, 5) if order == 1 else (12, 23)
                hashes.extend(rolling % prime + offset for prime, offset in zip(primes, offsets))
            sample_hashes.append(hashes)
        expected.append(sample_hashes)
    torch.testing.assert_close(actual, torch.tensor(expected))
    # History resets for the second batch item rather than crossing the sample boundary.
    torch.testing.assert_close(actual[1, :1], module.hash_ids(input_ids[1:2, :1])[0])


def test_image_slots_end_ngram_history_and_receive_padding_hashes() -> None:
    module = _bare_engram()
    module.image_token_id = 3
    tokens = torch.tensor([[1, 2, 3, 1, 2]])
    hashes = module.hash_ids(tokens)
    torch.testing.assert_close(hashes[:, 2:3], module.hash_ids(torch.tensor([[0]])))
    torch.testing.assert_close(hashes[:, 3:], module.hash_ids(tokens[:, 3:]))
    torch.testing.assert_close(hashes[:, :2], module.hash_ids(tokens[:, :2]))


def test_thd_hash_matches_independent_samples_and_ignores_previous_sample() -> None:
    from relax.models.deepseekv41.thd.engram import hash_ids_thd
    from relax.models.deepseekv41.thd.layout import ThdLayout

    module = _bare_engram()
    params = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q_cpu=[0, 3, 4, 9],
        valid_seqlens_q_cpu=[3, 1, 5],
        cu_seqlens_q_padded_cpu=(0, 3, 4, 12),
    )
    layout = ThdLayout.from_packed_seq_params(params, cp_rank=0, cp_size=1)
    samples = [torch.tensor([[1, 2, 3]]), torch.tensor([[2]]), torch.tensor([[3, 1, 2, 3, 1]])]
    packed = torch.cat([*samples, torch.zeros(1, 3, dtype=torch.int64)], dim=1)
    actual = hash_ids_thd(module, packed, layout).transpose(0, 1)
    expected = torch.cat([module.hash_ids(sample) for sample in samples], dim=1)
    torch.testing.assert_close(actual[:, :9], expected)
    changed = packed.clone()
    changed[:, :3] = 0
    changed[:, 9:] = 3
    changed_hashes = hash_ids_thd(module, changed, layout).transpose(0, 1)
    torch.testing.assert_close(changed_hashes[:, 3:9], actual[:, 3:9])


def test_frozen_tables_and_hash_buffers_are_not_checkpoint_or_optimizer_state() -> None:
    module = _bare_engram()
    module.table = torch.zeros(4, 32, dtype=torch.uint8)
    module.table_scale = torch.zeros(4, 1, dtype=torch.uint8)
    module.linear_wkv = torch.nn.Linear(32, 4, bias=False)
    module.q_weight = torch.nn.Parameter(torch.ones(1, 2))
    module.k_weight = torch.nn.Parameter(torch.ones(1, 2))
    expected = {"linear_wkv.weight", "q_weight", "k_weight"}
    assert set(dict(module.named_parameters())) == expected
    assert set(module.state_dict()) == expected
    table, scale = module.table, module.table_scale
    module.to(dtype=torch.float64)
    assert module.table is table and module.table_scale is scale
    assert module.table.dtype == torch.uint8 and module.table.device.type == "cpu"


def test_lookup_empty_tp_shard_still_participates_in_explicit_group_reduce(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _bare_engram()
    module.row_start = 4
    module.rows_avail = 0
    module.table = torch.empty(0, 32, dtype=torch.uint8)
    module.table_scale = torch.empty(0, 1, dtype=torch.uint8)
    module.tp_size = 8
    module.tp_group = object()
    groups = []

    def reduce(tensor: torch.Tensor, *, group: Any) -> None:
        groups.append(group)
        assert torch.count_nonzero(tensor) == 0

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    actual = module.lookup(torch.tensor([1, 3]))
    assert groups == [module.tp_group]
    assert torch.count_nonzero(actual) == 0
