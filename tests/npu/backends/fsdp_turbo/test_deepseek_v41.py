# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
from fsdp_turbo.models.deepseek.deepseek_v41 import build_deepseek_v41_model
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs

from relax.backends.fsdp_turbo.deepseek_v41.adapter import _select_layers, _validate_layer_ids


def test_selected_layers_keep_checkpoint_keys_and_rebase_candidate_accounting() -> None:
    args = ModelArgs(
        vocab_size=64,
        dim=32,
        moe_inter_dim=32,
        n_layers=5,
        n_mtp_layers=0,
        compress_ratios=(0, 2, 2, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3, 4),
        candidate_source_layer=3,
        candidate_topk_blocks=4,
        candidate_block_size=8,
        n_heads=2,
        o_groups=1,
        max_seq_len=128,
    )
    model = build_deepseek_v41_model(model_args=args)
    query = model.model.layers[4].attn.wq_a.weight
    _select_layers(model, [0, 3, 4])

    assert model.get_parameter("model.layers.4.attn.wq_a.weight") is query
    assert model.model.layers[-1].attn.indexer.uses_candidates
    assert model.model_args.compress_ratios == (0, 1, 1)
    assert model.model_args.candidate_source_layer == 1
    assert model.model_args.index_source_layers == (1, 2)


def test_selected_layers_cannot_reuse_an_older_index() -> None:
    text = {
        "num_hidden_layers": 4,
        "compress_ratios": [0, 1, 1, 1],
        "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1, 2],
        "candidate_source_layer_id": 1,
    }
    with pytest.raises(ValueError, match="Layer 3 requires layer 2"):
        _validate_layer_ids(text, [0, 1, 3])
