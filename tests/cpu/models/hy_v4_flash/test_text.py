# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from relax.models.hy_v4_flash.model import Stage
from relax.models.hy_v4_flash.routing import Engram, Experts
from relax.models.hy_v4_flash.weights import Weights, gather_hf_weight


def config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=8,
        hidden_act="silu",
        vocab_size=21,
        hc_mult=4,
        hc_magnitude=2,
        hc_eps=1e-6,
        rms_norm_eps=1e-5,
        num_hidden_layers=2,
        mlp_layer_types=["dense", "sparse"],
        layer_types=["sliding_attention", "deepseek_sparse_attention"],
        rope_parameters={k: {"rope_theta": 10000} for k in ["sliding_attention", "deepseek_sparse_attention"]},
        sliding_window=3,
        num_attention_heads=2,
        swa_num_attention_heads=2,
        qk_nope_head_dim=4,
        swa_qk_nope_head_dim=4,
        qk_rope_head_dim=2,
        swa_qk_rope_head_dim=2,
        v_head_dim=4,
        swa_v_head_dim=4,
        q_lora_rank=4,
        kv_lora_rank=4,
        compressed_indexer_compress_ratio=2,
        compressed_indexer_group_topk=2,
        index_head_dim=4,
        index_n_heads=2,
        engram_layer_ids=[2],
        engram_n_head_per_ngram=2,
        engram_n_embed_per_ngram=4,
        engram_max_ngram_size=3,
        engram_layer_head_vocab_sizes={"2": [[5, 7], [11, 13]]},
        engram_seed=0,
        engram_pad_id=0,
        engram_fp8_embedding=True,
        intermediate_size=12,
        moe_intermediate_size=4,
        n_shared_experts=1,
        n_routed_experts=4,
        routed_expert_hidden_size=4,
        swiglu_limit=10,
        num_experts_per_tok=2,
        routed_scaling_factor=3.998,
    )


def make_model() -> Stage:
    torch.manual_seed(11)
    model = Stage(config(), 0, 2)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.4, 0.4)
    model.model.layers["1"].engram_layer.bind(torch.arange(21), torch.randn(36, 2))
    return model


def test_selective_attention_matches_full_layer_gradients():
    model = make_model()
    ids = torch.tensor([[1, 5, 2, 3, 7, 4, 6, 1, 8]])
    dy = torch.randn(1, ids.numel(), model.cfg.vocab_size)

    def run(full):
        model.zero_grad(set_to_none=True)
        y = model(ids, (4, 5), recompute=full)
        y.backward(dy)
        return y.detach(), {k: p.grad for k, p in model.named_parameters()}

    expected = run(True)
    for layer in model.model.layers.values():
        layer.recompute_attention = True
    torch.testing.assert_close(run(False), expected)


def test_packed_pipeline_matches_single_documents_and_recompute() -> None:
    model = make_model()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    expected = torch.cat([model(d, (d.numel(),)) for d in ids.split((3, 7), dim=1)], 1)
    y = model(ids, (3, 7), recompute=True)
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    block = model.model.layers["1"]
    assert block.engram_layer.value_proj.weight.grad.abs().sum() > 0
    assert block.self_attn.compressed_indexer.key_norm.weight.grad is None
    assert block.self_attn.learnable_sink_param.grad.abs().sum() > 0
    assert block.mlp.experts.down_proj.grad.abs().sum() > 0
    head, tail = Stage(config(), 0, 1), Stage(config(), 1, 2)
    for stage in (head, tail):
        stage.load_state_dict({k: v for k, v in model.state_dict().items() if k in stage.state_dict()})
    memory = block.engram_layer
    tail.model.layers["1"].engram_layer.bind(memory.lookup, memory.table)
    activation = head(ids, (3, 7))
    assert activation.shape == (10, 1, 32)
    torch.testing.assert_close(tail(ids, (3, 7), activation), y)
    with pytest.raises(ValueError, match="document lengths"):
        model(ids, (2, 7))


def test_hf_stage_import(tmp_path: Path) -> None:
    import json

    source = make_model()
    state = source.state_dict()
    name = "model.layers.1.engram_layer."
    state[name + "lookup_table"] = torch.arange(21)
    state[name + "multi_head_embedding.embedding.weight"] = source.model.layers["1"].engram_layer.table
    save_file(state, tmp_path / "weights.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(state, "weights.safetensors")})
    )
    weights = Weights(tmp_path)
    model = Stage(config(), 0, 2)
    weights.bind_tables(model)
    weights.load(model)
    assert name + "multi_head_embedding.embedding.weight" not in model.state_dict()
    ids = torch.tensor([[2, 3, 4, 5, 6]])
    torch.testing.assert_close(model(ids, (5,)), source(ids, (5,)))


def _check_split_document(rank: int) -> None:
    """A single document crosses both CP seams, including Engram lookback and
    window halos."""
    from relax.models.hy_v4_flash.doc_cp import local_inputs

    model = make_model()
    ids = torch.arange(1, 17)[None]
    params = SimpleNamespace(cu_seqlens_q_cpu=(0, 16), valid_seqlens_q_cpu=(16,))
    full = model(ids, (16,))
    grad = torch.randn_like(full)
    full.backward(grad)
    expected = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    data, lengths, _, _, plan = local_inputs(ids, params, (), None, dist.group.WORLD, False)
    got = model(data, lengths, restore=plan, recompute=True)
    rows = [0, 1, 2, 3, 12, 13, 14, 15] if rank == 0 else list(range(4, 12))
    torch.testing.assert_close(got, full[:, rows])
    got.backward(grad[:, rows])
    for name, p in model.named_parameters():
        if name in expected:
            dist.all_reduce(p.grad)
            torch.testing.assert_close(
                p.grad, expected[name], atol=2e-5, rtol=1e-4, msg=lambda error: f"{name} {error}"
            )


def _distributed(rank: int, init: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        torch.manual_seed(12)
        ref = Experts(config(), None)
        for p in ref.parameters():
            torch.nn.init.normal_(p)
        shard = Experts(config(), dist.group.WORLD)
        shard.load_state_dict({k: v.chunk(2)[rank] for k, v in ref.state_dict().items()})
        with torch.no_grad():
            for name, param in shard.named_parameters():
                exported = gather_hf_weight("model.layers.1.mlp.experts." + name, param, dist.group.WORLD)
                torch.testing.assert_close(exported, ref.state_dict()[name])
        # Deliberately route no tokens to rank 1, and unequal local token counts.
        x = torch.randn(rank + 2, 4, requires_grad=True)
        ids = torch.tensor([[0, 1]] * (rank + 2))
        scores = torch.ones_like(ids, dtype=torch.float32)
        expected = ref(x, ids, scores)
        actual = shard(x, ids, scores)
        torch.testing.assert_close(actual, expected)
        dx, gate, down = torch.autograd.grad(actual.sum(), (x, shard.gate_up_proj, shard.down_proj))
        torch.testing.assert_close(dx, torch.autograd.grad(expected.sum(), x)[0])
        if rank == 1:
            assert torch.count_nonzero(gate) == torch.count_nonzero(down) == 0
        # Equal source lengths permit gather before expansion. Exercise a
        # round trip with skew and another with a completely empty owner.

        def stage(value, stream):
            return SimpleNamespace(prefetch=lambda: None, restore=lambda: value)

        for routes in ([[3, 1], [0, 3], [1, 2]], [[1, 0]] * 3):
            chosen = torch.tensor(routes).roll(rank, dims=0)
            inputs = torch.randn(3, 4, requires_grad=True)
            probs = torch.rand(3, 2, requires_grad=True)
            upstream = torch.randn_like(inputs)
            targets = (inputs, probs, shard.gate_up_proj, shard.down_proj)
            regular = shard(inputs, chosen, probs)
            expected_grad = torch.autograd.grad(regular, targets, upstream)
            replay = {"gather_ep": True, "copies": None}
            with patch("relax.models.hy_v4_flash.offload.StagedTensor", stage), torch.no_grad():
                first = shard(inputs, chosen, probs, replay)
            recomputed = shard(inputs, chosen, probs, replay)
            torch.testing.assert_close(first, regular)
            torch.testing.assert_close(recomputed, regular)
            torch.testing.assert_close(torch.autograd.grad(recomputed, targets, upstream), expected_grad)
        full, owner = Engram(config(), 2, None), Engram(config(), 2, dist.group.WORLD)
        owner.load_state_dict(full.state_dict())
        table = torch.randn(36, 2)
        dist.broadcast(table, src=0)
        full.bind(torch.arange(21), table)
        owner.bind(torch.arange(21), table.chunk(2)[rank])
        streams = torch.randn(rank + 3, 4, 8)
        pos = torch.arange(len(streams))
        torch.testing.assert_close(owner(streams, pos + 1, pos), full(streams, pos + 1, pos))
        # Head [12, 23) straddles row 18. Exercise both owners and unequal CP lengths.
        rows = torch.tensor([[1, 6, 12, 23], [4, 9, 22, 35], [0, 5, 18, 24]])[: rank + 2]
        torch.testing.assert_close(owner._packed_lookup(rows, [2, 3]), table[rows], rtol=0, atol=0)
        replay = {"owner_tokens": [3, 4]}
        expected = full(streams, pos + 1, pos)
        for _ in range(2):
            torch.testing.assert_close(owner(streams, pos + 1, pos, replay), expected)
        _check_split_document(rank)
    finally:
        dist.destroy_process_group()


def test_two_rank_lookup_and_expert_gradients(tmp_path: Path) -> None:
    mp.spawn(_distributed, args=((tmp_path / "dist").as_uri(),), nprocs=2)


@pytest.mark.parametrize("prefix", ["stage.", "model.module.module.stage."])
def test_export_restores_frozen_rows_and_rejects_different_base(tmp_path: Path, prefix: str) -> None:
    import json

    import torch.distributed.checkpoint as dcp
    from safetensors.torch import load_file

    from relax.models.hy_v4_flash.assets import check_base
    from relax.models.hy_v4_flash.export import export

    base = tmp_path / "base"
    base.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (base / name).write_text("{}")
    key = "model.layers.1.mlp.experts.down_proj"
    table = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    original = {key: torch.zeros(4, 2, 2), table: torch.randn(9, 2), "vit.weight": torch.randn(4, 4)}
    save_file(original, base / "base.safetensors")
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(original, "base.safetensors")})
    )
    trained = torch.randn_like(original[key])
    ckpt = tmp_path / "iter"
    dcp.save({prefix + key: trained}, checkpoint_id=ckpt, no_dist=True)
    check_base(ckpt, base, record=True)
    import os

    os.utime(base / "base.safetensors", (1, 1))
    export(ckpt, base, tmp_path / "out")
    result = load_file(tmp_path / "out/base.safetensors")
    torch.testing.assert_close(result, {**original, key: trained})
    (base / "config.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="differs"):
        export(ckpt, base, tmp_path / "bad")


def test_hy4_base_assistant_mask() -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from relax.engine.sft.dataset.chat_template import render_with_loss_mask
    from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample

    backend = Tokenizer(
        WordLevel({"?": 0, "user": 1, "reply": 2, "other": 3, "<eos>": 4, "<｜hy_Assistant{}｜>": 5}, unk_token="?")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="?", eos_token="<eos>", additional_special_tokens=["<｜hy_Assistant{}｜>"]
    )
    tok.chat_template = """{%- set no_user_assistant_token = true %}{%- set no_think_token = true %}
    {%- set assistant_token = '<｜hy_Assistant{}｜>' %}
    {%- set prev_ns = namespace(is_tool=false) %}
    {%- for message in messages %}
    {%- if message.role == 'assistant' %}
    {{- assistant_token }}
    {%- set content = message.content %}
    {%- if is_training %}{{- content + eos_token }}{%- endif %}
    {%- set prev_ns.is_tool = false %}
    {%- else %}{{- message.content }}{%- endif %}
    {%- endfor %}"""
    sample = CanonicalSample(
        [
            CanonicalMessage("user", "user", False),
            CanonicalMessage("assistant", "other", False),
            CanonicalMessage("user", "user", False),
            CanonicalMessage("assistant", "reply", True),
        ],
        {"source_dataset": "fixture", "row_index": 0},
    )
    ids, mask = render_with_loss_mask(sample, tokenizer=tok)
    assert ids[mask.bool()].tolist() == [2, 4]
    with pytest.raises(ValueError, match="masking reasoning"):
        render_with_loss_mask(sample, tokenizer=tok, mask_reasoning=True)


def test_legacy_indexed_rope():
    from relax.models.hy_v4_flash.attention import Attention

    cfg = config()
    cfg.layer_types[1] = "indexed_attention"
    assert Attention(cfg, 1).theta == cfg.rope_parameters["deepseek_sparse_attention"]["rope_theta"]


def test_sglang_rope_preserves_sliding_and_sparse_frequencies():
    from relax.models.hy_v4_flash.attention import Attention

    cfg = config()
    cfg.layer_rope_parameters = cfg.rope_parameters
    cfg.layer_rope_parameters["deepseek_sparse_attention"]["rope_theta"] = 10_000_000
    cfg.rope_parameters = dict(cfg.layer_rope_parameters["deepseek_sparse_attention"])
    assert Attention(cfg, 0).theta == 10_000
    assert Attention(cfg, 1).theta == 10_000_000


def test_image_pack_pipeline_and_document_positions():
    from relax.models.hy_v4_flash.images import image_positions, pack_images

    pixels = torch.randn(8, 768)
    item = dict(image_grid_hws=torch.tensor([[2, 4]]), image_spans=torch.tensor([[1, 3]]), pixel_values=pixels)
    packed = pack_images([None, item], [3, 5], qkv_format="thd", is_pipeline_first_stage=True)
    tail = pack_images(
        [None, {k: v for k, v in item.items() if k != "pixel_values"}],
        [3, 5],
        qkv_format="thd",
        is_pipeline_first_stage=False,
    )
    assert tail == {"image_layout": packed["image_layout"]}
    assert torch.equal(packed["pixel_values"], pixels)
    layout = packed["image_layout"]
    positions, indices = image_positions((3, 5, 1), layout, "cpu")
    assert indices.tolist() == [4, 5, 6]
    assert positions.tolist() == [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [0, 0, 0],
        [1, 1, 1],
        [1, 1, 2],
        [1, 1, 3],
        [4, 4, 4],
        [0, 0, 0],
    ]
    with pytest.raises(ValueError, match="boundary"):
        pack_images([item], [3], qkv_format="thd", is_pipeline_first_stage=True)
    with pytest.raises(ValueError, match="patch count"):
        pack_images([{**item, "pixel_values": pixels[:-1]}], [5], qkv_format="thd", is_pipeline_first_stage=True)
    m = make_model()
    m.cfg.image_token_id = 10
    ids = torch.tensor([[1, 2, 3, 4, 10, 10, 10, 5]])
    feat = torch.randn(3, 8)
    together = m(ids, (3, 5), image_layout=layout, image_features=feat)
    single = m(ids[:, 3:], (5,), image_layout=layout[1:], image_features=feat)
    torch.testing.assert_close(together[:, 3:], single, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(together[:, :3], m(ids[:, :3], (3,)), atol=2e-5, rtol=2e-5)
    assert not torch.allclose(together, m(ids, (3, 5), image_layout=layout, image_features=feat.neg()))
    with pytest.raises(ValueError, match="misaligned"):
        m(ids, (3, 5), image_layout=layout, image_features=feat[:-1])
    together.sum().backward()
    assert torch.count_nonzero(m.model.embed_tokens.weight.grad[10]) == 0


def _vision_config():
    return SimpleNamespace(
        patch_size=16,
        hidden_size=8,
        num_attention_heads=2,
        intermediate_size=16,
        num_hidden_layers=1,
        out_hidden_size=8,
        max_image_size=64,
        rms_norm_eps=1e-5,
        interpolate_mode="bilinear",
    )


def _check_sharded_vision(rank):
    from relax.models.hy_v4_flash.vision import VisionTower

    torch.manual_seed(42)
    tower = VisionTower(_vision_config())
    tower.perceive.image_newline.fill_(1)
    for grids in ([(2, 4), (4, 4), (2, 4)], [(2, 2)] * 13 + [(4, 2)]):
        pixels = [torch.randn(h * w, 768) for h, w in grids]
        serial = torch.cat([tower(x, (((1, h, w),),)) for x, (h, w) in zip(pixels, grids, strict=True)])
        layout = ((), *(((1, h, w),) for h, w in grids))
        torch.testing.assert_close(tower(torch.cat(pixels), layout), serial)
        batches = []
        hook = tower.encoder.layers[0].register_forward_pre_hook(lambda _, args: batches.append(len(args[0])))
        actual = tower(torch.cat(pixels), layout, dist.group.WORLD)
        hook.remove()
        torch.testing.assert_close(actual, serial)
        encoded = torch.tensor(sum(batches))
        dist.all_reduce(encoded)
        assert encoded == len(grids)
        if len(grids) < 4 and rank == 3:
            assert not batches
        if len(grids) > 4:
            assert max(batches) > 1


def _mixed_cp_recompute(rank: int, url: str) -> None:
    from datetime import timedelta

    from relax.models.hy_v4_flash.doc_cp import local_inputs

    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=4, timeout=timeout)
    try:
        _check_sharded_vision(rank)
        groups = [dist.new_group(ranks=ranks, timeout=timeout) for ranks in ([0, 1], [2, 3])]
        torch.manual_seed(11)
        model = Stage(config(), 0, 2, ep=dist.group.WORLD, dp=dist.group.WORLD)
        with torch.no_grad():
            for param in model.parameters():
                param.uniform_(-0.4, 0.4)
        model.model.layers["1"].engram_layer.bind(torch.arange(21), torch.randn(36, 2).chunk(4)[rank])
        cu = (0, 16) if rank < 2 else (0, 8, 16)
        params = SimpleNamespace(cu_seqlens_q_cpu=cu, valid_seqlens_q_cpu=(16,) if rank < 2 else (8, 8))
        rows, lengths, _, _, plan = local_inputs(torch.arange(1, 17)[None], params, (), None, groups[rank // 2], True)
        assert (plan.bins is None) == (rank < 2)

        def run(recompute):
            model.zero_grad(set_to_none=True)
            y = model(rows, lengths, restore=plan, recompute=recompute)
            y.square().sum().backward()
            return y.detach(), {k: v.grad for k, v in model.named_parameters()}

        expected = run(False)
        torch.testing.assert_close(run(True), expected)
    finally:
        dist.destroy_process_group()


def test_sharded_vision_and_mixed_cp_recompute(tmp_path):
    mp.spawn(_mixed_cp_recompute, args=((tmp_path / "mixed").as_uri(),), nprocs=4)


def test_frozen_vision_projector_and_processor():
    from PIL import Image

    from relax.models.hy_v4_flash.images import ImageProcessor
    from relax.models.hy_v4_flash.vision import VisionTower

    tok = SimpleNamespace(encode=lambda text, **kwargs: [1, 10, 2])
    processor = ImageProcessor(
        tok,
        dict(
            patch_size=16,
            merge_size=2,
            temporal_patch_size=1,
            max_pixels=4096,
            min_pixels=1024,
            resample=3,
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
        ),
        10,
    )
    with pytest.raises(ValueError, match="counts"):
        processor("test", images=[])
    data = processor("test", images=[Image.new("RGB", (64, 32), (255, 0, 0))])
    assert data["input_ids"] == [[1, 10, 10, 10, 2]]
    assert data["image_grid_hws"].tolist() == [[2, 4]]
    assert data["pixel_values"].shape == (8, 768)
    assert data["pixel_values"][0].view(3, 16, 16)[:, 0, 0].tolist() == [1, -1, -1]
    tower = VisionTower(_vision_config())
    tower.perceive.image_newline.fill_(1)
    y = tower(data["pixel_values"], (((1, 2, 4),),))
    assert y.shape == (3, 8) and not y.requires_grad
    assert all(not p.requires_grad for p in tower.parameters())
    torch.testing.assert_close(y[-1], tower.perceive.image_newline)


def test_tiled_attention_recompute_matches_eager_gradients(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    from relax.models.hy_v4_flash import attention

    torch.manual_seed(37)
    cfg = config()
    cfg.compressed_indexer_group_topk = 512
    cfg.compressed_indexer_compress_ratio = 4
    layer = attention.Attention(cfg, 1)
    x = torch.randn(2049, 8, requires_grad=True)
    grad = torch.randn_like(x)
    params = (x, layer.q_a_proj.weight, layer.kv_b_proj.weight, layer.learnable_sink_param)
    tiled = checkpoint(layer, x, (2049,), use_reentrant=False)
    actual = torch.autograd.grad(tiled, params, grad)
    monkeypatch.setattr(attention, "checkpoint", lambda fn, *args, **kwargs: fn(*args))
    eager = layer(x, (2049,))
    torch.testing.assert_close(tiled, eager)
    for a, b in zip(actual, torch.autograd.grad(eager, params, grad), strict=True):
        torch.testing.assert_close(a, b)


def test_chunked_hy4_projection_and_gradient():
    from relax.models.hy_v4_flash.model import OutputHead

    head = OutputHead(8, 21, bias=False)
    x = torch.randn(9, 1, 8, requires_grad=True)
    logits = torch.cat([head(c, weight=None, runtime_gather_output=False)[0] for c in x.split(4)])
    expected = torch.nn.functional.linear(x, head.weight)
    torch.testing.assert_close(logits, expected)
    incoming = torch.randn_like(logits)
    a = torch.autograd.grad(logits, (x, head.weight), incoming)
    b = torch.autograd.grad(expected, (x, head.weight), incoming)
    for u, v in zip(a, b, strict=True):
        torch.testing.assert_close(u, v)


@pytest.mark.parametrize("length", [4, 5, 260, 263])
def test_indexer_keeps_first_group_and_current_group_on_ties(length):
    """All closed groups tie.

    The current group still gets its own slot.
    """
    indexer = make_model().model.layers["1"].self_attn.compressed_indexer
    with torch.no_grad():
        indexer.head_weight_projection.weight.zero_()
    mask = indexer(torch.randn(length, 8), torch.randn(length, 4), torch.randn(length, 1))
    if length == 4:
        assert mask is None
        return
    row = torch.arange(length)
    col = torch.arange(length // 2 + 1)
    expected = (col == 0) | (col == row[:, None] // 2)
    torch.testing.assert_close(mask, expected)


def test_engram_checkpoint_replay_preserves_trainable_gradients():
    from torch.utils.checkpoint import checkpoint

    layer = make_model().model.layers["1"].engram_layer
    ids = torch.tensor([1, 2, 3, 4, 0, 5, 6])
    pos = torch.tensor([0, 1, 2, 3, 4, 0, 1])
    x = torch.randn(len(ids), 4, 8, requires_grad=True)
    dy = torch.randn_like(x)
    expected = layer(x, ids, pos)
    expected.backward(dy)
    grads = [t.grad.clone() for t in (x, *layer.parameters())]
    layer.zero_grad(set_to_none=True)
    x.grad = None
    actual = checkpoint(layer, x, ids, pos, {}, use_reentrant=True)
    actual.backward(dy)
    torch.testing.assert_close(actual, expected)
    for p, ref in zip((x, *layer.parameters()), grads, strict=True):
        torch.testing.assert_close(p.grad, ref)


def test_expert_lpt_import_keeps_gate_bias_and_expert_gradients_aligned(tmp_path: Path) -> None:
    import json

    from relax.models.hy_v4_flash.weights import expert_order

    source = make_model()
    source.model.layers["1"].mlp.gate.e_score_correction_bias.copy_(torch.tensor([0.13, 0.09, 0.04, -0.03]))
    state = source.state_dict()
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(state, "model.safetensors")})
    )
    loads = {"1": [11, 9, 5, 3]}
    assert expert_order(loads["1"], 2) == [0, 3, 1, 2]
    assert sorted(expert_order([0] * 8, 4)) == list(range(8))
    loader = Weights(tmp_path)
    shards = [Stage(config(), 0, 2, ep=SimpleNamespace(size=lambda: 2)) for _ in range(2)]
    for i, m in enumerate(shards):
        loader.load(m, i, 2, loads)
    full = make_model()
    merged = {
        k: torch.cat([m.state_dict()[k] for m in shards]) if ".mlp.experts." in k else v
        for k, v in shards[0].state_dict().items()
    }
    full.load_state_dict(merged)
    ids = torch.tensor([[4, 3, 2, 1, 5]])
    y = full(ids, (5,))
    ref = source(ids, (5,))
    torch.testing.assert_close(y, ref)
    y.sum().backward()
    ref.sum().backward()
    for name, w in full.named_parameters():
        if ".mlp.gate." in name or ".mlp.experts." in name:
            torch.testing.assert_close(w.grad, source.get_parameter(name).grad[[0, 3, 1, 2]])
    for bad in ({}, {"1": [2, 1]}, {"1": [1, 0, -1, 1]}, {"1": [0.5, 3, 0, 4]}):
        with pytest.raises(ValueError):
            loader.load(shards[0], 0, 2, bad)


def test_cp_lpt_keeps_document_and_image_boundaries_on_both_stages():
    from relax.models.hy_v4_flash.doc_cp import local_inputs

    params = SimpleNamespace(cu_seqlens_q_cpu=[0, 8, 12, 16], valid_seqlens_q_cpu=[7, 4, 3])
    cp = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
    layout = (((0, 2, 2),), (), ((1, 2, 2),))
    pixels = torch.arange(8)[:, None]
    for first in (True, False):
        ids, lengths, images, local, restore = local_inputs(
            torch.arange(16)[None], params, layout, pixels if first else None, cp, first
        )
        torch.testing.assert_close(ids, torch.arange(8, 16)[None])
        assert lengths == (4, 4) and images == layout[1:]
        assert restore[1] == [[0], [1, 2]]
        if first:
            torch.testing.assert_close(local, pixels[4:])
        else:
            assert local is None


def test_route_profile_counts_physical_assignments_and_rejects_missing_peer(tmp_path, monkeypatch):
    from relax.models.hy_v4_flash.route_profile import aggregate, write_counts

    cp = SimpleNamespace(rank=lambda: 0)
    monkeypatch.setattr(dist, "all_reduce", lambda x, group: x.mul_(2))
    ids = torch.arange(16)[None]
    for first, stop in [(1, 21), (21, 42)]:
        write_counts(str(tmp_path), {str(i): ids for i in range(first, stop)}, cp, 512)
    result = aggregate(tmp_path)
    assert len(result) == 41
    assert all(row == [2] * 16 + [0] * 496 for row in result.values())
    write_counts(str(tmp_path), {str(i): ids for i in range(1, 21)}, cp, 512)
    with pytest.raises(ValueError, match="disagree"):
        aggregate(tmp_path)


def test_route_profile_uses_configured_sequence_length(tmp_path):
    import json

    from relax.models.hy_v4_flash.route_profile import aggregate

    counts = [262176 * 16] + [0] * 511
    for first, stop in [(1, 21), (21, 42)]:
        (tmp_path / f"stage-{first}.jsonl").write_text(json.dumps({str(i): counts for i in range(first, stop)}))
    assert aggregate(tmp_path, 1048576)["1"] == counts
    with pytest.raises(ValueError, match="pack size"):
        aggregate(tmp_path)


def test_vision_processor_identity_and_legacy_records(tmp_path):
    import json

    from relax.models.hy_v4_flash.assets import RECORD, check_base

    base, ckpt = tmp_path / "base", tmp_path / "iteration"
    base.mkdir()
    ckpt.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (base / name).write_text("{}")
    (base / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    processor = base / "preprocessor_config.json"
    processor.write_text('{"patch_size":16}')
    check_base(ckpt, base, record=True)
    check_base(ckpt, base)
    processor.write_text('{"patch_size":32}')
    with pytest.raises(ValueError, match="differs"):
        check_base(ckpt, base)
    processor.unlink()
    with pytest.raises(ValueError, match="differs"):
        check_base(ckpt, base)
    record = ckpt / RECORD
    legacy = json.loads(record.read_text())
    legacy.pop(processor.name)
    legacy["schema"] = "safetensors-header-v2"
    record.write_text(json.dumps(legacy))
    processor.write_text("{}")
    check_base(ckpt, base)
    assert json.loads(record.read_text()) == legacy


@pytest.mark.parametrize("topk", [1, 2, 16])
@pytest.mark.parametrize("replay", [False, True])
def test_mcore_router_matches_hy4_selection_and_gradient(topk, replay):
    from relax.models.hy_v4_flash.routing import route_experts

    gen = torch.Generator().manual_seed(42)
    logits = torch.randn(11, 32, generator=gen)
    logits[0].zero_()
    logits.requires_grad_()
    bias = torch.arange(32) % 2 * 0.1
    scores = logits.sigmoid()
    ids = (scores + bias).topk(topk, sorted=False).indices
    if replay:
        ids = ids.roll(1, 0)
    expected = scores.gather(1, ids)
    expected = expected / (expected.sum(-1, keepdim=True) + 1e-20) * 3.998
    actual, chosen = route_experts(logits, bias, topk, 3.998, ids if replay else None)
    assert torch.equal(chosen, ids)
    assert torch.equal(actual, expected)
    dy = torch.randn(actual.shape, generator=gen)
    assert torch.equal(torch.autograd.grad(actual, logits, dy)[0], torch.autograd.grad(expected, logits, dy)[0])


@pytest.mark.parametrize("section", [None, [12, 10, 10], [14, 8, 10]])
def test_interleaved_mrope_matches_mcore(section):
    from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding

    from relax.models.hy_v4_flash.attention import Attention

    cfg = config()
    cfg.qk_rope_head_dim = 64
    cfg.mrope_section = section
    layer = Attention(cfg, 1)
    coords = torch.arange(21).reshape(7, 3)
    angles = layer._latent(torch.randn(7, 8), coords[:, 0], coords)[-1]
    planes = coords.T[:, None, :, None] * layer._inv_freq
    expected = MultimodalRotaryEmbedding._apply_interleaved_mrope(planes, section or [12, 10, 10])
    assert torch.equal(angles, expected[0])


@pytest.mark.parametrize("size", [1, 2, 4])
def test_local_rows_keep_packed_zigzag_order(size):
    from relax.models.hy_v4_flash.sequence_cp import local_rows

    for rank in range(size):
        cp = SimpleNamespace(rank=lambda rank=rank: rank, size=lambda: size)
        expected = []
        for doc in torch.arange(40).split([16, 24]):
            parts = doc.chunk(2 * size)
            expected.extend([parts[rank], parts[-1 - rank]])
        assert torch.equal(local_rows((16, 24), cp, torch.device("cpu")), torch.cat(expected))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("mode", ["sft", "cpt"])
@pytest.mark.parametrize("override", [False, True])
def test_opensearch_per_sample_boundaries(tmp_path, enabled, mode, override):
    from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample
    from relax.engine.sft.dataset.streaming import SFTStreamingDataset

    class Tokenizer:
        chat_template = """{%- set no_user_assistant_token = true %}{%- set no_think_token = true %}
            {%- set assistant_token = '<｜hy_Assistant{}｜>' %}
            {{- 'For function call returns,' }}{%- set prev_ns = namespace(is_tool=false) %}
            {%- if message['role'] == 'tool' %}{%- if loop.last and message['role'] == 'assistant' %}
            {{- assistant_token }}{{- content + eos_token }}{%- set prev_ns.is_tool = false %}"""

        def convert_tokens_to_ids(self, token):
            return 9 if token == "<｜hy_Assistant:opensource｜>" else 0

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["hy4_opensearch_vl"] is enabled
            if mode == "cpt":
                assert kwargs["tokenize"] is False
                return "rendered"
            return {"input_ids": torch.tensor([1, 9, 2, 3]), "assistant_masks": torch.tensor([0, 0, 1, 0])}

        def encode(self, text, add_special_tokens):
            assert text == "rendered" and not add_special_tokens
            return [1, 9, 2, 3]

    path = tmp_path / "rows.jsonl"
    path.write_text('{"messages": []}\n')
    sample = CanonicalSample(
        [CanonicalMessage("user", "Q", False), CanonicalMessage("assistant", "A", True)],
        {
            "source_dataset": "fixture",
            "row_index": 0,
            "apply_chat_template_kwargs": {"hy4_opensearch_vl": enabled} if override else {},
        },
    )
    ds = SFTStreamingDataset(
        str(path),
        tokenizer=Tokenizer(),
        prompt_key="messages",
        prefetch_max_cached=0,
        capacity=3 if enabled else 4,
        oversize_strategy="skip",
        training_mode=mode,
        cpt_template="multimodal" if mode == "cpt" else "raw",
        apply_chat_template_kwargs={"hy4_opensearch_vl": not enabled if override else enabled},
    )
    rendered = ds._render_sample(0, {}, sample)
    assert rendered.total_length == ds.capacity
    spans = torch.tensor([[3, 1]])
    row = ds._build_processed(rendered, None, {"image_spans": spans})
    assert row.tokens.tolist() == ([1, 2, 3] if enabled else [1, 9, 2, 3])
    assert row.tokens[row.loss_mask.bool()].tolist() == ([2] if mode == "sft" else row.tokens.tolist())
    assert row.multimodal_train_inputs["image_spans"].tolist() == [[2 if enabled else 3, 1]]
    assert spans.tolist() == [[3, 1]]
    if enabled:
        rendered.short_ids[0] = 9
        with pytest.raises(ValueError, match="Ambiguous HY4"):
            ds._build_processed(rendered, None, None)


def test_whole_document_cp_with_separate_vision_packer():
    from argparse import Namespace

    from relax.utils.data.packing import needs_unsplit_forward

    args = Namespace(multimodal_input_packer_path="relax.models.hy_v4_flash.images.pack_images")
    assert not needs_unsplit_forward(args, has_mm_inputs=True)
    args.uses_unsplit_forward = True
    assert not needs_unsplit_forward(args, has_mm_inputs=True)
    args.global_packed_thd_cp = True
    assert needs_unsplit_forward(args, has_mm_inputs=True)


def test_hy4_policy_requires_frozen_assets(tmp_path):
    from relax.backends.sglang import model_launch_adapters
    from relax.utils.model_assets import get_model_assets

    (tmp_path / "config.json").write_text('{"model_type":"hy_v4_flash"}')
    assert get_model_assets("hy_v4_flash").REQUIRES_BRIDGE_WEIGHT_SYNC
    (adapter,) = model_launch_adapters(str(tmp_path), hook="configure_policy")
    with pytest.raises(ValueError, match="dummy"):
        adapter.configure_policy(None, {"load_format": "dummy"})
    with pytest.raises(ValueError, match="cpu-backup"):
        adapter.configure_policy(None, {"enable_memory_saver": True})
    adapter.configure_policy(None, {"enable_memory_saver": True, "enable_weights_cpu_backup": True})


def test_opensearch_predict_and_preference_omit_temporary_boundaries(tmp_path):
    from relax.engine.sft.dataset.chat_template import render_with_loss_mask
    from relax.engine.sft.dataset.preference import PreferenceStreamingDataset
    from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample
    from relax.engine.sft.predict.loop import render_eval_prompts

    marker = "<｜hy_Assistant:opensource｜>"
    template = (
        "{%- set no_user_assistant_token = true %}{%- set no_think_token = true %}"
        "{%- set HYTK = ':opensource' %}{%- set assistant_token = '' if no_user_assistant_token else '<｜hy_Assistant{}｜>'.format(HYTK) %}"
        "{%- if tools %}{{- 'For function call returns,' }}{%- endif %}{%- set prev_ns = namespace(is_tool=false) %}"
        "{%- for message in messages %}{%- if message['role'] == 'tool' %}{{- message['content'] }}{%- endif %}"
        "{%- if loop.last and message['role'] == 'assistant' %}{%- endif %}"
        "{%- if message['role'] == 'user' %}{{- 'U:' + message['content'] }}"
        "{%- elif message['role'] == 'assistant' %}{%- set content = message['content'] %}"
        "{{- assistant_token }}{{- content + eos_token }}{%- set prev_ns.is_tool = false %}{%- endif %}{%- endfor %}"
    )

    class Tokenizer:
        chat_template = template
        eos_token = "<｜hy_eos:opensource｜>"

        def convert_tokens_to_ids(self, token):
            return 9 if token == marker else 0

        def apply_chat_template(self, messages, *, tokenize=True, chat_template=None, **kwargs):
            from jinja2 import Template

            tpl = (
                (chat_template or self.chat_template)
                .replace("{%- generation -%}", "")
                .replace("{%- endgeneration -%}", "")
            )
            rendered = Template(tpl).render(messages=messages, eos_token=self.eos_token, **kwargs)
            if not tokenize:
                return rendered
            # Split into token IDs preserving marker and assistant reply tokens.
            parts = rendered.replace(marker, f" {marker} ").replace(self.eos_token, f" {self.eos_token} ").split()
            if kwargs.get("return_assistant_tokens_mask"):
                assert kwargs["hy4_opensearch_vl"] is True
                ids, mask = [], []
                learn_flags = kwargs.get("_relax_hy4_learn", [])
                turn = -1
                for tok in parts:
                    if tok == marker:
                        turn += 1
                        ids.append(9)
                        mask.append(0)
                    else:
                        tok_id = 8 if tok == self.eos_token else (100 + sum(ord(c) for c in tok))
                        ids.append(tok_id)
                        mask.append(1 if (0 <= turn < len(learn_flags) and learn_flags[turn]) else 0)
                return {"input_ids": torch.tensor(ids), "assistant_masks": torch.tensor(mask)}
            return [
                9 if tok == marker else (8 if tok == self.eos_token else 100 + sum(ord(c) for c in tok))
                for tok in parts
            ]

    tok = Tokenizer()
    # 1) Prediction on a 2-turn conversation must NOT insert temporary marker before historical assistant turn.
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": "A1"},
                    {"role": "user", "content": "Q2"},
                    {"role": "assistant", "content": "A2"},
                ]
            }
        )
        + "\n"
    )
    cfg = SimpleNamespace(
        eval_prompt_data=[str(eval_path)],
        eval_size=None,
        prompt_data=None,
        hf_checkpoint=str(tmp_path),
        input_key="messages",
        label_key=None,
        multimodal_keys=None,
        metadata_key=None,
        tool_key=None,
        system_prompt=None,
        max_tokens_per_gpu=4096,
        context_parallel_size=1,
        apply_chat_template_kwargs={"hy4_opensearch_vl": True},
        sft_loss_last_turn_only=False,
        seed=42,
    )
    with (
        patch("relax.engine.sft.predict.loop.prepare_model_maybe_update_args"),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tok),
    ):
        prompts = render_eval_prompts(cfg)
    assert len(prompts) == 1
    assert marker not in prompts[0][0]
    assert "A1" in prompts[0][0]

    # 2) Pure-text render_with_loss_mask and PreferenceStreamingDataset must strip temporary markers.
    sample = CanonicalSample(
        [
            CanonicalMessage("user", "Q1", False),
            CanonicalMessage("assistant", "A1", False),
            CanonicalMessage("user", "Q2", False),
            CanonicalMessage("assistant", "A2", True),
        ],
        {"source_dataset": "fixture", "row_index": 0},
    )
    ids, mask = render_with_loss_mask(sample, tokenizer=tok, apply_chat_template_kwargs={"hy4_opensearch_vl": True})
    assert 9 not in ids.tolist()
    assert mask.sum().item() > 0

    pref_path = tmp_path / "pref.jsonl"
    pref_path.write_text(
        json.dumps(
            {
                "prompt": [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": "A1"},
                    {"role": "user", "content": "Q2"},
                ],
                "chosen": {"role": "assistant", "content": "GOOD"},
                "rejected": {"role": "assistant", "content": "BAD"},
            }
        )
        + "\n"
    )
    pref_ds = PreferenceStreamingDataset(
        str(pref_path),
        tokenizer=tok,
        prefetch_max_cached=0,
        apply_chat_template_kwargs={"hy4_opensearch_vl": True},
    )
    pair = pref_ds.get_processed_pair(0)
    assert pair is not None
    assert 9 not in pair.chosen_tokens.tolist()
    assert 9 not in pair.rejected_tokens.tolist()
    assert pair.chosen_prompt_length == pair.rejected_prompt_length


def test_load_vision_maps_native_vit_keys(tmp_path):
    from safetensors.torch import save_file

    from relax.models.hy_v4_flash.vision import VisionTower
    from relax.models.hy_v4_flash.weights import Weights

    vcfg = SimpleNamespace(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        patch_size=2,
        max_image_size=4,
        rms_norm_eps=1e-6,
        out_hidden_size=12,
        interpolate_mode="bicubic",
    )
    tower = VisionTower(vcfg)
    native = {}
    for idx, (key, tensor) in enumerate(tower.state_dict().items()):
        vit_key = "vit." + key.removeprefix("encoder.").replace(".layer_norm1.", ".input_layernorm.").replace(
            ".layer_norm2.", ".post_attention_layernorm."
        ).replace(".out_proj.", ".o_proj.").replace(".fc1.", ".dense_h_to_4h.").replace(".fc2.", ".dense_4h_to_h.")
        native[vit_key] = torch.full_like(tensor, float(idx + 1))
    save_file(native, tmp_path / "vision.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(native, "vision.safetensors")})
    )
    Weights(tmp_path).load_vision(tower)
    for idx, tensor in enumerate(tower.state_dict().values()):
        assert torch.equal(tensor, torch.full_like(tensor, float(idx + 1)))


def test_image_metric_inputs_fallback_without_spans():
    from relax.utils.multimodal.stats import get_image_metric_inputs, get_multimodal_token_counts

    grids, exact = get_image_metric_inputs({"image_grid_hws": [[4, 4]]})
    assert grids == [(1, 4, 4)]
    assert exact is None
    assert get_multimodal_token_counts({"image_grid_hws": [[4, 4]]})["image"] == 4


def test_sglang_engram_hasher_masks_restored_visual_tokens():
    from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

    from relax.models.hy_v4_flash.sglang.model import FlashEngramHasher, HYV4FlashForConditionalGeneration

    cfg = SimpleNamespace(
        engram_layer_ids=[1],
        engram_max_ngram_size=2,
        engram_layer_head_vocab_sizes={"1": [[17]]},
        engram_pad_id=0,
        engram_seed=0,
        vocab_size=32,
    )
    hasher = FlashEngramHasher(cfg)
    hasher.visual_token_ids = (12, 13)
    hasher.load_lookup(torch.arange(32, dtype=torch.int64))
    hasher.init_history(4, torch.device("cpu"))
    pad_val = MM_PAD_SHIFT_VALUE + 7
    input_ids = torch.tensor([3, pad_val, 5], dtype=torch.int64)
    mode = SimpleNamespace(is_decode_or_idle=lambda: False, is_target_verify=lambda: False)
    batch = SimpleNamespace(
        forward_mode=mode,
        req_pool_indices=torch.tensor([1], dtype=torch.int64),
        extend_seq_lens=torch.tensor([3], dtype=torch.int64),
        positions=torch.tensor([0, 1, 2], dtype=torch.int64),
        engram_history=None,
        out_cache_loc=None,
    )
    mm_pad_ids = (torch.tensor([pad_val], dtype=torch.int64), torch.tensor([12], dtype=torch.int64))
    hashes = hasher(input_ids, batch, mm_pad_ids=mm_pad_ids)
    assert (hashes[1] == -1).all()
    assert (hashes[0] >= 0).all() and (hashes[2] >= 0).all()

    stub = SimpleNamespace(visual_token_ids=(12, 13))
    empty_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: False),
        contains_mm_inputs=lambda: True,
        mm_inputs=[SimpleNamespace(mm_items=[])],
    )
    assert HYV4FlashForConditionalGeneration._mm_pad_ids(stub, empty_batch, torch.device("cpu")) is None


def test_selective_replay_does_not_leak_caches_and_permute_common():
    from relax.models.common.permute import PermuteAlongDim
    from relax.models.hy_v4_flash.model import LatentMoE
    from relax.models.hy_v4_flash.sglang.processing import adaptive_resize
    from relax.models.qwen3_8.ops.gdn_cp_ops import PermuteAlongDim as QwenPermute

    assert PermuteAlongDim is QwenPermute
    assert adaptive_resize(8, 8, 2) == (32, 32)

    cfg = config()
    moe = LatentMoE(cfg, None)
    engram = Engram(cfg, cfg.engram_layer_ids[0], None)
    engram.bind(torch.arange(cfg.vocab_size), torch.randn(36, 2))
    x = torch.randn(4, cfg.hidden_size)
    replay = {"recompute": False}
    _ = moe(x, replay)
    assert "router" not in replay and "ids" not in replay
    streams = torch.randn(4, cfg.hc_mult, cfg.hidden_size)
    _ = engram(streams, torch.tensor([1, 2, 3, 4]), torch.arange(4), replay)
    assert "engram" not in replay
