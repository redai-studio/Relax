# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU contracts for document isolation, CP layout and loss normalization."""

import copy
import datetime
import inspect
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from relax.backends.fsdp_turbo.packed_model import _backbone_forward, _bind, _decoder_forward, _ple_forward
from relax.backends.fsdp_turbo.packed_sft import DocumentLayout, document_weighted_mean
from relax.backends.fsdp_turbo.performance_config import PerformanceConfig
from relax.utils.data.document_packing import document_packs


def test_wrapped_decoder_keeps_recompute_argument_binding():
    class Decoder(nn.Module):
        def forward(self, hidden_states, position_embeddings=None, **kwargs):
            return hidden_states + position_embeddings

    module = Decoder()
    _bind(module, _decoder_forward)
    hidden = torch.tensor([2.0], requires_grad=True)
    positions = torch.tensor([3.0])
    # Turbo recompute binds arguments before entering its checkpoint wrapper.
    bound = inspect.signature(module.forward).bind(
        hidden,
        position_embeddings=positions,
        sft_packing_layout=DocumentLayout((1,)),
    )
    output = checkpoint(module, *bound.args, use_reentrant=False, **bound.kwargs)
    torch.testing.assert_close(output, torch.tensor([5.0]))
    output.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))


def test_singleton_backbone_accepts_vision_bound_positional_arguments():
    class Backbone:
        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            **kwargs,
        ):
            assert position_ids is past_key_values is inputs_embeds is None
            return input_ids + attention_mask

    backbone = Backbone()
    backbone._relax_model_forward = backbone.forward
    vision_signature = inspect.signature(backbone.forward)
    _bind(backbone, _backbone_forward, "_relax_model_forward")
    bound = vision_signature.bind(
        input_ids=torch.tensor([2]),
        attention_mask=torch.tensor([3]),
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
    )
    torch.testing.assert_close(backbone._relax_model_forward(*bound.args, **bound.kwargs), torch.tensor([5]))


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_document_shards_preserve_standalone_boundaries(cp):
    lengths = (5, 13, 3)
    source = torch.arange(sum(lengths)).reshape(1, -1)
    parts = [DocumentLayout(lengths, cp, rank).shard(source, fill=-100) for rank in range(cp)]
    for i, doc in enumerate(source.split(lengths, dim=1)):
        rebuilt = torch.cat([part.split(DocumentLayout(lengths, cp).local_lengths, dim=1)[i] for part in parts], 1)
        torch.testing.assert_close(rebuilt[:, : doc.size(1)], doc)
        assert (rebuilt[:, doc.size(1) :] == -100).all()
        if cp > 1:
            # Same boundary as separately padding this document to cp*4.
            assert rebuilt.size(1) == (doc.size(1) + cp * 4 - 1) // (cp * 4) * (cp * 4)


def test_target_shift_never_supervises_next_document():
    layout = DocumentLayout((3, 2))
    values = torch.tensor([[11, 12, 13, 21, 22]])
    assert layout.shift(values, fill=-100).tolist() == [[12, 13, -100, 22, -100]]
    assert layout.shift(values, fill=-100, amount=2).tolist() == [[13, -100, -100, -100, -100]]


def test_cp_padding_cannot_exceed_token_budget():
    with pytest.raises(ValueError, match="16 physical tokens"):
        document_packs([9], 10, cp_size=2)


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_pack_budget_and_sample_coverage(cp):
    lengths = [17, 5, 3, 32, 1, 9]
    packs = document_packs(lengths, 48, cp)
    flattened = [i for pack in packs for i in pack]
    assert sorted(flattened) == list(range(len(lengths)))
    if cp == 1:
        assert flattened == list(range(len(lengths)))
    assert packs == document_packs(lengths, 48, cp)
    for pack in packs:
        assert len(pack) <= 2
        assert sum(DocumentLayout(tuple(lengths[i] for i in pack), cp).padded_lengths) <= 48
        if cp > 1:
            assert sum(DocumentLayout(tuple(lengths[i] for i in pack), cp).padded_lengths) <= max(
                DocumentLayout(tuple(lengths), cp).padded_lengths
            )


def test_cp_pairs_nonadjacent_short_documents_without_raising_budget():
    lengths = [8, 32, 32, 8]
    assert document_packs(lengths, 64, cp_size=2) == [[0, 3], [1], [2]]
    # A step with no feasible pair must retain all standalone documents.
    assert document_packs([24, 32, 24, 32], 64, cp_size=2) == [[0], [1], [2], [3]]


def test_nonadjacent_pack_preserves_tokens_targets_mtp_and_modality_indices(monkeypatch):
    from relax.backends.fsdp_turbo import model_utils
    from relax.backends.fsdp_turbo.packed_sft import packed_sft_loss

    scale = torch.tensor(1.0, requires_grad=True)
    model = SimpleNamespace(
        model=SimpleNamespace(
            sft_chunk_rows=2,
            config=SimpleNamespace(text_config=SimpleNamespace(indexer_compress_ratio=4)),
        )
    )
    data = {
        "total_lengths": [3, 2, 4],
        "tokens": [torch.tensor([10, 11, 12]), torch.tensor([20, 21]), torch.tensor([30, 31, 32, 33])],
        "loss_masks": [torch.tensor([0, 1, 1]), torch.tensor([0, 1]), torch.tensor([0, 0, 1, 1])],
        "multimodal_train_inputs": [{"pixel_values": torch.tensor([[i]])} for i in (10, 20, 30)],
    }

    def capture_forward(model, ids, attention_mask, **kwargs):
        assert ids.tolist() == [[10, 11, 12, 30, 31, 32, 33]]
        assert kwargs["labels"] is ids
        assert kwargs["sft_targets"].tolist() == [[11, 12, -100, -100, 32, 33, -100]]
        assert kwargs["mtp_loss_mask"].tolist() == [[True, True, False, False, True, True, False]]
        assert kwargs["sft_packing_layout"].lengths == (3, 4)
        assert kwargs["sft_doc_weights"].tolist() == [2.0, 2.0]
        assert kwargs["sft_backbone_positions"][0].tolist() == [[0, 1, 2, 0, 1, 2, 3]]
        assert kwargs["pixel_values"].tolist() == [[10], [30]]
        return torch.ones_like(ids, dtype=torch.float32) * scale

    monkeypatch.setattr(model_utils, "_forward_token_nll", capture_forward)
    monkeypatch.setattr(model_utils, "_take_mtp_loss", lambda model: 2 * scale)
    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 1))
    loss, metrics = packed_sft_loss(model, data, [0, 2], torch.device("cpu"), 0.2, True, 8)
    torch.testing.assert_close(loss, torch.tensor(0.7))
    loss.backward()
    torch.testing.assert_close(scale.grad, torch.tensor(0.7))
    assert metrics["token_count"] == 4
    assert metrics["mtp_denominator"] == 4


def test_packed_mtp_releases_projection_before_decoder_without_changing_gradients(monkeypatch):
    from relax.backends.fsdp_turbo import model_utils
    from relax.backends.fsdp_turbo.packed_model import _mtp_forward

    torch.manual_seed(31)
    projection = nn.Linear(3, 3)
    embedding_projection = nn.Linear(3, 3)
    embedding = nn.Embedding(16, 3)
    hidden = torch.randn(1, 5, 6, requires_grad=True)
    layout = DocumentLayout((3, 2))
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    captured = {}
    keep_alive = []

    def capture(module, args, output):
        captured["projection"] = weakref.ref(output)
        if captured["retain"]:
            keep_alive.append(output)

    def decoder(states, **kwargs):
        assert (captured["projection"]() is not None) == captured["retain"]
        return states.sin()

    model = SimpleNamespace(
        config=SimpleNamespace(mtp_num_layers=1, hidden_size=3, sft_chunk_rows=2),
        hc_count=2,
        _prepare_position_ids=lambda _, tokens, *args: (torch.arange(tokens.shape[1])[None], None, None),
        pre_fc_norm_embedding=nn.Identity(),
        pre_fc_norm_hidden=nn.Identity(),
        fc_hidden=projection,
        fc_embedding=embedding_projection,
        layers=[decoder],
        hyper_connection_mixer=lambda states: states.view(1, 5, 2, 3).mean(2),
    )
    projection.register_forward_hook(capture)
    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 1))
    parameters = [hidden, *projection.parameters(), *embedding_projection.parameters(), *embedding.parameters()]
    results = []
    for retain in (True, False):
        captured["retain"] = retain
        loss = _mtp_forward(
            model,
            None,
            hidden,
            input_ids=ids,
            labels=ids,
            attention_mask=torch.ones_like(ids),
            embed_tokens=embedding,
            rotary_emb=lambda *args: None,
            output_layer=lambda states, targets, **kwargs: states.square().sum(-1) * targets.ne(-100),
            sft_packing_layout=layout,
            sft_doc_weights=torch.tensor([2.0, 1.0]),
        )[0]
        results.append((loss.detach(), torch.autograd.grad(loss, parameters)))
        keep_alive.clear()
    torch.testing.assert_close(results[0], results[1])


def test_mtp_uses_main_token_weight_not_mtp_token_weight():
    layout = DocumentLayout((3, 4, 2))
    # Last document has no MTP supervision but must retain its main-token weight.
    targets = torch.tensor([[1, -100, -100, 1, 1, -100, -100, -100, -100]])
    nll = torch.tensor([[2.0, 0, 0, 6.0, 2.0, 0, 0, 0, 0]], requires_grad=True)
    weights = torch.tensor([3.0, 5.0, 2.0])
    loss = document_weighted_mean(nll, targets, weights, layout)
    torch.testing.assert_close(loss, torch.tensor(2.6))  # (2*3 + (6+2)/2*5 + 0*2)/10
    loss.backward()
    torch.testing.assert_close(nll.grad[:, :3], torch.full((1, 3), 0.3))
    torch.testing.assert_close(nll.grad[:, 3:7], torch.full((1, 4), 0.25))


class _LexicalConvolution(nn.Module):
    """Small real convolution to exercise the PLE forward/checkpoint
    adapter."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 2, 3, padding=2, bias=False)

    def forward(self, hidden_states, input_ids, past_key_values=None, conv_mask=None):
        result = self.conv(hidden_states.transpose(1, 2))[..., : hidden_states.size(1)].transpose(1, 2).sigmoid()
        return result * hidden_states


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple = _LexicalConvolution()

    def forward(self, hidden_states, *, ids, **kwargs):
        return self.ple(hidden_states, ids)


def test_checkpoint_restores_document_isolation_and_gradients():
    torch.manual_seed(12)
    layer = _Decoder()
    reference = copy.deepcopy(layer)
    _bind(layer, _decoder_forward)
    _bind(layer.ple, _ple_forward)
    # Turbo captures the bound forward when it installs recomputation.
    captured = layer.forward
    layout = DocumentLayout((3, 5))
    x = torch.randn(1, 8, 2, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    ids = torch.ones(1, 8, dtype=torch.long)
    result = checkpoint(captured, x, ids=ids, sft_packing_layout=layout, use_reentrant=False)
    expected = torch.cat(
        [
            reference(doc, ids=doc_ids)
            for doc, doc_ids in zip(
                ref_x.split((3, 5), 1),
                ids.split((3, 5), 1),
            )
        ],
        1,
    )
    result.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(x.grad, ref_x.grad)
    torch.testing.assert_close(layer.ple.conv.weight.grad, reference.ple.conv.weight.grad)


def test_switch_defaults_off_and_rejects_truthy_strings():
    assert not PerformanceConfig.from_dict({}).use_packing
    assert PerformanceConfig.from_dict({"use_packing": True}).use_packing
    with pytest.raises(ValueError, match="use_packing must be a boolean"):
        PerformanceConfig.from_dict({"use_packing": "false"})


def _distributed_mtp_worker(rank, world_size, rendezvous):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        layout = DocumentLayout((3, 4, 2), world_size, rank)
        labels = torch.tensor([[1, -100, -100, 1, 1, -100, -100, -100, -100]])
        values = torch.tensor([[2.0, 0, 0, 6.0, 2.0, 0, 0, 0, 0]])
        weights = torch.tensor([3.0, 5.0, 2.0])
        local_labels = layout.shard(labels, fill=-100)
        local_values = layout.shard(values).requires_grad_()
        nll = local_values * local_labels.ne(-100)
        loss = document_weighted_mean(nll, local_labels, weights, layout, dist.group.WORLD)
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(2.6))
        expected = torch.tensor([[0.3, 0, 0, 0.25, 0.25, 0, 0, 0, 0]]) * world_size
        torch.testing.assert_close(local_values.grad, layout.shard(expected))
    finally:
        dist.destroy_process_group()


def test_cp2_mtp_loss_and_backward_compensation():
    pytest.importorskip("fsdp_turbo.distributed.context_parallel.loss")
    with tempfile.TemporaryDirectory(prefix="s00791173-packing-cp2-") as directory:
        rendezvous = (Path(directory) / "store").as_uri()
        torch.multiprocessing.spawn(_distributed_mtp_worker, args=(2, rendezvous), nprocs=2, join=True)


def test_packed_forward_passes_non_unit_temperature_to_head():
    from relax.backends.fsdp_turbo.packed_model import _model_forward
    from relax.backends.fsdp_turbo.packed_sft import DocumentLayout

    hidden = torch.zeros((1, 2, 3))
    seen = {}

    def backbone(**kwargs):
        assert "sft_temperature" not in kwargs
        return SimpleNamespace(last_hidden_state=hidden)

    def head(states, **kwargs):
        seen.update(kwargs)
        return states

    model = SimpleNamespace(
        enable_mtp=False, model=backbone, lm_head=head, sft_chunk_rows=2, fsdp_original_output_dtype=None
    )
    result = _model_forward(
        model,
        None,
        sft_packing_layout=DocumentLayout((2,), 1, 0, 1),
        sft_targets=torch.tensor([[1, -100]]),
        sft_temperature=0.65,
    )
    assert result is hidden
    assert seen["temperature"] == 0.65
