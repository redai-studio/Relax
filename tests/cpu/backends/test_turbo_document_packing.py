# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU contracts for document isolation, CP layout and loss normalization."""

import copy
import inspect
import weakref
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


@pytest.mark.parametrize("vision_balance", [False, True])
@pytest.mark.parametrize("evaluate", [True, False])
def test_nonadjacent_pack_preserves_tokens_targets_mtp_and_modality_indices(monkeypatch, vision_balance, evaluate):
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

    if vision_balance:
        model.model._relax_vision_metadata = True
        model.model.model = SimpleNamespace(
            get_rope_index=lambda input_ids, **kw: (
                torch.arange(input_ids.size(1)).view(1, 1, -1).expand(3, 1, -1),
                None,
            )
        )
        data["multimodal_train_inputs"][0]["image_grid_thw"] = torch.tensor([[1, 1, 1]])
        data["multimodal_train_inputs"][2] = None

    def capture_forward(model, ids, attention_mask, **kwargs):
        assert ids.tolist() == [[10, 11, 12, 30, 31, 32, 33]]
        if evaluate:
            assert not torch.is_grad_enabled()
            assert kwargs["labels"] is None and kwargs["mtp_loss_mask"] is None
        else:
            assert kwargs["labels"] is ids
            assert kwargs["mtp_loss_mask"].tolist() == [[True, True, False, False, True, True, False]]
        assert kwargs["sft_targets"].tolist() == [[11, 12, -100, -100, 32, 33, -100]]
        assert kwargs["sft_packing_layout"].lengths == (3, 4)
        assert kwargs["sft_doc_weights"].tolist() == [2.0, 2.0]
        assert kwargs["sft_backbone_positions"][0].tolist() == [[0, 1, 2, 0, 1, 2, 3]]
        if vision_balance:
            assert kwargs["pixel_values"].tolist() == [[10]]
            assert kwargs["_relax_vision_grids"] == {"image": [[1, 1, 1]]}
        else:
            assert kwargs["pixel_values"].tolist() == [[10], [30]]
            assert "_relax_vision_grids" not in kwargs
        return torch.ones_like(ids, dtype=torch.float32) * scale

    monkeypatch.setattr(model_utils, "_forward_token_nll", capture_forward)
    monkeypatch.setattr(model_utils, "_take_mtp_loss", lambda model: 2 * scale)
    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 1))
    if evaluate:
        model.config = SimpleNamespace(relax_performance=PerformanceConfig(use_packing=True))
        assert model_utils.sft_microbatch_nll_stats(model, data, [0, 2], torch.device("cpu")) == (4.0, 4)
        return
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


def test_packed_mtp_detaches_only_backbone():
    from relax.backends.fsdp_turbo.packed_model import _mtp_forward

    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    backbone = torch.ones(1, 8, 1, requires_grad=True)
    steps = []

    def decoder(states, **kwargs):
        steps.append(states)
        return states * 2

    model = SimpleNamespace(
        config=SimpleNamespace(mtp_num_layers=2, hidden_size=1, sft_chunk_rows=2, mtp_detach_backbone=True),
        hc_count=1,
        _prepare_position_ids=lambda _, tokens, *args: (torch.arange(tokens.shape[1])[None], None, None),
        pre_fc_norm_embedding=nn.Identity(),
        pre_fc_norm_hidden=nn.Identity(),
        fc_hidden=nn.Identity(),
        fc_embedding=nn.Identity(),
        layers=[decoder],
        hyper_connection_mixer=None,
    )
    losses = _mtp_forward(
        model,
        None,
        backbone,
        input_ids=ids,
        labels=ids,
        attention_mask=torch.ones_like(ids),
        embed_tokens=lambda tokens: torch.zeros_like(tokens).float().unsqueeze(-1),
        rotary_emb=lambda *args: None,
        output_layer=lambda states, targets, **kwargs: states.squeeze(-1) * targets.ne(-100),
        sft_packing_layout=DocumentLayout((4, 4)),
        sft_doc_weights=torch.ones(2),
    )
    first, trunk = torch.autograd.grad(losses[1], (steps[0], backbone), allow_unused=True)
    assert trunk is None
    assert first.sum().item() == 4.0


@pytest.mark.parametrize("vp", [{"vp_plan": {"ngram_embedding": 0}}, {"vocab_parallel_size": 4}])
def test_packing_rejects_vp_ple_before_binding(vp):
    from relax.backends.fsdp_turbo.packed_model import install_packing

    model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen4_exp"),
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[SimpleNamespace(ple=nn.Identity())])),
        enable_mtp=False,
    )
    config = SimpleNamespace(
        distributed=SimpleNamespace(tensor_parallel_size=1, **vp),
        memory=SimpleNamespace(chunk_loss=True),
        relax_performance=PerformanceConfig(use_packing=True),
    )
    turbo = SimpleNamespace(model=model, config=config)
    with pytest.raises(ValueError, match="replicated PLE"):
        install_packing(turbo, SimpleNamespace(loss_type="policy_loss"))
    with pytest.raises(ValueError, match="MBS1"):
        install_packing(turbo, SimpleNamespace(loss_type="sft", micro_batch_size=2))


def test_routing_replay_rejects_ulysses_at_install():
    from relax.backends.fsdp_turbo.routing_replay import install_router_replay

    # Without packing there is no document layout to shard the replay rows,
    # so Ulysses CP>1 must stay rejected at install time.
    model = SimpleNamespace(config=SimpleNamespace(distributed=SimpleNamespace(ulysses_parallel_size=2)))
    with pytest.raises(ValueError, match="requires use_packing"):
        install_router_replay(model, SimpleNamespace())


def test_routing_replay_installs_under_packed_ulysses(monkeypatch):
    from relax.backends.fsdp_turbo.routing_replay import install_router_replay

    class Qwen4ExpTextTopKRouter(torch.nn.Module):
        # install_router_replay matches either the real transformers class or
        # this module-name twin, so the stub drives the full attach path.
        def __init__(self):
            super().__init__()
            self.top_k = 2

    monkeypatch.setenv("RELAX_SFT_ROUTER_FP32", "1")
    backbone = torch.nn.Module()
    backbone.add_module("layers", torch.nn.Module())
    first_layer = torch.nn.Module()
    backbone.layers.add_module("0", first_layer)
    router = Qwen4ExpTextTopKRouter()
    first_layer.add_module("router", router)
    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=2),
        relax_performance=PerformanceConfig(use_packing=True),
    )
    model = SimpleNamespace(config=config, model=backbone)
    args = SimpleNamespace(
        routing_replay_allow_mismatch=False,
        routing_replay_log_steps=0,
        routing_replay_dump_dir=None,
    )

    controller = install_router_replay(model, args)

    # The packed topology passes the Ulysses gate and the router is attached.
    assert sorted(controller.routers) == [0]
    assert router._routing_replay_controller is controller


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


class _CachedConvolution(_LexicalConvolution):
    def forward(self, hidden_states, input_ids, cache, conv_mask=None, **kwargs):
        assert cache is self.expected_cache
        assert "sft_packing_layout" not in kwargs
        assert kwargs["use_cache"] is False
        torch.testing.assert_close(kwargs["position_ids"], input_ids)
        torch.testing.assert_close(conv_mask, input_ids >= 2)
        return super().forward(hidden_states, input_ids, cache, conv_mask)


class _CachedDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple = _CachedConvolution()
        self.ple.expected_cache = None

    def forward(self, hidden_states, *, ids, **kwargs):
        return self.ple(hidden_states, ids, None, conv_mask=ids >= 2, **kwargs)


def test_ple_cache_and_kwargs_pass_through_without_packing():
    module = _CachedConvolution()
    cache = module.expected_cache = object()
    _bind(module, _ple_forward)
    ids = torch.arange(5)[None]
    hidden = torch.randn(1, 5, 2)
    output = module(hidden, ids, cache=cache, conv_mask=ids >= 2, use_cache=False, position_ids=ids)
    torch.testing.assert_close(output, _LexicalConvolution.forward(module, hidden, ids, cache, ids >= 2))


@pytest.mark.parametrize("decoder", [_Decoder, _CachedDecoder])
def test_checkpoint_restores_document_isolation_and_gradients(decoder):
    torch.manual_seed(12)
    layer = decoder()
    reference = copy.deepcopy(layer)
    _bind(layer, _decoder_forward)
    _bind(layer.ple, _ple_forward)
    # Turbo captures the bound forward when it installs recomputation.
    captured = layer.forward
    layout = DocumentLayout((3, 5))
    x = torch.randn(1, 8, 2, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    ids = torch.arange(8)[None]
    result = checkpoint(
        captured, x, ids=ids, sft_packing_layout=layout, use_reentrant=False, position_ids=ids, use_cache=False
    )
    expected = torch.cat(
        [
            reference(doc, ids=doc_ids, position_ids=doc_ids, use_cache=False)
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


def test_sft_loss_uses_unpacked_forward_by_default():
    from relax.backends.fsdp_turbo.model_utils import sft_microbatch_loss

    class TinyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(relax_performance=PerformanceConfig.from_dict({}))
            self.logits = nn.Parameter(torch.zeros(2))

        def forward(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=self.logits.expand(*input_ids.shape, -1))

    model = TinyCausalLM()
    data = {
        "tokens": [torch.tensor([0, 1]), torch.tensor([1, 1])],
        "total_lengths": [2, 2],
        "loss_masks": [torch.tensor([0, 1]), torch.tensor([0, 1])],
    }
    loss, _ = sft_microbatch_loss(model, data, [0, 1], torch.device("cpu"), 2, per_token_loss=True, step_token_count=2)
    torch.testing.assert_close(loss, torch.tensor(2.0).log())
    loss.backward()
    torch.testing.assert_close(model.logits.grad, torch.tensor([0.5, -0.5]))


@pytest.mark.parametrize(("cp_size", "rank"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("indices", [[0], [0, 2]])
def test_grpo_empty_response_pack_backpropagates_zero(monkeypatch, cp_size, rank, indices):
    from relax.backends.fsdp_turbo import model_utils

    class TinyChunkedLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.sft_chunk_rows = 2
            self.config = SimpleNamespace(
                relax_performance=PerformanceConfig.from_dict({"use_packing": True}),
                text_config=SimpleNamespace(indexer_compress_ratio=2),
            )
            self.logits = nn.Parameter(torch.zeros(2))
            self.mtp_weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, input_ids, attention_mask, sft_targets, sft_packing_layout=None, **kwargs):
            torch.testing.assert_close(kwargs["labels"], input_ids)
            assert not kwargs["mtp_loss_mask"].any()
            self._last_mtp_loss = self.mtp_weight * kwargs["mtp_loss_mask"].float().sum()
            if sft_packing_layout is None:
                targets = sft_targets.chunk(cp_size, dim=1)[rank]
            else:
                targets = sft_packing_layout.shard(sft_targets, fill=-100)
            return nn.functional.cross_entropy(
                self.logits.expand(targets.numel(), -1), targets.flatten(), reduction="none"
            ).view_as(targets)

    # Exercise the real zero-size gather branch with both CP ranks' geometry.
    # Since neither rank has a fragment, the branch needs no process group.
    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, rank, cp_size))
    # Use the same eager policy math as the NPU training path.
    monkeypatch.setattr(
        model_utils,
        "compute_policy_loss",
        getattr(model_utils.compute_policy_loss, "_torchdynamo_orig_callable", model_utils.compute_policy_loss),
    )
    model = TinyChunkedLM()
    args = SimpleNamespace(
        use_rollout_logprobs=False,
        get_mismatch_metrics=False,
        rollout_temperature=1.0,
        eps_clip=0.2,
        eps_clip_high=None,
        eps_clip_c=None,
        advantage_estimator="grpo",
        calculate_per_token_loss=True,
    )
    data = {
        "tokens": [torch.tensor([0, 1, 0]), torch.tensor([1, 0, 1])],
        "total_lengths": [3, 3],
        "response_lengths": [0, 1],
        "loss_masks": [torch.empty(0), torch.ones(1)],
        "advantages": [torch.empty(0), torch.ones(1)],
        "log_probs": [torch.empty(0), -torch.tensor([2.0]).log()],
    }
    # Sample 1 contributes a token to the step, but this microbatch has none.
    for values in data.values():
        values.append(values[0].clone() if torch.is_tensor(values[0]) else values[0])
    loss, _ = model_utils.grpo_microbatch_loss(
        model, args, data, indices, torch.device("cpu"), step_token_count=1, mtp_loss_scaling=0.1
    )
    torch.testing.assert_close(loss, torch.tensor(0.0))
    loss.backward()
    torch.testing.assert_close(model.logits.grad, torch.zeros(2))
    torch.testing.assert_close(model.mtp_weight.grad, torch.tensor(0.0))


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


def test_rl_singleton_uses_native_head_for_recompute_and_training():
    from relax.backends.fsdp_turbo.model_utils import compute_rollout_log_probs
    from relax.backends.fsdp_turbo.packed_rl import packed_response_log_probs

    class NativeHead(nn.Module):
        sft_chunk_rows = 2
        config = SimpleNamespace(relax_performance=PerformanceConfig(use_packing=True))

        def forward(self, input_ids, attention_mask, sft_targets, sft_temperature, **kwargs):
            assert "sft_packing_layout" not in kwargs
            torch.testing.assert_close(sft_targets, torch.tensor([[1, 0, 1]]))
            if torch.is_grad_enabled():
                torch.testing.assert_close(kwargs["labels"], input_ids)
                torch.testing.assert_close(kwargs["mtp_loss_mask"], torch.tensor([[False, True, False, False]]))
            else:
                assert "labels" not in kwargs
            return torch.tensor([[1.0, 2.0, 3.0]]) / sft_temperature

    model = NativeHead()
    data = dict(
        tokens=[torch.tensor([0, 1, 0, 1])], total_lengths=[4], response_lengths=[2], loss_masks=[torch.tensor([1, 0])]
    )
    device = torch.device("cpu")
    old = compute_rollout_log_probs(model, data, [[0]], device, temperature=0.5)
    new, _ = packed_response_log_probs(model, data, [0], device, temperature=0.5, with_mtp=True)
    torch.testing.assert_close(old[0], torch.tensor([-4.0, -6.0]))
    torch.testing.assert_close(new[0], old[0])


@pytest.mark.parametrize("sft", [True, False])
def test_packed_chunk_loss_accepts_mtp_with_ulysses(sft):
    from relax.backends.fsdp_turbo.turbo_config_utils import validate_turbo_config

    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=4),
        module_patches=None,
        model=SimpleNamespace(mtp_num_layers=1),
        memory=SimpleNamespace(chunk_loss=True),
        relax_performance=PerformanceConfig(use_packing=True),
    )
    validate_turbo_config(config, allow_cp=sft, native_cp=True)
    config.distributed.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP=1"):
        validate_turbo_config(config, allow_cp=sft, native_cp=True)


def test_indexer_compress_ratio_defaults_at_cp1_and_requires_explicit_at_cp_gt_1():
    from relax.backends.fsdp_turbo.packed_sft import indexer_compress_ratio

    assert indexer_compress_ratio({"indexer_compress_ratio": 4}, cp_size=1) == 4
    assert indexer_compress_ratio({"indexer_compress_ratio": 4}, cp_size=2) == 4
    assert indexer_compress_ratio(SimpleNamespace(indexer_compress_ratio=2), cp_size=2) == 2
    assert indexer_compress_ratio({}, cp_size=1) == 1
    assert indexer_compress_ratio(SimpleNamespace(), cp_size=1) == 1
    with pytest.raises(ValueError, match="CP > 1 requires text_config.indexer_compress_ratio"):
        indexer_compress_ratio({}, cp_size=2)
    with pytest.raises(ValueError, match="CP > 1 requires text_config.indexer_compress_ratio"):
        indexer_compress_ratio(SimpleNamespace(), cp_size=2)


def test_glm5_packed_attention_wrappers_isolate_documents_and_shared_topk():
    from relax.backends.fsdp_turbo.models.glm5_next import glm5_next_packed_token_nll, install_glm5_next_packing
    from relax.backends.fsdp_turbo.models.glm5_next.packing import _glm5_dsa_forward, _glm5_linear_attn_forward
    from relax.backends.fsdp_turbo.packed_model import install_packing, prepare_packing
    from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, set_sft_model_options

    class _LinearAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_cu_seqlens = []
            self.seen_cu_tensors = []

        def forward(self, hidden_states, cache_params=None, attention_mask=None, cu_seqlens=None, **kwargs):
            self.seen_cu_seqlens.append(None if cu_seqlens is None else cu_seqlens.tolist())
            self.seen_cu_tensors.append(cu_seqlens)
            return hidden_states * 2.0

    class _DsaAttn(nn.Module):
        def __init__(self, emit_topk: bool):
            super().__init__()
            self.emit_topk = emit_topk
            self.seen_pos = []
            self.seen_prev_topk = []

        def forward(self, hidden_states, attention_mask=None, past_key_values=None, prev_topk_indices=None, **kwargs):
            bsz, seqlen, _ = hidden_states.shape
            pos = kwargs.get("position_ids")
            self.seen_pos.append(None if pos is None else pos.tolist())
            self.seen_prev_topk.append(None if prev_topk_indices is None else prev_topk_indices.tolist())
            # Document-local sum depends only on tokens within this document.
            out = hidden_states + hidden_states.mean(dim=1, keepdim=True)
            topk = torch.arange(seqlen).view(1, seqlen, 1).expand(bsz, seqlen, 2) if self.emit_topk else None
            return out, None, topk

    class _Layer(nn.Module):
        def __init__(self, block_type: str, emit_topk: bool = False):
            super().__init__()
            self.block_type = block_type
            self.self_attn = _LinearAttn() if block_type == "linear_attention" else _DsaAttn(emit_topk)

        def forward(self, hidden_states, position_ids=None, prev_topk_indices=None, **kwargs):
            if self.block_type == "linear_attention":
                return self.self_attn(hidden_states, **kwargs), None
            out, _, topk = self.self_attn(
                hidden_states, position_ids=position_ids, prev_topk_indices=prev_topk_indices, **kwargs
            )
            return out, topk

    layer0 = _Layer("linear_attention")
    layer0_b = _Layer("linear_attention")
    layer1 = _Layer("deepseek_sparse_attention", emit_topk=True)
    layer2 = _Layer("deepseek_sparse_attention", emit_topk=False)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="glm5_next"),
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer0, layer0_b, layer1, layer2])),
    )
    set_sft_model_options(
        model,
        SFTModelOptions(
            use_supervised_projection=True,
            packed_token_nll=glm5_next_packed_token_nll,
            install_packing=install_glm5_next_packing,
        ),
    )
    config = SimpleNamespace(
        distributed=SimpleNamespace(tensor_parallel_size=1, ulysses_parallel_size=1),
        memory=SimpleNamespace(chunk_loss=False),
        relax_performance=PerformanceConfig(use_packing=True),
    )
    args = SimpleNamespace(loss_type="sft", micro_batch_size=1, calculate_per_token_loss=True, context_parallel_size=1)
    turbo = SimpleNamespace(model=model, config=config)

    with pytest.raises(RuntimeError, match="before activation checkpoint wrapping"):
        install_packing(turbo, args)
    prepare_packing(model)

    with pytest.raises(ValueError, match="SFT only"):
        install_packing(
            turbo, SimpleNamespace(loss_type="policy_loss", micro_batch_size=1, calculate_per_token_loss=True)
        )
    with pytest.raises(ValueError, match="TP=CP=1"):
        bad_cfg = copy.deepcopy(config)
        bad_cfg.distributed.ulysses_parallel_size = 2
        install_packing(SimpleNamespace(model=model, config=bad_cfg), args)
    with pytest.raises(ValueError, match="TP=CP=1"):
        install_packing(
            turbo,
            SimpleNamespace(
                loss_type="sft", micro_batch_size=1, calculate_per_token_loss=True, context_parallel_size=2
            ),
        )

    install_packing(turbo, args)
    layout = DocumentLayout((3, 5), cp_size=1, cp_rank=0, compress_ratio=1)
    x = torch.randn(1, 8, 4, requires_grad=True)
    pos = torch.arange(8).unsqueeze(0)

    h0, _ = layer0(x, sft_packing_layout=layout)
    h0_b, _ = layer0_b(h0, sft_packing_layout=layout)
    assert layer0.self_attn.seen_cu_seqlens == [[0, 3, 8]]
    assert layer0_b.self_attn.seen_cu_seqlens == [[0, 3, 8]]
    # Same pack reuses cached cu_seqlens tensor across KDA layers instead of recreating per layer.
    assert layer0.self_attn.seen_cu_tensors[0] is layer0_b.self_attn.seen_cu_tensors[0]
    h1, topk = layer1(h0_b, position_ids=pos, sft_packing_layout=layout)
    h2, _ = layer2(h1, position_ids=pos, prev_topk_indices=topk, sft_packing_layout=layout)
    assert layer1.self_attn.seen_pos == [[[0, 1, 2]], [[0, 1, 2, 3, 4]]]
    assert layer2.self_attn.seen_prev_topk == [
        [[[0, 0], [1, 1], [2, 2]]],
        [[[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]],
    ]

    # Verify per-document standalone equivalence on outputs and gradients.
    ref_x = x.detach().clone().requires_grad_()
    ref_parts = []
    for doc in ref_x.split((3, 5), dim=1):
        r0 = doc * 2.0 * 2.0
        r1 = r0 + r0.mean(dim=1, keepdim=True)
        r2 = r1 + r1.mean(dim=1, keepdim=True)
        ref_parts.append(r2)
    ref_out = torch.cat(ref_parts, dim=1)
    torch.testing.assert_close(h2, ref_out)
    h2.sum().backward()
    ref_out.sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad)

    # Verify non-varlen fallback splits linear attention per document.
    layer0.self_attn._relax_glm5_varlen_kda = False
    layer0.self_attn.seen_cu_seqlens.clear()
    h_fb, _ = layer0(x.detach(), sft_packing_layout=layout)
    assert layer0.self_attn.seen_cu_seqlens == [None, None]
    torch.testing.assert_close(h_fb, x.detach() * 2.0)
    assert _glm5_linear_attn_forward is not None and _glm5_dsa_forward is not None


def test_glm5_packed_sft_loss_matches_unpacked_per_document_loss(monkeypatch):
    from relax.backends.fsdp_turbo import model_utils
    from relax.backends.fsdp_turbo.models.glm5_next import glm5_next_packed_token_nll, install_glm5_next_packing
    from relax.backends.fsdp_turbo.packed_model import install_packing, prepare_packing
    from relax.backends.fsdp_turbo.packed_sft import packed_sft_loss
    from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, set_sft_model_options

    torch.manual_seed(7)

    class _ContextDsaAttn(nn.Module):
        def forward(self, hidden_states, attention_mask=None, past_key_values=None, prev_topk_indices=None, **kwargs):
            # Sequence-wide mean creates cross-document coupling if sft_packing_layout is dropped.
            return hidden_states + hidden_states.mean(dim=1, keepdim=True), None, None

    class _ContextLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_type = "deepseek_sparse_attention"
            self.self_attn = _ContextDsaAttn()

        def forward(self, hidden_states, **kwargs):
            out, _, _ = self.self_attn(hidden_states, **kwargs)
            return out

    class _TinyGlm5(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 4)
            self.layers = nn.ModuleList([_ContextLayer()])
            self.language_model = SimpleNamespace(layers=self.layers)
            self.lm_head = nn.Linear(4, 16, bias=False)
            self.config = SimpleNamespace(
                model_type="glm5_next",
                text_config=SimpleNamespace(eos_token_id=0),
                relax_performance=PerformanceConfig(use_packing=True),
            )
            self.model = self
            set_sft_model_options(
                self,
                SFTModelOptions(
                    use_supervised_projection=True,
                    packed_token_nll=glm5_next_packed_token_nll,
                    install_packing=install_glm5_next_packing,
                ),
            )

        def forward(self, input_ids, attention_mask, sft_packing_layout=None, **kwargs):
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h, sft_packing_layout=sft_packing_layout)
            return SimpleNamespace(logits=self.lm_head(h))

    packed_model = _TinyGlm5()
    unpacked_model = copy.deepcopy(packed_model)
    unpacked_model.config.relax_performance = PerformanceConfig(use_packing=False)

    prepare_packing(packed_model)
    turbo_cfg = SimpleNamespace(
        distributed=SimpleNamespace(tensor_parallel_size=1, ulysses_parallel_size=1),
        memory=SimpleNamespace(chunk_loss=False),
        relax_performance=PerformanceConfig(use_packing=True),
    )
    args = SimpleNamespace(loss_type="sft", micro_batch_size=1, calculate_per_token_loss=True, context_parallel_size=1)
    install_packing(SimpleNamespace(model=packed_model, config=turbo_cfg), args)

    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 1))

    # 1. End-to-end equivalence across two supervised documents with context-dependent attention.
    data = {
        "tokens": [torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6, 7])],
        "total_lengths": [4, 3],
        "loss_masks": [torch.tensor([0, 1, 1, 1]), torch.tensor([0, 1, 1])],
    }
    p_loss, p_metrics = packed_sft_loss(packed_model, data, [0, 1], torch.device("cpu"), 0.0, True, 5)
    p_loss.backward()

    u_loss_0, _ = model_utils.sft_microbatch_loss(
        unpacked_model, data, [0], torch.device("cpu"), num_local_samples=2, per_token_loss=True, step_token_count=5
    )
    u_loss_0.backward()
    u_loss_1, _ = model_utils.sft_microbatch_loss(
        unpacked_model, data, [1], torch.device("cpu"), num_local_samples=2, per_token_loss=True, step_token_count=5
    )
    u_loss_1.backward()

    torch.testing.assert_close(p_loss, u_loss_0 + u_loss_1)
    assert p_metrics["token_count"] == 5
    torch.testing.assert_close(packed_model.embed.weight.grad, unpacked_model.embed.weight.grad)
    torch.testing.assert_close(packed_model.lm_head.weight.grad, unpacked_model.lm_head.weight.grad)

    # 2. Supervise only document 2: document-1-only token embeddings must receive strictly zero gradient.
    #    This fails immediately if adapter.py stops forwarding sft_packing_layout to the model.
    packed_model.zero_grad(set_to_none=True)
    unpacked_model.zero_grad(set_to_none=True)
    doc2_only_data = {
        "tokens": [torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6, 7])],
        "total_lengths": [4, 3],
        "loss_masks": [torch.tensor([0, 0, 0, 0]), torch.tensor([0, 1, 1])],
    }
    p_loss_doc2, _ = packed_sft_loss(packed_model, doc2_only_data, [0, 1], torch.device("cpu"), 0.0, True, 2)
    p_loss_doc2.backward()
    u_loss_doc2, _ = model_utils.sft_microbatch_loss(
        unpacked_model,
        doc2_only_data,
        [1],
        torch.device("cpu"),
        num_local_samples=2,
        per_token_loss=True,
        step_token_count=2,
    )
    u_loss_doc2.backward()

    torch.testing.assert_close(p_loss_doc2, u_loss_doc2)
    assert packed_model.embed.weight.grad[1:5].abs().max().item() == 0.0
    torch.testing.assert_close(packed_model.embed.weight.grad, unpacked_model.embed.weight.grad)

    # 3. Models with use_supervised_projection=True but no packed_token_nll hook (e.g. Kimi)
    #    must be rejected rather than silently routed to GLM-5.
    no_hook_model = copy.deepcopy(unpacked_model)
    set_sft_model_options(no_hook_model, SFTModelOptions(use_supervised_projection=True, packed_token_nll=None))
    with pytest.raises(ValueError, match="chunk loss and whole-step token normalization"):
        packed_sft_loss(no_hook_model, data, [0, 1], torch.device("cpu"), 0.0, True, 5)


def test_length_round_sampler_allows_cp1_without_chunk_loss_or_indexer_ratio(monkeypatch, tmp_path):
    import importlib.util
    import json
    import sys
    import types

    from relax.backends.fsdp_turbo.turbo_config_utils import length_round_sampler

    if "transfer_queue" not in sys.modules and importlib.util.find_spec("transfer_queue") is None:
        tq_mod = types.ModuleType("transfer_queue")
        tq_sampler_mod = types.ModuleType("transfer_queue.sampler")

        class _BaseSampler:
            def __init__(self, *args, **kwargs):
                pass

        tq_sampler_mod.BaseSampler = _BaseSampler
        monkeypatch.setitem(sys.modules, "transfer_queue", tq_mod)
        monkeypatch.setitem(sys.modules, "transfer_queue.sampler", tq_sampler_mod)

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "glm5_next", "text_config": {}}),
        encoding="utf-8",
    )
    yaml_path = tmp_path / "glm5_pack.yaml"
    yaml_path.write_text(
        "relax_performance:\n"
        "  use_packing: true\n"
        "  sft_length_sorted_rounds: true\n"
        "  sft_greedy_packing: true\n"
        "distributed:\n"
        "  tensor_parallel_size: 1\n"
        "  ulysses_parallel_size: 1\n"
        "  expert_parallel_size: 1\n"
        "memory:\n"
        "  chunk_loss: false\n",
        encoding="utf-8",
    )
    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        turbo_config=str(yaml_path),
        hf_checkpoint=str(tmp_path),
        max_tokens_per_gpu=32768,
        global_batch_size=4,
        micro_batch_size=1,
        calculate_per_token_loss=True,
        sft_oversize_strategy="skip",
    )
    sampler = length_round_sampler(args, "sft", dp_size=2)
    assert sampler is not None
    assert sampler.packing_limit == 32768
    assert sampler.compress_ratio == 1
    assert sampler.greedy is True
    assert sampler.sort_rounds is True


def test_glm5_packed_attention_edge_cases_and_unknown_block_type():
    from relax.backends.fsdp_turbo.models.glm5_next import glm5_next_packed_token_nll, install_glm5_next_packing
    from relax.backends.fsdp_turbo.models.glm5_next.packing import (
        _glm5_dsa_forward,
        _glm5_linear_attn_forward,
        _resolve_cu_seqlens_mode,
    )
    from relax.backends.fsdp_turbo.packed_model import install_packing, prepare_packing
    from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, set_sft_model_options

    # 1. Explicit cu_seqlens=None in kwargs must not raise duplicate-kwarg TypeError,
    #    and host/CPU metadata mode reuses a CPU int64 tensor cleanly.
    class _LinearAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_cu = []
            self.seen_cu_devices = []
            self.seen_cu_cpu = []
            self.causal_conv1d_implementation = "triton"

        def forward(
            self, hidden_states, cache_params=None, attention_mask=None, cu_seqlens=None, cu_seqlens_cpu=None, **kwargs
        ):
            self.seen_cu.append(None if cu_seqlens is None else cu_seqlens.tolist())
            self.seen_cu_devices.append(None if cu_seqlens is None else cu_seqlens.device.type)
            self.seen_cu_cpu.append(None if cu_seqlens_cpu is None else cu_seqlens_cpu.tolist())
            return hidden_states

    lin = _LinearAttn()
    lin._relax_glm5_host_cu_seqlens = True
    _bind(lin, _glm5_linear_attn_forward)
    layout = DocumentLayout((3, 5), cp_size=1, cp_rank=0, compress_ratio=1)
    x = torch.randn(1, 8, 2)
    lin(x, cu_seqlens=None, sft_packing_layout=layout)
    assert lin.seen_cu == [[0, 3, 8]]
    assert lin.seen_cu_devices == ["cpu"]
    assert lin.seen_cu_cpu == [None]

    lin._relax_glm5_host_cu_seqlens = False
    lin._relax_glm5_pass_cu_seqlens_cpu = True
    lin.seen_cu.clear()
    lin.seen_cu_cpu.clear()
    lin(x, cu_seqlens=None, cu_seqlens_cpu=None, sft_packing_layout=layout)
    assert lin.seen_cu == [[0, 3, 8]]
    assert lin.seen_cu_cpu == [[0, 3, 8]]

    lin._relax_glm5_varlen_kda = False
    lin.seen_cu.clear()
    lin(x, cu_seqlens=torch.tensor([0, 8]), sft_packing_layout=layout)
    assert lin.seen_cu == [None, None]
    assert _resolve_cu_seqlens_mode(SimpleNamespace(_relax_glm5_kda_backend="triton")) == (False, False)

    # 2. 4D attention_mask must slice along both sequence dimensions, partial doc_topk=None
    #    and mismatched prev_topk_indices must fail fast.
    class _DsaMaskAndTopk(nn.Module):
        def __init__(self, partial_none: bool = False):
            super().__init__()
            self.partial_none = partial_none
            self.mask_shapes = []

        def forward(self, hidden_states, attention_mask=None, past_key_values=None, prev_topk_indices=None, **kwargs):
            if attention_mask is not None:
                self.mask_shapes.append(tuple(attention_mask.shape))
            seqlen = hidden_states.shape[1]
            topk = None if (self.partial_none and seqlen == 3) else torch.zeros(1, seqlen, 2, dtype=torch.long)
            return hidden_states, None, topk

    dsa_ok = _DsaMaskAndTopk(partial_none=False)
    _bind(dsa_ok, _glm5_dsa_forward)
    mask_4d = torch.zeros(1, 1, 8, 8)
    _, _, out_topk = dsa_ok(x, attention_mask=mask_4d, sft_packing_layout=layout)
    assert dsa_ok.mask_shapes == [(1, 1, 3, 3), (1, 1, 5, 5)]
    assert out_topk.shape == (1, 8, 2)
    with pytest.raises(ValueError, match="does not match packed sequence length"):
        dsa_ok(x, prev_topk_indices=torch.zeros(1, 5, 2, dtype=torch.long), sft_packing_layout=layout)

    dsa_partial = _DsaMaskAndTopk(partial_none=True)
    _bind(dsa_partial, _glm5_dsa_forward)
    with pytest.raises(ValueError, match="Inconsistent GLM-5 DSA top-k outputs"):
        dsa_partial(x, sft_packing_layout=layout)

    # 3. Unknown block_type must fail fast in install_packing.
    class _BadLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_type = "unknown_block"
            self.self_attn = nn.Identity()

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    bad_layer = _BadLayer()
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="glm5_next"),
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[bad_layer])),
    )
    set_sft_model_options(
        model,
        SFTModelOptions(
            use_supervised_projection=True,
            packed_token_nll=glm5_next_packed_token_nll,
            install_packing=install_glm5_next_packing,
        ),
    )
    prepare_packing(model)
    config = SimpleNamespace(
        distributed=SimpleNamespace(tensor_parallel_size=1, ulysses_parallel_size=1),
        memory=SimpleNamespace(chunk_loss=False),
        relax_performance=PerformanceConfig(use_packing=True),
    )
    args = SimpleNamespace(loss_type="sft", micro_batch_size=1, calculate_per_token_loss=True, context_parallel_size=1)
    with pytest.raises(ValueError, match="Unsupported GLM-5.3-Flash block_type"):
        install_packing(SimpleNamespace(model=model, config=config), args)


def test_sft_model_options_empty_cache_defaults_off_and_cpu_safe(monkeypatch):
    from relax.backends.fsdp_turbo.sft_options import SFTModelOptions
    from relax.utils.device import device_module

    assert SFTModelOptions().empty_cache_between_packed_microbatches is False
    # Must be a safe no-op on CPU-only runners.
    device_module.empty_cache()

    try:
        import relax.backends.fsdp_turbo.actor as actor_mod
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".", 1)[0] in {
            "ray",
            "transfer_queue",
            "tensordict",
            "transformers",
            "sglang",
            "megatron",
            "pybase64",
            "fsdp_turbo",
        }:
            pytest.skip(f"Real actor import requires optional external runtime dependency: {exc.name}")
        raise

    seen_microbatches: list[list[int]] = []
    empty_cache_after: list[int] = []
    real_empty_cache = actor_mod.device_module.empty_cache

    def _fake_loss(_turbo, _data, microbatch, device, *_a, **_k):
        seen_microbatches.append(list(microbatch))
        w = torch.tensor(1.0, device=device, requires_grad=True)
        return w * 1.0, {"nll_sum": 1.0, "token_count": 1.0}

    def _spy_empty_cache() -> None:
        empty_cache_after.append(len(seen_microbatches))
        real_empty_cache()

    monkeypatch.setattr(actor_mod, "sft_step_supervised_tokens", lambda _data: 3)
    monkeypatch.setattr(actor_mod, "sft_microbatch_loss", _fake_loss)
    monkeypatch.setattr(actor_mod.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(actor_mod.dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(actor_mod.device_module, "empty_cache", _spy_empty_cache)

    def _run_case(*, use_packing: bool, empty_cache_enabled: bool) -> list[int]:
        seen_microbatches.clear()
        empty_cache_after.clear()
        actor = object.__new__(actor_mod.FSDPTurboTrainRayActor)
        actor.args = SimpleNamespace(calculate_per_token_loss=True)
        actor.turbo = object()
        actor._use_document_packing = use_packing
        actor._sft_options = SFTModelOptions(empty_cache_between_packed_microbatches=empty_cache_enabled)
        actor._mtp_loss_scaling = 0.0
        actor._prefetch_module = None
        actor.parallel_state = SimpleNamespace(get_group=lambda _name: None)
        actor._validate_visual_microbatches = lambda *a, **k: None
        actor._train_sft(0, {}, [[0], [1], [2]], torch.device("cpu"), 3.0)
        return list(empty_cache_after)

    # Default SFTModelOptions() must not call empty_cache() even when packing is enabled.
    assert _run_case(use_packing=True, empty_cache_enabled=False) == []
    # Opt-in flag must stay silent when packing is disabled.
    assert _run_case(use_packing=False, empty_cache_enabled=True) == []
    # Opt-in flag with packing calls empty_cache() only between non-final microbatches (after mb 0 and mb 1).
    assert _run_case(use_packing=True, empty_cache_enabled=True) == [1, 2]
