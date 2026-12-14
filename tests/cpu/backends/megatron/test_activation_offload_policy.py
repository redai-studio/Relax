# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import activation_offload as offload


def test_activation_offload_budget_declines_new_buffer_without_allocation():
    pool = offload._Pool(0)
    assert pool.take(4096) is None
    assert pool.reserved == 0


def test_activation_offload_version_witness_detects_write_after_original_view_dies():
    import torch

    from relax.backends.megatron.activation_offload import _version_witness

    base = torch.ones(32)
    view = base.view(-1)
    witness = _version_witness(view)
    assert witness.untyped_storage().nbytes() == 0
    initial = base._version
    del view
    base.add_(2)
    assert witness._version == base._version > initial


def test_activation_offload_saves_dynamic_shapes_under_dynamo():
    saves = offload._LayerSaves(SimpleNamespace(device=torch.device("cpu")), torch.nn.Module(), 4)

    @torch.compile(backend="eager", dynamic=True)
    def pack(value):
        return saves.pack(value)

    for length in (17, 29):
        x = torch.arange(length, dtype=torch.float32, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, saves.unpack):
            loss = x.square().sum()
        loss.backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())


@pytest.mark.parametrize(
    "modules",
    [
        ("qsa",),
        ("qsa", "gdn"),
        ("gdn",),
        ("CostlyAttention",),
        ("layer",),
    ],
)
def test_selective_offload_splits_mixed_checkpoints_and_leaves_mtp_native(monkeypatch, modules):
    from copy import deepcopy

    from torch.utils.checkpoint import checkpoint

    tp = pytest.importorskip("megatron.core.tensor_parallel")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_layer import TransformerLayer

    # CPU checkpoint uses real reentrant autograd; the CUDA runtime is the only
    # simulated device boundary. GPU DMA has a separate stream/gradient test.
    monkeypatch.setattr(tp, "checkpoint", lambda fn, distribute, *xs: checkpoint(fn, *xs, use_reentrant=True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(offload, "_Runtime", lambda *args: SimpleNamespace(device=torch.device("cpu")))

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25))
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return torch.sin(x * self.weight)

    class QwenSparseSelfAttention(Attention):
        pass

    class GatedDeltaNet(Attention):
        pass

    class CostlyAttention(Attention):
        pass

    native = modules in (("CostlyAttention",), ("layer",))

    # Retain the installed TransformerLayer checkpoint dispatcher across Core
    # versions. Supply a small differentiable MLP for this synthetic decoder.
    def mlp_with_residual(layer, hidden, *args, **kwargs):
        return hidden + layer.mlp(hidden)

    monkeypatch.setattr(TransformerLayer, "_relax_native_forward_mlp", mlp_with_residual)

    class Layer(TransformerLayer):
        __call__ = torch.nn.Module.__call__

        def __init__(self, i):
            torch.nn.Module.__init__(self)
            self.is_moe_layer = False
            self.layer_number = i
            if native:
                self.self_attention = CostlyAttention() if i == 3 else Attention()
            else:
                self.self_attention = QwenSparseSelfAttention() if i % 4 == 0 else GatedDeltaNet()
            self.mlp = Attention()
            self.config = SimpleNamespace(distribute_saved_activations=False)

        def forward(self, hidden_states, **kwargs):
            h = hidden_states + self.self_attention(hidden_states)
            return self._forward_mlp(h), None

    class Decoder(TransformerBlock if native else Qwen3VLTransformerBlock):
        __call__ = torch.nn.Module.__call__

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.layers = torch.nn.ModuleList(Layer(i) for i in range(1, 9))
            self.num_layers_per_pipeline_rank = len(self.layers)
            self.config = SimpleNamespace(
                bf16=True,
                fp8=False,
                fp4=False,
                pipeline_model_parallel_size=1,
                recompute_granularity="full",
                recompute_method="uniform",
                recompute_num_layers=2,
                distribute_saved_activations=False,
            )
            self.pg_collection = SimpleNamespace(tp=None)
            self.config.enable_mhc_connections = False
            self.pre_process = False

        def _get_layer(self, i):
            return self.layers[i]

        def reference_forward(self, x):
            for layer in self.layers:
                x, _ = layer(x)
            return x

        def forward(self, x):
            if native:
                return self._checkpointed_forward(x, None, None, None, None, None, None, False)
            return self._checkpointed_forward(x, None, None, None, None, None, None, None, False)

    model = torch.nn.Module()
    if native:
        backbone = model
    else:
        backbone = model.language_model = torch.nn.Module()
    dec = backbone.decoder = Decoder()
    mtp = backbone.mtp = Attention()
    reference = deepcopy(model)
    # Observe the autograd trigger without replacing the offload policy or hooks.
    calls = []
    prefetch = offload._LayerSaves.prefetch

    def observe_prefetch(saves, grad):
        calls.append(saves.number)
        return prefetch(saves, grad)

    monkeypatch.setattr(offload._LayerSaves, "prefetch", observe_prefetch)
    offload.install(model, 1, modules=modules)
    x = torch.tensor([0.2, -0.6], requires_grad=True)
    z = x.detach().clone().requires_grad_()
    y = dec(x)
    y = y + checkpoint(mtp, y, use_reentrant=True)
    ref_backbone = getattr(reference, "language_model", reference)
    ref = ref_backbone.decoder.reference_forward(z)
    ref = ref + ref_backbone.mtp(ref)
    torch.testing.assert_close(y, ref)
    y.sum().backward()
    ref.sum().backward()
    torch.testing.assert_close(x.grad, z.grad)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    selected = [i for i in range(1, 9) if ("qsa" if i in (4, 8) else "gdn") in modules]
    if native:
        selected = list(range(1, 9)) if modules == ("layer",) else [3]
    assert [layer.self_attention.calls for layer in dec.layers] == [1 if i in selected else 2 for i in range(1, 9)]
    assert all(layer.mlp.calls == (1 if modules == ("layer",) else 2) for layer in dec.layers)
    assert mtp.calls == 2
    assert calls == list(reversed(selected))
