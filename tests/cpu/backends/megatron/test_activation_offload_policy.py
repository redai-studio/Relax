# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import activation_offload as offload
from relax.backends.megatron.activation_policy import Cost, choose
from relax.utils.activation_replay import active_replay, replay_or_run
from relax.utils.activation_transfer import Transfer


def test_activation_plan_shares_both_deadlines_and_prioritizes_savings_per_byte():
    cheap, useful, late, next_group = ((n, "op", 0) for n in range(4))
    costs = {
        cheap: Cost(1, 6, 1, 10, 10),
        useful: Cost(1, 5, 4, 10, 10),
        late: Cost(3, 2, 100, 10, 1),
        next_group: Cost(2, 6, 3, 10, 10),
    }
    # 10 bytes/ms down and 1 up gives each group only 7 usable bytes.
    assert choose(costs, 30, 20, 10, 1) == {useful: 5, next_group: 6}
    # Adjacent groups overlap at prefetch. Host slots are also bounded separately.
    assert choose(costs, 30, 10, 10, 1) == {useful: 5}
    assert choose(costs, 6, 20, 10, 1) == {useful: 5}
    costs[useful].benefit = 0
    assert choose(costs, 6, 20, 10, 1) == {next_group: 6}
    assert not choose(costs, 30, 20, 0, 10)


def test_activation_replay_unfinished_ticket_recomputes_without_waiting():
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    rt = SimpleNamespace(steps=3, stats=Counter())
    group = offload._Group(rt, 0, None)
    group.replaying = True
    ticket = Transfer()
    group.entries[1, "local", 0] = offload._Entry((), torch.empty(4), tickets=[ticket], values=(torch.tensor(9.0),))
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(group.invoke, 1, "local", (), lambda _: (torch.tensor(3.0),), 0)
        try:
            assert result.result(timeout=3)[0] == 3
        finally:
            ticket.cancel()
    assert rt.stats["local/late"] == 1


def test_activation_replay_cannot_bypass_autograd_outside_a_local_function():
    token = active_replay.set(lambda *args: pytest.fail("would discard the VJP"))
    try:
        x = torch.arange(4.0, requires_grad=True)
        (y,) = replay_or_run("square", (), lambda _: (x.square(),))
        y.sum().backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())
    finally:
        active_replay.reset(token)


def test_activation_replay_scope_preserves_native_grouping_and_microbatches(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    tp = SimpleNamespace(checkpoint=lambda fn, x: checkpoint(fn, x, use_reentrant=True))
    offload._install_checkpoint_scope(tp)
    monkeypatch.setattr(offload, "_stamp", object)  # Only isolate device timing.
    rt = SimpleNamespace(steps=0, stats={}, samples=[], downloads=None, uploads=None)
    calls = []

    def layer(x):
        calls.append((offload._group.get(), torch.is_grad_enabled()))
        return x.square()

    def forward(x):
        token = offload._stack.set((rt, []))
        try:
            return tp.checkpoint(layer, tp.checkpoint(layer, x))
        finally:
            offload._stack.reset(token)

    a, b = torch.tensor(2.0, requires_grad=True), torch.tensor(3.0, requires_grad=True)
    x, y = forward(a), forward(b)
    x.backward()
    y.backward()
    assert (a.grad, b.grad) == (32, 108)
    assert len({g for g, grad in calls if not grad}) == 4
    assert [g for g, grad in calls if grad] == [calls[i][0] for i in (1, 0, 3, 2)]
    assert offload._group.get() is None


@pytest.mark.parametrize(
    "modules",
    [
        ("auto",),
        ("qsa",),
        ("qsa", "gdn"),
        ("gdn",),
        ("CostlyAttention",),
        ("layer",),
    ],
)
def test_activation_offload_keeps_mixed_checkpoints_and_mtp_gradients(monkeypatch, modules):
    from copy import deepcopy

    from torch.utils.checkpoint import checkpoint

    tp = pytest.importorskip("megatron.core.tensor_parallel")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_layer import TransformerLayer

    # CPU checkpoint uses real reentrant autograd; the CUDA runtime is the only
    # simulated device boundary. GPU DMA has a separate stream/gradient test.
    monkeypatch.setattr(tp, "checkpoint", lambda fn, distribute, *xs: checkpoint(fn, *xs, use_reentrant=True))
    monkeypatch.setattr(offload, "_stamp", object)
    monkeypatch.setattr(
        offload, "_Runtime", lambda *args: SimpleNamespace(steps=0, stats={}, samples=[], downloads=None, uploads=None)
    )

    seen = []

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25))
            self.calls = 0

        def forward(self, x):
            if active_replay.get() is not None:
                seen.append(self)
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
    if modules in (("layer",), ("auto",)):
        selected = list(range(1, 9))
    elif modules == ("CostlyAttention",):
        selected = [3]
    assert [layer.layer_number for layer in dec.layers if layer.self_attention in seen] == selected
    assert all(layer.self_attention.calls == layer.mlp.calls == 2 for layer in dec.layers)
    assert mtp.calls == 2 and mtp not in seen
