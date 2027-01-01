# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from relax.backends.megatron import adaptive_offload_runtime as runtime
from relax.backends.megatron import adaptive_offload_submodules as submodules
from relax.backends.megatron.adaptive_offload_ops import OperatorReplay, offload
from relax.backends.megatron.adaptive_offload_runtime import AdaptiveOffloadRuntime


@pytest.fixture(autouse=True)
def adapters(monkeypatch):
    monkeypatch.setattr(submodules, "_replay_adapters", {})
    monkeypatch.setattr(submodules, "_adapters", {})


def setup(layers, budget=4096, width=1):
    host = torch.empty(8192, dtype=torch.uint8)
    manager = SimpleNamespace(
        pool=host,
        stats=Counter(),
        device=torch.device("cpu"),
        is_discarded=lambda t: False,
        persistent={p.untyped_storage()._cdata for layer in layers for p in layer.parameters()},
    )
    return AdaptiveOffloadRuntime(manager, layers, budget, width=width, native_mok=True)


@pytest.mark.parametrize(("mode", "expected_calls"), [("cpu", 1), ("resident", 1), ("recompute", 2)])
def test_operator_replay_registration_skips_only_the_forward_kernel(mode, expected_calls):
    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, gemm):
            ctx.save_for_backward(x, weight)
            return gemm(x, weight)

        @staticmethod
        def backward(ctx, grad):
            x, weight = ctx.saved_tensors
            return grad @ weight.T, x.T @ grad, None

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 64).reshape(8, 8))
            self.calls = 0

        def gemm(self, x, weight):
            self.calls += 1
            return torch.mm(x, weight)

        def forward(self, x):
            # The tanh gradient also checks that replay used this microbatch's output.
            return Projection.apply(x, self.weight, self.gemm).tanh()

    def adapt(layer: Layer, ops: OperatorReplay) -> bool:
        with offload(mode):
            ops.bind(layer, "gemm", ops.wrap("projection", layer.gemm))
        return True

    submodules.register_offload_adapter(Layer, adapt, replay=True)
    layer = Layer()
    runtime = setup([layer])
    generator = torch.Generator().manual_seed(17)
    for _ in range(2):
        layer.calls = 0
        layer.weight.grad = None
        x = torch.randn(8, 8, generator=generator, requires_grad=True)
        upstream = torch.randn(8, 8, generator=generator)
        expected = (x @ layer.weight).tanh()
        dx, dw = torch.autograd.grad(expected, (x, layer.weight), upstream)
        actual = runtime.checkpoint(0, layer, (x,), lambda: checkpoint(layer, x, use_reentrant=True))
        actual.backward(upstream)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(x.grad, dx)
        torch.testing.assert_close(layer.weight.grad, dw)
        assert layer.calls == expected_calls
    n = 512 if mode == "cpu" else 0
    assert runtime.manager.stats["d2h_bytes"] == runtime.manager.stats["h2d_bytes"] == n


@pytest.mark.parametrize("legacy", [False, True])
def test_submodule_preserves_fused_grad_parameter(monkeypatch, legacy):
    from relax.backends.megatron.adaptive_offload_submodules import _saved_hooks

    v1 = SimpleNamespace(CPUOffloadEnabled=False)
    te = SimpleNamespace(NVTE_CPU_OFFLOAD_V1=legacy, v1_code_path=v1, OFFLOAD_SYNCHRONIZER=None)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.cpu_offload", te)

    def enabled():
        return v1.CPUOffloadEnabled if legacy else te.OFFLOAD_SYNCHRONIZER is not None

    class Fused(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weight):
            ctx.save_for_backward(weight)
            ctx.original = weight if enabled() else None
            return weight.clone()

        @staticmethod
        def backward(ctx, grad):
            weight = ctx.original if ctx.original is not None else ctx.saved_tensors[0]
            weight.grad_added_to_main_grad = True
            return grad

    p = torch.nn.Parameter(torch.ones(1))
    p.grad_added_to_main_grad = False
    with _saved_hooks(lambda t: t, lambda t: t):
        y = Fused.apply(p)
    assert not enabled()
    y.sum().backward()
    assert p.grad_added_to_main_grad and torch.equal(p.grad, torch.ones_like(p))
    with pytest.raises(ValueError, match="interrupted"), _saved_hooks(lambda t: t, lambda t: t):
        raise ValueError("interrupted")
    assert not enabled()


class _SplitDecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(8, 8))
        self.calls = Counter()

    def _forward_attention(self, hidden_states, *, rotary):
        self.calls["self_attention"] += 1
        x = hidden_states @ self.weight
        # Non-contiguous saved view and repeated access to the same storage.
        return (x.T.sin() + x.T.cos()).T + rotary[0], None

    def _forward_mlp(self, x):
        self.calls["mlp"] += 1
        return (x @ self.weight).tanh()

    def forward(self, x, pos):
        x, context = self._forward_attention(hidden_states=x, rotary=(pos,))
        return self._forward_mlp(x), context


def test_invalid_adapter_does_not_leave_half_wrapped_layer():

    def bad(module, forward, wrap):
        wrap("part", forward)
        return wrap("part", forward)

    submodules.register_offload_adapter(torch.nn.SiLU, bad)
    layer = torch.nn.Sequential()
    layer.add_module("self_attention", torch.nn.Tanh())
    layer.add_module("mlp", torch.nn.SiLU())
    with pytest.raises(ValueError, match="Duplicate offload candidate"):
        setup([layer])
    assert "forward" not in vars(layer.self_attention) and "forward" not in vars(layer.mlp)


def test_install_enables_saved_tensors_and_metadata_only_in_adaptive_scope(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    from relax.backends.megatron import (
        checkpoint_offload_plan,
        checkpoint_saved_tensors,
    )

    seen = []

    class Probe(torch.nn.SiLU):
        def forward(self, x):
            seen.append(runtime.use_sm_metadata.get())
            return super().forward(x)

    layer = torch.nn.Sequential()
    layer.add_module("mlp", Probe())
    block = torch.nn.Sequential(layer)
    block.layers = [layer]
    block.config = SimpleNamespace(
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        pipeline_model_parallel_size=1,
        bf16=True,
        fp8=False,
        fp4=False,
        distribute_saved_activations=False,
        cpu_offloading=False,
    )
    args = SimpleNamespace(adaptive_activation_offload=True, activation_gpu_pool_gib=10, checkpoint_offload_mib=1024)
    manager = setup([torch.nn.Identity()]).manager
    refreshed = []
    manager.refresh = refreshed.append
    monkeypatch.setattr(checkpoint_offload_plan, "_decoder", lambda chunk: chunk)
    monkeypatch.setattr(checkpoint_saved_tensors, "CheckpointActivationOffload", lambda *a, **kw: manager)
    checkpoint_offload_plan.install(args, 0, 0, [block], None, None)
    plan = block._relax_checkpoint_saved_tensors
    checkpoint_offload_plan.install(args, 1, 0, [block], None, None)
    x = torch.randn(64, requires_grad=True)
    y, _ = plan.checkpoint(block, 0, layer, (x,), None, lambda: checkpoint(layer, x, use_reentrant=True))
    y.sum().backward()
    assert not plan.runtime.plan and not manager.stats
    assert refreshed == [block] and seen == [True, True]
    assert not runtime.use_sm_metadata.get()


@pytest.mark.parametrize("flag", ["_relax_moe_reuse", "_relax_retain_activations"])
def test_existing_megatron_replay_keeps_its_native_forward(flag):
    layer = torch.nn.Sequential()
    layer.add_module("mlp", torch.nn.SiLU())
    layer.config = SimpleNamespace(**{flag: True})
    s = setup([layer])
    assert not s.plan and "forward" not in vars(layer.mlp)
    x = torch.randn(4)
    calls = []
    out = s.checkpoint(0, layer, (x,), lambda: calls.append(True) or layer(x))
    assert calls == [True]
    torch.testing.assert_close(out, torch.nn.functional.silu(x))


def test_scopes_restore_even_on_error():
    ops = OperatorReplay(SimpleNamespace(width=1), 1)
    with offload("resident"):
        with pytest.raises(ValueError, match="Unknown offload"), offload("invalid"):
            pass
        with offload("cpu"):
            ops.declare("inner")
        ops.declare("outer")
    ops.declare("default")
    assert [s.mode for s in ops.outputs.values()] == ["cpu", "resident", "recompute"]


@pytest.mark.parametrize("mode", ["resident", "cpu"])
def test_direct_transfer_checks_storage_lifetime_and_mutations(mode):
    layer = torch.nn.Sequential()
    layer.add_module("mlp", torch.nn.SiLU())
    with offload(mode):
        s = setup([layer])
    key = 1, "mlp"
    x = torch.randn(64)
    s.start_micro()
    s.finish(key, False, (x,))
    (y,) = s.read(key)
    torch.testing.assert_close(y, x)
    assert (y.data_ptr() == x.data_ptr()) == (mode == "resident")
    s.start_micro()
    s.finish(key, False, (x,))
    x.add_(1)
    with pytest.raises(RuntimeError, match="modified in-place"):
        s.read(key)


def test_saved_views_repeated_unpacks_and_prefetch_budget():
    layers = [_SplitDecoderLayer(), _SplitDecoderLayer()]
    x, pos = (torch.randn(8, 8, requires_grad=True) for _ in range(2))
    params = (x, pos, *(layer.weight for layer in layers))
    expected = layers[1](layers[0](x, pos)[0], pos)[0]
    grads = torch.autograd.grad(expected.sum(), params)
    with offload("cpu"):
        s = setup(layers, budget=1024)
    result = x
    for i, layer in enumerate(layers):
        result, _ = s.checkpoint(i, layer, (result, pos), lambda: pytest.fail("unexpected native checkpoint"))
    assert not s.loaded
    s.prefetch(1)
    assert s.ahead == 1024 and set(s.loaded) == {(2, "self_attention"), (2, "mlp")}
    result.sum().backward()
    torch.testing.assert_close(result, expected)
    for t, grad in zip(params, grads, strict=True):
        torch.testing.assert_close(t.grad, grad)
    assert s.ahead == 0 and not s.loaded and not s.host
    assert s.manager.stats["d2h_bytes"] == s.manager.stats["h2d_bytes"] == 2048


def test_mixed_boundaries_preserve_recompute_and_metadata(monkeypatch):
    from megatron.core.tensor_parallel import random as tp_random

    monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
    monkeypatch.setattr(tp_random, "_set_all_rng_states", torch.set_rng_state)
    layer = _SplitDecoderLayer()
    x, pos = (torch.randn(8, 8, requires_grad=True) for _ in range(2))
    params = (x, pos, layer.weight)
    expected = layer(x, pos)[0]
    grads = torch.autograd.grad(expected.sum(), params)
    layer.calls.clear()
    # The synthetic layer uses Megatron's two _forward_* methods directly.
    layer.self_attention = torch.nn.Identity()
    layer.mlp = torch.nn.SiLU()

    def bind(module, original, wrap):
        with offload("cpu"):
            return wrap("attention", original)

    submodules.register_offload_adapter(torch.nn.Identity, bind)
    s = setup([layer])
    result, _ = s.checkpoint(0, layer, (x, pos), lambda: pytest.fail("unexpected native checkpoint"))
    result.sum().backward()
    assert layer.calls == {"self_attention": 1, "mlp": 2}
    torch.testing.assert_close(result, expected)
    for t, grad in zip(params, grads, strict=True):
        torch.testing.assert_close(t.grad, grad)


def test_prefetch_lookahead_and_oversized_demand_load():
    layers = [torch.nn.Sequential() for _ in range(3)]
    for layer in layers:
        layer.add_module("mlp", torch.nn.SiLU())
    with offload("cpu"):
        s = setup(layers, budget=128)
    s.start_micro()
    values = [torch.randn(n) for n in (128, 16, 16)]
    keys = list(s.plan)
    for key, x in zip(keys, values, strict=True):
        s.finish(key, False, (x,))
    s.prefetch(2)
    assert set(s.loaded) == set(keys[1:])
    for key, x in reversed(list(zip(keys, values, strict=True))):
        torch.testing.assert_close(s.read(key)[0], x)
    assert s.manager.stats["h2d_bytes"] == 640 and s.ahead == 0


def test_rank_mismatch_precedes_install(monkeypatch):
    layer = torch.nn.Sequential()
    layer.add_module("mlp", torch.nn.SiLU())
    monkeypatch.setattr(runtime.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runtime, "get_gloo_group", lambda: None)
    monkeypatch.setattr(runtime.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(runtime.dist, "all_gather_object", lambda out, value, group: out.__setitem__(0, value))
    with pytest.raises(RuntimeError, match="across ranks"), offload("cpu"):
        setup([layer])
    assert "forward" not in vars(layer.mlp)


def test_collective_never_silently_falls_back():
    def bind(layer, ops):
        with offload("cpu"):
            ops.declare("scatter", collective=True)
        return True

    submodules.register_offload_adapter(torch.nn.Identity, bind, replay=True)
    s = setup([torch.nn.Identity()])
    s.start_micro()
    key = 1, "scatter"
    with pytest.raises(RuntimeError, match="Missing collective"):
        s.hit(key)
    with pytest.raises(RuntimeError, match="Pinned budget"):
        s.finish(key, False, (torch.randn(4096),))


def test_saved_activations_cannot_cross_microbatches():
    layer = torch.nn.Sequential()
    layer.add_module("mlp", torch.nn.SiLU())
    with offload("cpu"):
        s = setup([layer])

    def forward(value):
        x = torch.full((1,), value, requires_grad=True)
        return s.checkpoint(0, layer, (x,), lambda: pytest.fail("unexpected native checkpoint"))

    old = forward(-1.0)
    forward(2.0)
    with pytest.raises(RuntimeError, match="next microbatch"):
        old.backward()


def test_capture_filters_backend_aliases_and_rechecks_storage():
    from relax.backends.megatron.checkpoint_saved_tensors import _Capture, _unpack

    model = torch.nn.Linear(4, 4)
    capture = _Capture(setup([model]).manager)
    base = torch.randn(8)
    view = base[1::2]
    capture.pack(view)
    base._TE_do_not_offload = True
    weight = capture.pack(model.weight.detach())
    tensor = torch.randn(4)
    ticket = capture.pack(tensor)
    assert capture.pack(tensor.view_as(tensor)) is ticket
    assert capture.candidates() == (ticket,)
    assert _unpack(weight).data_ptr() == model.weight.data_ptr()
    tensor.add_(1)
    with pytest.raises(RuntimeError, match="modified in-place"):
        _unpack(ticket)
