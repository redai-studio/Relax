# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU autograd checks for the installed Bridge/MCore recompute hooks."""

from types import SimpleNamespace
from typing import Any

import pytest


torch = pytest.importorskip("torch")
checkpoint = pytest.importorskip("torch.utils.checkpoint").checkpoint

pytestmark = pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad=True:UserWarning")


@pytest.fixture
def recompute_case() -> SimpleNamespace:
    recompute = pytest.importorskip("megatron.bridge.peft.recompute")
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.utils import make_viewless_tensor

    class CheckpointBlock(torch.nn.Module):
        __call__ = torch.nn.Module.__call__

        def __init__(self, adapter: bool = False, recompute: bool = True):
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(torch.eye(3), requires_grad=False)
            self.layer = torch.nn.Module()
            self.recompute = recompute
            self.seen_requires_grad = None
            if adapter:
                self.add_adapter()

        def add_adapter(self) -> None:
            self.layer.adapter = torch.nn.Sequential(
                torch.nn.Linear(3, 2, bias=False), torch.nn.Linear(2, 3, bias=False)
            )
            for parameter in self.layer.adapter.parameters():
                torch.nn.init.constant_(parameter, 0.2)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.seen_requires_grad = hidden_states.requires_grad
            hidden_states = make_viewless_tensor(hidden_states, requires_grad=True, keep_graph=True)

            def layer(value: torch.Tensor) -> torch.Tensor:
                result = value @ self.weight.T
                if hasattr(self.layer, "adapter"):
                    result = result + self.layer.adapter(value)
                return result

            if self.recompute:
                return checkpoint(layer, hidden_states, use_reentrant=True)
            return layer(hidden_states)

    # Use the real block types with a small checkpointed CPU forward.
    class TransformerBlockProbe(CheckpointBlock, TransformerBlock):
        pass

    class HybridStackProbe(CheckpointBlock, HybridStack):
        pass

    def root(block_type: type = TransformerBlockProbe, vision_adapter: bool = False) -> torch.nn.Module:
        model = torch.nn.Module()
        model.config = SimpleNamespace(recompute_method="uniform")
        model.vision = block_type(adapter=vision_adapter)
        model.language = block_type(adapter=True)
        return model

    return SimpleNamespace(
        root=root,
        block=TransformerBlockProbe,
        hybrid=HybridStackProbe,
        install=recompute.maybe_enable_recompute_inputs_grad,
    )


@pytest.mark.parametrize("kind", ["block", "hybrid"])
def test_frozen_vision_has_no_graph_and_lora_gradients_match_reference(recompute_case: SimpleNamespace, kind: str):
    case = recompute_case
    model = case.root(getattr(case, kind))
    reference = case.root(getattr(case, kind))
    reference.load_state_dict(model.state_dict())
    reference.language.recompute = False
    reference.vision.recompute = False
    case.install(model, set())
    inputs = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    vision_output = model.vision(inputs[:, None])
    assert model.vision.seen_requires_grad is False
    assert not vision_output.requires_grad
    assert vision_output.grad_fn is None
    output = model.language(vision_output)
    expected = reference.language(reference.vision(inputs[:, None]))
    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(output, expected)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad) > 0
            torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad)


@pytest.mark.parametrize("kind", ["block", "hybrid"])
def test_frozen_block_preserves_gradient_to_trainable_upstream(recompute_case: SimpleNamespace, kind: str):
    case = recompute_case
    model = case.root(getattr(case, kind))
    model.vision.recompute = True
    case.install(model, set())
    upstream = torch.nn.Linear(3, 3, bias=False)
    inputs = torch.ones(4, 3)
    model.vision(upstream(inputs)[:, None]).sum().backward()
    assert model.vision.seen_requires_grad is True
    torch.testing.assert_close(upstream.weight.grad, torch.full_like(upstream.weight, 4))
    assert model.vision.weight.grad is None


@pytest.mark.parametrize("timing", ["inject_after", "unfreeze_after", "freeze_after"])
def test_checkpointed_vision_adapter_respects_trainability_changes(recompute_case: SimpleNamespace, timing: str):
    case = recompute_case
    model = case.root(vision_adapter=timing != "inject_after")
    model.vision.recompute = True
    if timing == "unfreeze_after":
        model.vision.layer.adapter.requires_grad_(False)
    registry = case.install(model, set())
    original_wrapper = model.vision.forward
    if timing == "inject_after":
        model.vision.add_adapter()
    elif timing == "unfreeze_after":
        model.vision.layer.adapter.requires_grad_(True)
    elif timing == "freeze_after":
        model.vision.layer.adapter.requires_grad_(False)
    case.install(model, registry)
    assert model.vision.forward is original_wrapper
    output = model.vision(torch.ones(4, 1, 3))
    if timing == "freeze_after":
        assert not output.requires_grad and output.grad_fn is None
        return
    output.sum().backward()
    for parameter in model.vision.layer.adapter.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) > 0


def test_viewless_tensor_preserves_frozen_and_upstream_grad_states():
    core_utils = pytest.importorskip("megatron.core.utils")

    for requires_grad in (False, True):
        inputs = torch.ones(4, 3, requires_grad=requires_grad)
        view = inputs[:, None]
        assert view._base is not None
        output = core_utils.make_viewless_tensor(view, requires_grad=True, keep_graph=True)
        assert output._base is None
        assert output.requires_grad is requires_grad
        if requires_grad:
            output.sum().backward()
            torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))
        else:
            assert output.grad_fn is None


@pytest.mark.parametrize("empty", [False, True])
def test_cp_output_guard_enables_local_backward_without_vision_graph(recompute_case: SimpleNamespace, empty: bool):
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import ensure_requires_grad_for_cp_collective

    case = recompute_case
    model = case.root()
    case.install(model, set())
    output = torch.empty(0, 1, 3) if empty else model.vision(torch.ones(4, 1, 3))
    assert output.grad_fn is None and not output.requires_grad
    ensure_requires_grad_for_cp_collective((output,))
    assert output.requires_grad and output.is_leaf
    backward_calls = []

    class CollectiveProbe(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
            return value.clone()

        @staticmethod
        def backward(ctx: Any, gradient: torch.Tensor) -> torch.Tensor:
            backward_calls.append(gradient.shape)
            return gradient

    # Local autograd reachability only; this does not simulate a distributed all-reduce.
    CollectiveProbe.apply(output).sum().backward()
    assert backward_calls == [output.shape]
    assert model.vision.weight.grad is None
    with torch.no_grad():
        untouched = torch.ones(1)
        ensure_requires_grad_for_cp_collective((untouched,))
        assert not untouched.requires_grad
