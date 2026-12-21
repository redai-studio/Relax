# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optimizer binding/state contracts, using real CPU Adam at the backend
boundary."""

import hashlib
from argparse import Namespace

import pytest
import torch


@pytest.fixture
def optimizer_target(tmp_path, monkeypatch):
    from megatron.core.optimizer import optimizer as core

    from relax.hot_tune.sft.megatron.operators.optimizer import RuntimeOptimizerPatch
    from relax.hot_tune.sft.service import SFTControl
    from relax.hot_tune.sft.state import publish_json

    # Isolate the CUDA-only chained backend; do not replace optimizer math or
    # the product's artifact loading, bindings, witness, or rollback machinery.
    monkeypatch.setattr(core, "ChainedOptimizer", torch.optim.AdamW)
    inbox = tmp_path / "artifacts"
    inbox.mkdir()
    target = RuntimeOptimizerPatch(Namespace(), inbox, tmp_path)
    control = SFTControl(tmp_path, mode="benchmark", inbox=inbox)
    publish_json(tmp_path / "call-sites.json", {target.call_site: {"abi": target.abi}})

    def prepare(source):
        digest = hashlib.sha256(source.encode()).hexdigest()
        (inbox / f"{digest}.py").write_text(source)
        manifest = control.register_artifact({"call_site": target.call_site, "abi": target.abi, "sha256": digest})
        return target.prepare({"artifact_id": manifest["id"]})

    return prepare


def test_optimizer_patch_real_updates_lazy_state_and_scoped_rollback(optimizer_target):
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    reference = torch.nn.Parameter(parameter.detach().clone())
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    reference_optimizer = torch.optim.AdamW([reference], lr=0.02)
    native = torch.optim.AdamW.step
    update = optimizer_target(
        "def step(original, optimizer, args, kwargs):\n"
        "    group = optimizer.param_groups[0]\n"
        "    previous = group['lr']\n"
        "    group['lr'] = 2 * previous\n"
        "    try:\n"
        "        return original(*args, **kwargs)\n"
        "    finally:\n"
        "        group['lr'] = previous\n"
    )
    update.commit()
    try:
        # No call means no CPU policy/context runs (e.g. a skipped update).
        assert not update.witness()["executed"]
        for gradient in ([0.5, -0.25], [-0.1, 0.75]):
            parameter.grad = torch.tensor(gradient)
            reference.grad = parameter.grad.clone()
            optimizer.step()
            native(reference_optimizer)
            torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
            for name in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    optimizer.state[parameter][name], reference_optimizer.state[reference][name], rtol=0, atol=0
                )
            assert optimizer.param_groups[0]["lr"] == 0.01
            witness = update.witness()
            assert witness["executed"] and witness["optimizer_storage_reused"]
            assert not update.witness()["executed"]
    finally:
        update.rollback()
    assert torch.optim.AdamW.step is native
    reference_optimizer.param_groups[0]["lr"] = 0.01
    optimizer.step()
    native(reference_optimizer)
    torch.testing.assert_close(parameter, reference, rtol=0, atol=0)


def test_optimizer_patch_rejects_replaced_resident_moment(optimizer_target):
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    update = optimizer_target(
        "def step(original, optimizer, args, kwargs):\n"
        "    result = original(*args, **kwargs)\n"
        "    for state in optimizer.state.values():\n"
        "        state['exp_avg'] = state['exp_avg'].clone()\n"
        "    return result\n"
    )
    update.commit()
    try:
        optimizer.step()
        witness = update.witness()
        assert not witness["optimizer_storage_reused"]
        assert not witness["executed"]
    finally:
        update.rollback()


def test_optimizer_storage_traverses_real_multi_child_chain():
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    from relax.hot_tune.sft.megatron.operators.optimizer import _storage

    parameters = [torch.nn.Parameter(torch.tensor([value])) for value in (1.0, 2.0)]
    children = [torch.optim.AdamW([parameter]) for parameter in parameters]
    for parameter, child in zip(parameters, children, strict=True):
        child.config = None
        parameter.grad = torch.ones_like(parameter)
        child.step()
    chain = ChainedOptimizer(children)
    params, states = _storage(chain)
    assert set(params) == {(id(parameter), parameter.data_ptr()) for parameter in parameters}
    expected = {
        (id(child.state[parameter][name]), child.state[parameter][name].data_ptr())
        for child, parameter in zip(children, parameters, strict=True)
        for name in ("step", "exp_avg", "exp_avg_sq")
    }
    assert set(states) == expected
