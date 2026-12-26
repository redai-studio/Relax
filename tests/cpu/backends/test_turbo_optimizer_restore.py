import pytest
import torch
import torch.distributed.checkpoint as dcp

from relax.backends.fsdp_turbo import checkpoint


@pytest.mark.parametrize("state", ["empty", "trainable", "all"])
def test_restore_full_adamw_group_into_trainable_parameters(tmp_path, monkeypatch, state):
    monkeypatch.setattr(checkpoint, "get_gloo_group", lambda: None)
    model = torch.nn.Linear(3, 2)
    model.weight.requires_grad_(False)
    old = torch.optim.AdamW(model.parameters(), lr=0.01)
    if state != "empty":
        if state == "all":
            model.weight.grad = torch.ones_like(model.weight)
        model.bias.grad = torch.full_like(model.bias, 2.0)
        old.step()
        old.zero_grad()
    dcp.save({"app": checkpoint._AppState(model, old)}, checkpoint_id=tmp_path)

    new = torch.optim.AdamW([model.bias], lr=0.03)
    checkpoint._load_dcp(str(tmp_path), model, new)

    assert new.param_groups[0]["params"] == [model.bias]
    assert new.param_groups[0]["lr"] == 0.01
    assert model.weight not in new.state
    if state == "empty":
        assert not new.state
    else:
        torch.testing.assert_close(new.state[model.bias], old.state[model.bias])


def test_empty_full_group_preserves_preallocated_optimizer_buffers():
    model = torch.nn.Linear(3, 2)
    model.weight.requires_grad_(False)
    old = torch.optim.AdamW(model.parameters(), lr=0.01)
    new = torch.optim.AdamW([model.bias], lr=0.03)
    buffer = new.state[model.bias]["exp_avg"] = torch.zeros_like(model.bias)

    checkpoint._AppState(model, new).load_state_dict(checkpoint._AppState(model, old).state_dict())

    assert new.state[model.bias]["exp_avg"] is buffer
    assert new.param_groups[0]["lr"] == 0.01


def test_empty_state_does_not_hide_missing_trainable_parameters():
    model = torch.nn.Linear(3, 2)
    old = torch.optim.AdamW(model.parameters())
    new = torch.optim.AdamW([model.bias])
    with pytest.raises(ValueError, match="parameter group"):
        checkpoint._AppState(model, new).load_state_dict(checkpoint._AppState(model, old).state_dict())


@pytest.mark.parametrize("step", [torch.tensor(11), torch.tensor([11.0]), 11])
def test_local_swap_dcp_restores_moments_without_replacing_buffers(tmp_path, monkeypatch, step):
    monkeypatch.setattr(checkpoint, "get_gloo_group", lambda: None)
    model = torch.nn.Linear(3, 2, bias=False)
    param = model.weight

    def make_optimizer(lr: float):
        opt = torch.optim.AdamW([param], lr=lr)
        opt._backend = None
        opt.param_to_cpu_states_map = {param: {"exp_avg": torch.zeros_like(param), "exp_avg_sq": None}}
        opt.state[param]["exp_avg"] = torch.empty_like(param)
        opt.state[param]["exp_avg"].untyped_storage().resize_(0)
        opt.state[param]["exp_avg_sq"] = torch.zeros_like(param)
        return opt

    old = make_optimizer(lr=0.02)
    old.param_groups[0]["step"] = step
    old.param_to_cpu_states_map[param]["exp_avg"].fill_(3)
    old.state[param]["exp_avg_sq"].fill_(7)
    released = old.state[param]["exp_avg"]
    dcp.save({"app": checkpoint._AppState(model, old, 10)}, checkpoint_id=tmp_path)
    assert old.state[param]["exp_avg"] is released
    new = make_optimizer(lr=0.05)
    host = new.param_to_cpu_states_map[param]["exp_avg"]
    resident = new.state[param]["exp_avg_sq"]
    assert checkpoint._load_dcp(str(tmp_path), model, new) == 11
    assert new.param_groups[0]["lr"] == 0.02
    restored = new.param_groups[0]["step"]
    assert type(restored) is type(step)
    torch.testing.assert_close(restored, step)
    assert new.state[param]["exp_avg"].untyped_storage().nbytes() == 0
    assert new.state[param]["exp_avg_sq"] is resident
    torch.testing.assert_close(host, torch.full_like(param, 3))
    torch.testing.assert_close(resident, torch.full_like(param, 7))


@pytest.mark.parametrize(("saved", "current"), [(1, 2), (2, 1)])
def test_local_swap_rejects_group_count_mismatch_before_loading(tmp_path, monkeypatch, saved, current):
    monkeypatch.setattr(checkpoint, "get_gloo_group", lambda: None)
    model = torch.nn.Linear(3, 2)

    def make_optimizer(count):
        groups = [{"params": [p]} for p in model.parameters()] if count == 2 else model.parameters()
        opt = torch.optim.AdamW(groups)
        opt._backend = None
        opt.param_to_cpu_states_map = {}
        for param in model.parameters():
            opt.state[param]["exp_avg"] = torch.zeros_like(param)
        return opt

    dcp.save({"app": checkpoint._AppState(model, make_optimizer(saved))}, checkpoint_id=tmp_path)
    with torch.no_grad():
        model.weight.fill_(42)
    with pytest.raises(ValueError, match="parameter group count"):
        checkpoint._load_dcp(str(tmp_path), model, make_optimizer(current))
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, 42))


def test_swap_checkpoint_preserves_uneven_dtensor_spec_and_host_storage():
    from unittest.mock import Mock

    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

    # Model the shorter shard of a five-row tensor split across two ranks.
    mesh = Mock(spec=DeviceMesh, ndim=1, device_type="cpu")
    mesh.size.return_value = 2
    spec = DTensorSpec(mesh, (Shard(0),), tensor_meta=TensorMeta(torch.Size((5, 2)), (2, 1), torch.float32))
    param = torch.nn.Parameter(torch.zeros(2, 2))
    opt = torch.optim.AdamW([param])
    original = DTensor(torch.zeros_like(param), spec, requires_grad=False)
    opt.state[param]["exp_avg"] = original
    host = torch.zeros_like(param)
    opt.param_to_cpu_states_map = {param: {"exp_avg": host}}
    with checkpoint._checkpoint_swap_states(opt):
        wrapped = opt.state[param]["exp_avg"]
        assert isinstance(wrapped, DTensor)
        assert wrapped._spec is original._spec
        assert wrapped.shape == (5, 2)
        wrapped.to_local().fill_(3)
    assert opt.state[param]["exp_avg"] is original
    torch.testing.assert_close(host, torch.full_like(host, 3))
