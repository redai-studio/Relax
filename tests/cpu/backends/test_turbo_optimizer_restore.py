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
