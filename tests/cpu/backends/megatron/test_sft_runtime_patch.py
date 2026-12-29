# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import hashlib
from argparse import Namespace

import pytest
import torch


@pytest.mark.parametrize(
    ("settings", "removed_key"),
    [
        ({"sft_operator_updates": {"manifest": "operators.json"}}, "sft_operator_updates"),
        ({"sft_fixed_artifact": {"sha256": "unused"}}, "sft_fixed_artifact"),
        ({"sft_updates": {"directory": "updates", "initial_runtime_artifacts": []}}, "initial_runtime_artifacts"),
    ],
)
def test_sft_control_rejects_retired_operator_configuration(tmp_path, settings, removed_key):
    from relax.hot_tune.megatron.state import control_directory

    with pytest.raises(ValueError, match=removed_key):
        control_directory(Namespace(custom_config_path=str(tmp_path / "job.yaml"), **settings))


@pytest.mark.parametrize("cp_size", [2, 8])
def test_method_patch_session_accepts_fixed_cp_without_enabling_cp_ce(tmp_path, cp_size):
    import torch.distributed as dist

    from relax.hot_tune.megatron.session import SFTUpdateSession

    (tmp_path / "artifacts").mkdir()
    args = Namespace(
        custom_config_path=str(tmp_path / "job.yaml"),
        loss_type="sft",
        offload_train=False,
        use_dynamic_batch_size=False,
        max_tokens_per_gpu=128,
        sft_packing_strategy="balanced",
        context_parallel_size=cp_size,
        pipeline_model_parallel_size=1,
        bf16=True,
        reset_optimizer_states=False,
        overlap_param_gather=False,
        calculate_per_token_loss=True,
        use_routing_replay=False,
        custom_megatron_before_train_step_hook_path=None,
        rollout_temperature=1.0,
        enable_mtp_training=False,
        sft_updates={
            "directory": "updates",
            "trusted_artifact_inbox": "artifacts",
            "runtime_ce": False,
            "runtime_optimizer": True,
            "runtime_method_patches": [
                {
                    "call_site": "test.linear",
                    "abi": "linear-v1",
                    "module_type": "torch.nn.Linear",
                    "method": "forward",
                    "entry_point": "forward",
                }
            ],
        },
    )
    layer = torch.nn.Linear(1, 1, bias=False)
    from relax.hot_tune.mode import configure_hot_tune

    args.hot_tune = {"mode": "benchmark", "operator_roles": ["actor"]}
    configure_hot_tune(args)
    activation = torch.nn.SiLU()
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        session = SFTUpdateSession.from_args(args, [layer, activation], dist.group.WORLD)
        assert session.targets["test.linear"].modules == (layer,)
        # Discovery must preserve explicit bindings and expose the other live types.
        discovered = [target for name, target in session.targets.items() if name.startswith("method.")]
        assert [target.modules for target in discovered] == [(activation,)]
        assert "sft.chunked_ce" not in session.targets
        assert "sft.optimizer" in session.targets
        session.close()
        args.sft_updates["runtime_ce"] = True
        args.sft_updates["directory"] = "invalid-ce"
        with pytest.raises(ValueError, match="fixed supported parallel groups"):
            SFTUpdateSession.from_args(args, [layer], dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("use_gdn_preset", [False, True])
def test_method_patch_uses_native_forward_and_restores_previous_binding(tmp_path, monkeypatch, use_gdn_preset):
    vendor = pytest.importorskip("megatron.core.ssm.gated_delta_net")
    from relax.hot_tune.megatron.operators.bindings import RuntimeMethodPatch
    from relax.hot_tune.megatron.operators.gdn import gdn_cp_patch
    from relax.hot_tune.sft.service import SFTControl

    class Layer(torch.nn.Linear):
        config = Namespace(linear_cp_mode="chunkwise")

    # Use a CPU layer to exercise the real artifact and binding lifecycle.
    monkeypatch.setattr(vendor, "GatedDeltaNet", Layer)
    layer = Layer(1, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(2)

    inbox = tmp_path / "artifacts"
    inbox.mkdir()
    control = SFTControl(tmp_path, mode="benchmark", inbox=inbox)
    if use_gdn_preset:
        target = gdn_cp_patch(Namespace(context_parallel_size=2), inbox, tmp_path, [layer])
    else:
        target = RuntimeMethodPatch.from_config(
            Namespace(),
            inbox,
            tmp_path,
            [layer],
            {
                "call_site": "test.linear",
                "abi": "test-forward-v1",
                "module_type": "torch.nn.Linear",
                "method": "forward",
                "entry_point": "gdn_forward",
            },
        )
    from relax.hot_tune.state import publish_json

    publish_json(tmp_path / "call-sites.json", {target.call_site: {"abi": target.abi}})

    def prepare(multiplier):
        source = (
            f"def gdn_forward(original, layer, args, kwargs):\n    return {multiplier} * original(*args, **kwargs)\n"
        )
        digest = hashlib.sha256(source.encode()).hexdigest()
        (inbox / f"{digest}.py").write_text(source)
        manifest = control.register_artifact({"call_site": target.call_site, "abi": target.abi, "sha256": digest})
        return target.prepare({"artifact_id": manifest["id"]})

    x = torch.ones((1, 1), requires_grad=True)
    first = prepare(3)
    first.commit()
    assert layer(x).item() == 6
    second = prepare(5)
    second.commit()
    output = layer(x)
    assert output.item() == 10
    assert torch.autograd.grad(output, x)[0].item() == 10
    assert second.witness()["parameter_storage_reused"]
    second.rollback()
    assert layer(x).item() == 6
    first.rollback()
    assert layer(x).item() == 2
    assert "forward" not in vars(layer)


def test_chunked_ce_uses_shared_binding_and_restores_initial_implementation(tmp_path):
    from relax.hot_tune.megatron.operators.ce import RuntimeCrossEntropy
    from relax.hot_tune.sft.service import SFTControl
    from relax.hot_tune.state import publish_json

    inbox = tmp_path / "artifacts"
    inbox.mkdir()

    def original(logits, targets, tp_group):
        return logits[..., 0]

    head = torch.nn.Linear(1, 1)
    head._sft_runtime_ce = original
    target = RuntimeCrossEntropy(Namespace(), inbox, tmp_path, [Namespace(output_layer=head)])
    control = SFTControl(tmp_path, mode="benchmark", inbox=inbox)
    publish_json(tmp_path / "call-sites.json", {target.call_site: {"abi": target.abi}})
    source = b"def cross_entropy(logits, targets, tp_group):\n    return logits[..., 0].square()\n"
    digest = hashlib.sha256(source).hexdigest()
    (inbox / f"{digest}.py").write_bytes(source)
    manifest = control.register_artifact({"call_site": target.call_site, "abi": target.abi, "sha256": digest})
    patch = target.prepare({"artifact_id": manifest["id"]})
    assert head._sft_runtime_ce is original
    patch.commit()
    logits = torch.tensor([[3.0]], requires_grad=True)
    result = head._sft_runtime_ce(logits, None, None)
    assert result.item() == 9
    assert torch.autograd.grad(result, logits)[0].item() == 6
    assert patch.witness()["executed"]
    assert not patch.witness()["executed"]
    patch.rollback()
    assert head._sft_runtime_ce is original
    assert not patch.witness()["executed"]


def test_region_binding_preserves_chunk_metadata_and_custom_execution_evidence():
    from relax.hot_tune.megatron.operators.bindings import prepare_bindings

    def previous(tensor):
        return tensor

    def compiled(tensor):
        return tensor * 2

    compiled._relax_chunk_rows = 4096
    owner = Namespace(kernel=previous)
    executions = {"forward": 1, "backward": 0}
    patch = prepare_bindings(
        "compiled",
        [(owner, "kernel", compiled)],
        evidence=lambda: {"executed": executions["backward"] > 0, **executions},
    )
    patch.commit()
    assert owner.kernel is compiled and owner.kernel._relax_chunk_rows == 4096
    assert not patch.witness()["executed"]
    executions["backward"] += 1
    assert patch.witness()["executed"]
    patch.rollback()
    assert owner.kernel is previous


@pytest.mark.parametrize("interrupt", [None, "state", "apply_receipt", "read_apply"])
def test_measure_only_reports_resident_cutover_and_rolls_back(tmp_path, monkeypatch, interrupt):
    import torch.distributed as dist

    from relax.hot_tune.megatron.operators.ce import RuntimeCrossEntropy
    from relax.hot_tune.megatron.session import SFTUpdateSession
    from relax.hot_tune.megatron.trial_step import MeasuredStep
    from relax.hot_tune.sft.service import SFTControl
    from relax.hot_tune.state import publish_json

    inbox = tmp_path / "artifacts"
    inbox.mkdir()
    control = tmp_path / "updates"
    source = b"def cross_entropy(logits, targets, tp_group):\n    return logits.square()\n"
    digest = hashlib.sha256(source).hexdigest()
    (inbox / f"{digest}.py").write_bytes(source)
    head = torch.nn.Linear(1, 1)
    target = RuntimeCrossEntropy(Namespace(), inbox, control, [Namespace(output_layer=head)])
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        session = SFTUpdateSession(control, dist.group.WORLD, {target.call_site: target}, 1)
        session.measure_trials = True
        for step in range(2, 5):
            session.after_step(
                MeasuredStep(elapsed=1.0, optimizer_updated=True, loss=1.0, grad_norm=1.0), step=step, local_tokens=100
            )
        publish_json(control / "call-sites.json", {target.call_site: {"abi": target.abi}})
        api = SFTControl(control, mode="benchmark", inbox=inbox)
        artifact = api.register_artifact({"call_site": target.call_site, "abi": target.abi, "sha256": digest})
        plan = api.plan(
            {"target": target.call_site, "candidate": {"artifact_id": artifact["id"]}, "expected_revision": 0},
            idempotency_key=None,
        )
        session.before_step(5)
        update = api.apply(
            {
                "plan_id": plan["id"],
                "expected_revision": 0,
                "trial": {
                    "artifact_sha256": digest,
                    "measure_only": True,
                    "steps": 2,
                    "warmup_steps": 0,
                    "loss_bounds": [0.0, 2.0],
                    "grad_norm_bounds": [0.0, 2.0],
                },
            },
            idempotency_key=None,
        )
        for step in (6, 7, 8):
            session.before_step(step)
            head._sft_runtime_ce(torch.tensor(1.0), None, None)
            updated = step != 7
            session.after_step(
                MeasuredStep(elapsed=2.0, optimizer_updated=updated, loss=1.0, grad_norm=1.0),
                local_tokens=100,
                step=step,
            )
            if not updated:
                assert api.status(update["id"])["phase"] == "trial_running"
                if interrupt:
                    from relax.hot_tune import state

                    rollback = api.rollback(update["id"], {"expected_revision": 1}, None)
                    target = (
                        api.job_state.path
                        if interrupt == "state"
                        else state.request_file(control, update["id"], "receipt")
                    )
                    replace = state.os.replace

                    def fail_once(src, dst):
                        if dst == target:
                            monkeypatch.setattr(state.os, "replace", replace)
                            raise OSError("rollback interrupted")
                        replace(src, dst)

                    if interrupt == "read_apply":
                        read = state.read_json

                        def fail_read(path):
                            if path == target:
                                monkeypatch.setattr(state, "read_json", read)
                                raise OSError("rollback interrupted")
                            return read(path)

                        monkeypatch.setattr(state, "read_json", fail_read)
                    else:
                        monkeypatch.setattr(state.os, "replace", fail_once)
                    with pytest.raises(RuntimeError, match="rollback interrupted"):
                        session.before_step(8)
                    applied = api.status(update["id"])
                    undone = api.status(rollback["id"])
                    current = api.job_state.read()
                    assert current["closed"]
                    if interrupt in ("state", "read_apply"):
                        assert current["active_revision"] == 1 and current["active_update"] == update["id"]
                        assert applied["phase"] == "in_doubt" and "restored_revision" not in applied
                        assert undone["phase"] == "refused"
                    else:
                        assert (
                            current["active_revision"]
                            == applied["restored_revision"]
                            == undone["active_revision"]
                            == 2
                        )
                        assert current["active_update"] is None
                        assert applied["phase"] == undone["phase"] == "rolled_back"
                    return
        result = api.status(update["id"])
        assert result["phase"] == "verified"
        assert result["trial"]["speedup"] == -0.5
        assert result["trial"]["committed_steps"] == 2
        assert [row["step"] for row in result["trial"]["samples"]] == [6, 8]
        seconds = result["seconds"]
        assert 0 <= seconds["cutover"] <= seconds["first_valid_result"] <= seconds["trial_complete"]
        rollback = api.rollback(update["id"], {"expected_revision": 1}, idempotency_key=None)
        session.before_step(9)
        assert api.status(rollback["id"])["phase"] == "rolled_back"
        assert not hasattr(head, "_sft_runtime_ce")
    finally:
        dist.destroy_process_group()


def test_registered_ce_artifact_runs_chunked_loss(tmp_path):
    import io

    import torch.distributed as dist

    from relax.backends.megatron.loss import _chunked_log_probs
    from relax.backends.megatron.model import _bypass_output_layer
    from relax.hot_tune.megatron.operators.ce import RuntimeCrossEntropy
    from relax.hot_tune.sft.service import SFTControl
    from relax.hot_tune.state import publish_json

    source = (
        b"import torch.nn.functional as F\n"
        b"def cross_entropy(logits, targets, tp_group):\n"
        b"    return 2 * F.cross_entropy(logits.squeeze(1), targets, reduction='none')\n"
    )
    digest = hashlib.sha256(source).hexdigest()
    inbox = tmp_path / "artifacts"
    inbox.mkdir()
    path = inbox / f"{digest}.py"
    args = Namespace(
        custom_config_path=str(tmp_path / "job.yaml"),
        loss_type="sft",
        bf16=True,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        task_type="generation",
        sft_chunked_logits=True,
        enable_mtp_training=False,
        rollout_temperature=1.0,
        recompute_loss_function=False,
    )

    class Head(torch.nn.Linear):
        sequence_parallel = False

        def forward(self, inputs, **kwargs):
            return super().forward(inputs), None

    head = Head(2, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2))
    model = torch.nn.Module()
    model.output_layer = head
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        head.tp_group = dist.group.WORLD
        target = RuntimeCrossEntropy(args, inbox, tmp_path, [model])
        control = SFTControl(tmp_path, mode="benchmark", inbox=inbox)
        publish_json(tmp_path / "call-sites.json", {target.call_site: {"abi": target.abi}})
        path.write_bytes(source)
        artifact = control.register_artifact({"call_site": target.call_site, "abi": target.abi, "sha256": digest})
        candidate = {"artifact_id": artifact["id"]}
        path.write_bytes(source + b"# changed")
        with pytest.raises(ValueError, match="digest mismatch"):
            target.prepare(candidate)
        path.write_bytes(source)
        target.prepare(candidate).commit()
    finally:
        dist.destroy_process_group()
    path.unlink()
    hidden = torch.tensor([[0.0, 1.0], [1.0, 0.0]], requires_grad=True)
    labels = torch.tensor([1, 0])
    torch.save(args, io.BytesIO())
    with _bypass_output_layer(model) as project:
        hidden_for_loss, _ = model.output_layer(hidden)
        actual, _ = _chunked_log_probs(
            hidden_for_loss,
            labels,
            args=args,
            lm_head_forward=project,
            tp_group=None,
            chunk_size=1,
            recompute=args.recompute_loss_function,
            unfused_wgrad=True,
        )
    expected = 2 * hidden.log_softmax(-1)[torch.arange(2), labels]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), hidden)[0], torch.autograd.grad(expected.sum(), hidden)[0]
    )
