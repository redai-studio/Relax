# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU regressions for Megatron train-state offload, optimizer reset and HF export."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import model as training
from relax.backends.megatron.weight_update import train_offload


@pytest.mark.parametrize(
    "enabled,selective,preloaded,usable,optimizer,rejected",
    [
        (True, True, True, True, "sgd", True),
        (True, False, False, False, "sgd", True),
        (True, False, True, False, "sgd", True),
        (True, False, True, True, "sgd", False),
        (False, True, False, False, "sgd", False),
        (True, True, False, False, "adam", False),
    ],
)
def test_sgd_selective_offload_rejected_including_tms_fallback(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    selective: bool,
    preloaded: bool,
    usable: bool,
    optimizer: str,
    rejected: bool,
) -> None:
    cls = train_offload.MegatronTrainStateOffloader
    monkeypatch.setattr(train_offload, "torch_memory_saver_preloaded", lambda: preloaded)
    monkeypatch.setattr(cls, "_init_torch_memory_saver", staticmethod(lambda args: usable))
    args = SimpleNamespace(offload_train=enabled, selective_offload=selective, optimizer=optimizer, fp8=None)
    if rejected:
        with pytest.raises(ValueError, match="SGD.*selective"):
            cls([], None, args)
    else:
        offloader = cls([], None, args)
        assert offloader.enabled == enabled
        assert offloader.uses_tms == (enabled and not selective and preloaded and usable)


@pytest.mark.parametrize("reset", [False, True])
def test_reset_sgd_momentum_prevents_zero_gradient_update(monkeypatch: pytest.MonkeyPatch, reset: bool) -> None:
    model = torch.nn.Module()
    model.config = SimpleNamespace()
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    model.register_parameter("weight", parameter)
    optimizer = torch.optim.SGD([parameter], lr=0.1, momentum=0.9, weight_decay=0)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    before = parameter.detach().clone()
    args = SimpleNamespace(
        use_distributed_optimizer=False,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        reset_optimizer_states=reset,
    )
    monkeypatch.setattr(training, "get_args", lambda: args)
    monkeypatch.setattr(training, "Timer", SimpleNamespace)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        training,
        "mpu",
        SimpleNamespace(
            get_data_parallel_rank=lambda **kw: 0,
            get_tensor_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_world_size=lambda: 1,
            get_expert_model_parallel_rank=lambda: 0,
            get_context_parallel_rank=lambda: 0,
        ),
    )
    chain = SimpleNamespace(chained_optimizers=[SimpleNamespace(optimizer=optimizer)], scale_loss=lambda loss: loss)
    # An empty rollout runs the real reset without consuming another gradient.
    training.train(0, [model], chain, None, data_iterator=[[]], num_microbatches=[])
    parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    assert torch.equal(parameter, before) == reset
    # Without reset, the previous unit gradient contributes 0.1 * 0.9 to the second update.
    torch.testing.assert_close(parameter, torch.tensor([0.9 if reset else 0.81]))


@pytest.mark.parametrize("reference_template", [None, "different reference template"])
def test_bf16_export_keeps_actor_artifacts_with_weights_only_reference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reference_template: str | None
) -> None:
    actor, reference = tmp_path / "actor", tmp_path / "reference"
    actor.mkdir()
    reference.mkdir()
    actor_config = {"model_type": "qwen4_moe", "quantization_config": {"quant_method": "fp8"}}
    (actor / "config.json").write_text(json.dumps(actor_config))
    (reference / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (actor / "tokenizer.json").write_text("actor template")
    (actor / "processor.json").write_text("actor processor")
    if reference_template is not None:
        (reference / "tokenizer.json").write_text(reference_template)
        (reference / "processor.json").write_text("reference processor")
    recorded = {}

    class Bridge:
        def __init__(self, source: str, **kwargs: object) -> None:
            self.source = Path(source)
            self._model_bridge = SimpleNamespace()
            self.hf_pretrained = SimpleNamespace(
                config=SimpleNamespace(**json.loads((self.source / "config.json").read_text())),
                save_artifacts=self.save_artifacts,
            )

        def save_artifacts(self, path: Path, **kwargs: object) -> None:
            # Only the production BF16 exporter may strip FP8 metadata.
            for name in ("tokenizer.json", "processor.json", "config.json"):
                shutil.copyfile(self.source / name, path / name)

        def save_hf_pretrained(self, model: list[torch.nn.Module], path: Path, strict: bool) -> None:
            self.hf_pretrained.save_artifacts(path, original_source_path=None, additional_files=None)
            recorded.update(weights=self.source, strict=strict)

    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge",
        SimpleNamespace(AutoBridge=SimpleNamespace(from_hf_pretrained=Bridge)),
    )
    args = SimpleNamespace(
        hf_checkpoint=str(actor),
        ref_load=str(reference),
        save_hf_dtype="bf16",
        save_hf=str(tmp_path / "out"),
        save_hf_post_hook_path=None,
        mtp_num_layers=None,
    )
    model = torch.nn.Identity()
    model.config = SimpleNamespace(share_embeddings_and_output_weights=False)
    training.save_hf_model(args, 0, [model])
    output = tmp_path / "out/iter_0000000"
    assert recorded == {"weights": reference, "strict": True}
    assert (output / "tokenizer.json").read_text() == "actor template"
    assert (output / "processor.json").read_text() == "actor processor"
    assert "quantization_config" not in json.loads((output / "config.json").read_text())
    assert json.loads((actor / "config.json").read_text()) == actor_config
