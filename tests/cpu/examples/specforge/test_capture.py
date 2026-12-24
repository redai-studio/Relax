# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from argparse import Namespace
from types import SimpleNamespace

import httpx
import pytest
import torch

from examples.specforge.data.capture.client import capture_records, iter_tokenized_preformatted_batches
from examples.specforge.data.capture.config import capture_engine_options
from examples.specforge.data.capture.patch import write_capture_chunks
from examples.specforge.data.capture.preflight import validate_preformatted


def test_dspark_prefill_captures_packed_auxiliary_layers(tmp_path, monkeypatch):
    from sglang.srt import distributed, models

    from examples.specforge.data.capture import chunks, patch

    hidden = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    packed = torch.cat([hidden + 10, hidden + 20], dim=1)

    class Model:
        def forward(self, *args):
            return (hidden, None), packed

    # Only the model forward and TP rank are external to the scheduler hook.
    model = SimpleNamespace(DeepseekV4Model=Model, DeepseekV4ForCausalLM=type("Outer", (Model,), {}))
    monkeypatch.setattr(models, "deepseek_v4", model, raising=False)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0))
    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setenv(patch.ENV_LAYER_IDS, "2,4")
    monkeypatch.setenv(patch.ENV_OUTPUT_DIR, str(tmp_path))
    patch.install()
    rid = chunks.register(tmp_path, 2, aux_layer_ids=[2, 4])
    batch = SimpleNamespace(
        rids=[rid],
        forward_mode=SimpleNamespace(is_extend=lambda: True),
        extend_seq_lens_cpu=[2],
        extend_prefix_lens_cpu=[0],
    )
    Model().forward(torch.arange(2), None, batch)
    record = chunks.collect(tmp_path, rid, 1, chunks.CaptureStats())
    torch.testing.assert_close(record["hidden_states"][0], packed)
    torch.testing.assert_close(record["target_last_hidden_states"][0], hidden)


@pytest.fixture
def captured(request, tmp_path, tokenizer, offline_recipe):
    kimi = request.param == "kimi_k3"
    algorithm = "dflash" if kimi else request.param
    draft_path, source = tmp_path / "draft.json", tmp_path / "data.jsonl"
    output, inflight = tmp_path / "features", tmp_path / "inflight"
    if kimi:
        with open(offline_recipe("kimi-k3-dflash")["draft"]["config_path"]) as stream:
            draft = json.load(stream)
        draft.update(hidden_size=16, sliding_window=2)
    elif algorithm == "dflash":
        with open(offline_recipe("qwen3.5-4b-dflash")["draft"]["config_path"]) as stream:
            draft = json.load(stream)
        draft.update(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_target_layers=6,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=128,
            block_size=4,
            layer_types=["sliding_attention", "full_attention"],
            use_sliding_window=True,
            sliding_window=2,
            max_window_layers=2,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=2,
        )
    else:
        draft = {"architectures": ["DSparkV4DraftModel"], "sliding_window": 2}
    if not kimi:
        draft["dflash_config"] = {"target_layer_ids": [0, 2, 4], "mask_token_id": 127}
    layer_ids = draft["dflash_config"]["target_layer_ids"]
    draft_path.write_text(json.dumps(draft))
    target = dict(
        model_type="qwen3_5" if algorithm == "dflash" else "deepseek_v4",
        hidden_size=16,
        vocab_size=128,
        num_hidden_layers=6,
    )
    text = "abcdefghijklmnopqrstuvwx"
    if kimi:
        target.update(model_type="kimi_linear", num_hidden_layers=93, vocab_size=163840)
        target = {"model_type": "kimi_k3", "text_config": target}
        ids = [163584, 3, 0, 4] * 6
        mask = [0] * 4 + [1] * 4 + [0] * 9 + [1] * 5 + [0] * 2
        row = {"id": "k3", "input_ids": ids, "loss_mask": mask, "tokens": 24, "supervised_tokens": 9}
        tokenizer = None
    else:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        row = {"text": text, "loss_spans": [[4, 8], [17, 22]], "tokens": len(text)}
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(json.dumps(target))
    source.write_text(json.dumps(row))
    report = validate_preformatted(str(source), tokenizer, max_length=24)
    assert report["max_tokens"] == 24 and report["supervised_tokens"] == 9
    generator = torch.Generator().manual_seed(123)
    hidden = {
        key: torch.randn(1, len(text), width, generator=generator).bfloat16()
        for key, width in (("hidden_states", 16 * len(layer_ids)), ("target_last_hidden_states", 16))
    }

    def serve(request):
        if request.url.path == "/generate":
            payload = json.loads(request.content)
            (rid,) = payload["rid"]
            assert payload["input_ids"] == [ids]
            for start, stop in [(12, len(text)), (0, 12)]:
                batch = SimpleNamespace(rids=[rid], extend_seq_lens_cpu=[stop - start], extend_prefix_lens_cpu=[start])
                aux = hidden["hidden_states"][0, start:stop]
                write_capture_chunks(
                    hidden["target_last_hidden_states"][0, start:stop],
                    aux if kimi else aux.split(16, dim=-1),
                    batch,
                    str(inflight),
                    layer_ids,
                    target["model_type"],
                )
            return httpx.Response(200)
        if request.url.path == "/health_generate":
            return httpx.Response(200)
        assert request.url.path == "/server_info"
        return httpx.Response(
            200, json=dict(capture_engine_options(32, 1, 256, algorithm=algorithm), model_path=str(target_dir))
        )

    args = Namespace(
        target_model_path=str(target_dir),
        draft_model_config=str(draft_path),
        data_path=str(source),
        output_path=str(output),
        capture_dir=str(inflight),
        server_url="http://target",
        max_length=32,
        num_samples=None,
        batch_size=1,
        file_group_size=100,
        prefill_tokens=256,
        request_timeout=1,
        server_wait_timeout=1,
    )
    with httpx.Client(transport=httpx.MockTransport(serve)) as http:
        capture_records(args, tokenizer, http=http, first_index=7)
    record = torch.load(output / "rows_0-100/data_7.ckpt", weights_only=True)
    return request.param, draft_path, record, hidden, text


@pytest.mark.parametrize("captured", ["dspark", "dflash", "kimi_k3"], indirect=True)
def test_capture_preserves_positions_and_supervision(captured, tmp_path, tokenizer):
    algorithm, _, record, hidden, text = captured
    assert not list((tmp_path / "inflight").iterdir())
    positions = [*range(2, 8), *range(15, 22)] if algorithm == "dspark" else list(range(24))
    ids = [163584, 3, 0, 4] * 6 if algorithm == "kimi_k3" else tokenizer.convert_tokens_to_ids(list(text))
    assert record["input_ids"].tolist() == [ids[i] for i in positions]
    assert record["loss_mask"].tolist() == [int(4 <= i < 8 or 17 <= i < 22) for i in positions]
    for key in hidden:
        torch.testing.assert_close(record[key], hidden[key][:, positions])


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"text": "abc", "loss_spans": [[1, 3]]}, "mixes"),
        ({"input_ids": [3, False, 4]}, "input_ids"),
        ({"loss_mask": [1, 1]}, "length"),
        ({"loss_mask": [0, 1, 2]}, "zeros and ones"),
        ({"tokens": 2}, "tokens"),
        ({"supervised_tokens": 3}, "supervised_tokens"),
        ({"loss_mask": [1, 0, 1]}, "consecutive"),
    ],
)
def test_capture_rejects_invalid_token_rows_before_and_during_capture(tmp_path, change, error):
    source = tmp_path / "input.jsonl"
    row = {"id": "k3", "input_ids": [3, 0, 4], "loss_mask": [0, 1, 1], "tokens": 3, "supervised_tokens": 2}
    source.write_text(json.dumps({**row, **change}))
    with pytest.raises(ValueError, match=error):
        validate_preformatted(str(source), None)
    with pytest.raises(ValueError, match=error):
        next(iter_tokenized_preformatted_batches(str(source), None, None, 3, None, 1))


def test_capture_rejects_text_that_only_matches_declared_length_after_truncation(tmp_path, tokenizer):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"text": "abcd", "loss_spans": [[1, 4]], "tokens": 3}))
    with pytest.raises(ValueError, match="tokens"):
        next(iter_tokenized_preformatted_batches(str(source), None, tokenizer, 3, None, 1))


@pytest.mark.parametrize("captured", ["dspark", "dflash"], indirect=True)
def test_captured_record_trains_a_draft_on_cpu(captured, tmp_path, offline_recipe):
    pytest.importorskip("specforge")
    from specforge.algorithms.common import hidden_states_data as data
    from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel, OnlineDSparkModel
    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
    from specforge.modeling.draft.dspark_v4 import DSparkV4DraftConfig, DSparkV4DraftModel

    algorithm, path, record, _, _ = captured
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        if algorithm == "dspark":
            config = DSparkV4DraftConfig(
                vocab_size=128,
                hidden_size=16,
                num_hidden_layers=1,
                num_target_layers=6,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                qk_rope_head_dim=4,
                q_lora_rank=8,
                o_lora_rank=8,
                o_groups=1,
                sliding_window=2,
                n_routed_experts=2,
                n_shared_experts=1,
                num_experts_per_tok=1,
                moe_intermediate_size=24,
                hc_mult=2,
                hc_sinkhorn_iters=2,
                block_size=4,
                dflash_config={
                    "target_layer_ids": [0, 2, 4],
                    "mask_token_id": 127,
                    "markov_rank": 4,
                    "moe_bias_update_rate": 0.1,
                },
            )
            draft = DSparkV4DraftModel(config)
            draft.kv_fake_quant = False
            wrapper, attention, projection = OnlineDSparkModel, "native", draft.mtp[0].main_proj.weight
            batch = data.build_dspark_collator()([data.normalize_dspark_offline_sample(record, 32)])
        else:
            config = AutoDraftModelConfig.from_file(str(path))
            config._attn_implementation = "eager"
            draft = AutoDraftModel.from_config(config, torch_dtype=torch.float32)
            wrapper, attention, projection = OnlineDFlashModel, "eager", draft.fc.weight
            batch = data.build_collator()([data.normalize_offline_sample(record, 32)])
        model = wrapper(
            draft,
            torch.nn.Linear(16, 128, bias=False).requires_grad_(False),
            torch.nn.Embedding(128, 16).requires_grad_(False),
            127,
            block_size=4,
            num_anchors=8,
            attention_backend=attention,
            objective_chunk_blocks=0,
        )
        batch = {k: v.float() if v.is_floating_point() else v for k, v in batch.items()}
        before = projection.detach().clone()
        optimizer = torch.optim.AdamW(draft.parameters(), lr=0.001)
        loss, _, _ = model(**batch)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(projection.grad).all() and projection.grad.abs().sum() > 0
        optimizer.step()
        assert not torch.equal(before, projection)
        if algorithm == "dspark":
            from specforge.training.strategies.base import DSparkTrainStrategy

            moe = draft.mtp[0].ffn
            counts = moe._pending_counts.float()
            pending_bias = moe.gate.bias + moe.bias_update_rate * (counts.mean() - counts).sign()
            DSparkTrainStrategy(model).prepare_checkpoint()
            torch.testing.assert_close(draft.state_dict()["mtp.0.ffn.gate.bias"], pending_bias)
            assert moe._pending_counts is None
        else:
            from specforge.training.checkpoint import CheckpointManager

            from examples.specforge.config import SpecforgeWorkflowConfig
            from examples.specforge.training.stages import NodeTraining

            checkpoint = CheckpointManager(str(tmp_path), "tiny", max_checkpoints=2)
            selected = checkpoint.save(
                {"draft_state_dict": draft.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, step=1
            )
            restored = checkpoint.load()
            restored_optimizer = torch.optim.AdamW(draft.parameters())
            restored_optimizer.load_state_dict(restored["optimizer_state_dict"])
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(restored_optimizer.state[projection][key], optimizer.state[projection][key])
            # Publish a distinguishable latest checkpoint after the one requested for export.
            newer = {**draft.state_dict(), "fc.weight": torch.zeros_like(projection)}
            checkpoint.save({"draft_state_dict": newer}, step=2)
            raw = offline_recipe("qwen3.5-4b-dflash")
            raw["run"].update(id="tiny", stages=["export"], output_dir=str(tmp_path))
            raw["draft"]["config_path"] = str(path)
            raw["training"]["resume_from"] = selected
            raw["export"] = {"format": "sglang", "output_dir": str(tmp_path)}
            NodeTraining(SpecforgeWorkflowConfig.model_validate(raw)).export()
            reloaded = AutoDraftModel.from_pretrained(str(tmp_path / "sglang"))
            assert reloaded.config.layer_types == ["sliding_attention", "full_attention"]
            torch.testing.assert_close(reloaded.fc.weight.float(), projection.float(), rtol=0.01, atol=0.001)


def test_sharded_capture_keeps_global_indices_and_sample_limit(tmp_path):
    from examples.specforge.data.capture.driver import _shards

    source = tmp_path / "input.jsonl"
    source.write_text("\n\n".join(json.dumps({"tokens": n}) for n in [8, 2, 3, 100]))
    shards = _shards(source, tmp_path, 2, {"samples": 3, "tokens": 13})
    records = [
        (first + i, json.loads(line)["tokens"])
        for path, first in shards
        for i, line in enumerate(path.read_text().splitlines())
    ]
    assert len(shards) == 2
    assert records == [(0, 8), (1, 2), (2, 3)]
