# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU data-path regressions; only target GPU prefill is simulated."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

from examples.specforge.capture import chunks, client
from examples.specforge.prepare_data import main as prepare_main
from examples.specforge.rendering import RenderedSample, tokenize_rendered


@pytest.fixture(params=["dspark", "dflash"])
def capture_run(request, tmp_path, monkeypatch):
    algorithm = request.param
    backend = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "HISTORY": 2, "ANSWER": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + ': ' }}"
        "{% if m.role == 'assistant' %}{% generation %}{{ m.content }}{{ eos_token }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}{{ '\n' }}{% endfor %}"
    )
    source, prepared, rendered = (tmp_path / name for name in ("raw.jsonl", "prepared.jsonl", "rendered.jsonl"))
    rows = [
        {
            "messages": [
                {"role": "user", "content": "old question"},
                {"role": "assistant", "content": "HISTORY", "learn": False},
                {"role": "user", "content": "question " * 8},
                {"role": "assistant", "content": "ANSWER " * count},
                {"role": "user", "content": "more context " * 8},
                {"role": "assistant", "content": "ANSWER " * count},
            ]
        }
        for count in (3, 5)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    prepare_main(["--input-format", "openai-chat", "--data-path", str(source), "--output-file", str(prepared)])
    assert all(json.loads(line)["messages"][1]["learn"] is False for line in prepared.read_text().splitlines())

    config = json.loads(
        (Path(__file__).resolve().parents[3] / "examples/specforge/configs/qwen3.5-4b-dflash.json").read_text()
    )
    config.update(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_target_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        block_size=4,
        layer_types=["full_attention"] * 2,
        max_window_layers=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=1,
        dflash_config={"target_layer_ids": [0, 2, 4], "mask_token_id": 63},
    )
    if algorithm == "dspark":
        config = {
            "architectures": ["DSparkV4DraftModel"],
            "sliding_window": 4,
            "dflash_config": config["dflash_config"],
        }
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(config))
    target_path = tmp_path / "target"
    target_path.mkdir()
    target_config = {
        "model_type": "deepseek_v4" if algorithm == "dspark" else "qwen3_5",
        "hidden_size": 16,
        "vocab_size": 64,
        "num_hidden_layers": 6,
    }
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(**target_config, to_dict=lambda: target_config),
    )
    output, inflight = tmp_path / "features", tmp_path / "inflight"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "capture",
            "--target-model-path",
            str(target_path),
            "--data-path",
            str(prepared),
            "--output-path",
            str(output),
            "--rendered-output",
            str(rendered),
            "--capture-dir",
            str(inflight),
            "--draft-model-config",
            str(draft_path),
            "--max-length",
            "128",
            "--prefill-tokens",
            "256",
            "--batch-size",
            "2",
            "--request-timeout",
            "1",
        ],
    )
    info = dict(client.capture_engine_options(128, 2, 256, algorithm=algorithm), model_path=str(target_path))
    state = SimpleNamespace(
        algorithm=algorithm,
        tokenizer=tokenizer,
        output=output,
        inflight=inflight,
        rendered=rendered,
        draft_path=draft_path,
        info=info,
        requests=[],
        nonfinite=None,
        target_path=target_path,
    )
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: info)
    monkeypatch.setattr(client, "_wait_for_server", lambda *args: None)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)

    def prefill(url, *, json, timeout):
        assert url.endswith("/generate")
        assert json["sampling_params"]["max_new_tokens"] == 1
        for rid, ids in zip(json["rid"], json["input_ids"]):
            chunks.validate_capture_identity(str(inflight), rid, [0, 2, 4], target_config["model_type"])
            length = len(ids)
            generator = torch.Generator().manual_seed(length)
            payload = {
                key: torch.randn(1, length, width, generator=generator).bfloat16()
                for key, width in (("hidden_states", 48), ("target_last_hidden_states", 16))
            }
            if state.nonfinite is not None:
                payload["hidden_states"].fill_(state.nonfinite)
            state.requests.append((ids, payload))
            # Exercise chunk boundaries and disjoint retained intervals using
            # the same disk protocol as the scheduler hook.
            for start, end in ((0, length // 2), (length // 2, length)):
                for local_start, local_end, source_start in chunks.retained_slices(
                    str(inflight), rid, start, end - start
                ):
                    chunks.write_chunk(
                        str(inflight),
                        rid,
                        source_start,
                        {key: value[:, start + local_start : start + local_end] for key, value in payload.items()},
                    )
        return response

    monkeypatch.setattr(requests, "post", prefill)
    return state


@pytest.mark.parametrize("suffix", [".ckpt", ".ckpt.gz"])
def test_capture_rejects_existing_features_without_overwriting(capture_run, suffix):
    state = capture_run
    stale = state.output / "nested" / "old" / f"data_999{suffix}"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old features")
    manifest = state.output / "render_manifest.json"
    manifest.write_text("old manifest")
    with pytest.raises(ValueError, match="already contains features"):
        client.main()
    assert stale.read_bytes() == b"old features"
    assert manifest.read_text() == "old manifest"
    assert state.requests == []


@pytest.mark.parametrize("model_path", [None, "", 42, "another-model"])
def test_capture_rejects_wrong_or_missing_server_model(capture_run, model_path):
    state = capture_run
    if model_path is None:
        state.info.pop("model_path")
    else:
        state.info["model_path"] = model_path
    with pytest.raises(ValueError, match="model_path must match"):
        client.main()
    assert state.requests == []
    assert not (state.output / "render_manifest.json").exists()


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
def test_capture_all_nonfinite_fails_and_cleans_attempts(capture_run, nonfinite):
    state = capture_run
    state.nonfinite = nonfinite
    with pytest.raises(RuntimeError, match="no feature records.*2 samples contained NaN/inf"):
        client.main()
    assert len(state.requests) == 2
    assert not list(state.inflight.iterdir())
    assert not list(state.output.rglob("*.ckpt"))
    assert not (state.output / "render_manifest.json").exists()


def test_prepare_capture_trains_with_real_specforge_backend(capture_run):
    pytest.importorskip("specforge")
    from specforge.algorithms.common import dflash_family_data as data
    from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel, OnlineDSparkModel
    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
    from specforge.modeling.draft.dspark_v4 import DSparkV4DraftConfig, DSparkV4DraftModel
    from specforge.runtime.data_plane.feature_store import load_feature_file

    state = capture_run
    # Empty/reusable metadata directories and temporary files are harmless.
    state.output.mkdir()
    (state.output / "unfinished.tmp").write_text("not a feature")
    alias = state.target_path.with_name("target-alias")
    alias.symlink_to(state.target_path, target_is_directory=True)
    state.info["model_path"] = str(alias)
    client.main()
    assert json.loads((state.output / "render_manifest.json").read_text())["samples"] == 2
    assert not list(state.inflight.iterdir())
    is_dspark = state.algorithm == "dspark"
    reader = data.build_dspark_offline_reader if is_dspark else data.build_offline_reader
    normalize = data.normalize_dspark_offline_sample if is_dspark else data.normalize_offline_sample
    collate = data.build_dspark_collator() if is_dspark else data.build_collator()
    refs = reader(state.algorithm, str(state.output), run_id="regression", ttt_length=4, max_len=128).read()
    assert len(refs) == 2
    rendered_rows = [json.loads(line) for line in state.rendered.read_text().splitlines()]
    samples = []
    for ref, row, (sent_ids, payload) in zip(refs, rendered_rows, state.requests):
        ids, mask = tokenize_rendered(RenderedSample(row["text"], row["loss_spans"]), state.tokenizer)
        assert sent_ids == ids
        assert mask[ids.index(2)] == 0  # HISTORY is never learned.
        assert all(mask[index] == 1 for index, token in enumerate(ids) if token == 3)
        assert [mask[index] for index, token in enumerate(ids) if token == 1] == [0, 1, 1]
        # Independent oracle: two supervised spans, each with four context
        # tokens for DSpark; DFlash stores the entire request unchanged.
        runs = []
        for index, learn in enumerate(mask):
            if learn and (index == 0 or not mask[index - 1]):
                runs.append([index, index + 1])
            elif learn:
                runs[-1][1] = index + 1
        assert len(runs) == 2
        ranges = [(start - 4, end) for start, end in runs] if is_dspark else [(0, len(ids))]
        positions = [index for start, end in ranges for index in range(start, end)]
        if is_dspark:
            assert len(positions) < len(ids) and ranges[0][1] < ranges[1][0]
        raw = load_feature_file(ref.feature_store_uri.removeprefix("file://"))
        assert raw["input_ids"].dtype == raw["loss_mask"].dtype == torch.int64
        assert raw["input_ids"].tolist() == [ids[index] for index in positions]
        assert raw["loss_mask"].tolist() == [mask[index] for index in positions]
        for key, full in payload.items():
            assert raw[key].dtype == torch.bfloat16
            torch.testing.assert_close(raw[key], full[:, positions], rtol=0, atol=0)
        normalized = normalize(raw, 128)
        torch.testing.assert_close(normalized["input_ids"][0], raw["input_ids"])
        torch.testing.assert_close(normalized["loss_mask"][0], raw["loss_mask"])
        samples.append(normalized)
    batch = collate(samples)
    short_length = samples[0]["input_ids"].shape[1]
    assert short_length < batch["input_ids"].shape[1]
    assert not batch["loss_mask"][0, short_length:].any()
    # Use float32 for portable CPU training, after asserting the actual bf16
    # on-disk contract above. No normalizer, loss or model method is mocked.
    batch = {key: value.float() if value.is_floating_point() else value for key, value in batch.items()}
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            if is_dspark:
                config = DSparkV4DraftConfig(
                    vocab_size=64,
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
                    sliding_window=4,
                    n_routed_experts=2,
                    n_shared_experts=1,
                    num_experts_per_tok=1,
                    moe_intermediate_size=24,
                    hc_mult=2,
                    hc_sinkhorn_iters=2,
                    block_size=4,
                    dflash_config={"target_layer_ids": [0, 2, 4], "mask_token_id": 63, "markov_rank": 4},
                )
                draft = DSparkV4DraftModel(config)
                draft.kv_fake_quant = False
                wrapper, attention = OnlineDSparkModel, "native"
                projection = draft.mtp[0].main_proj.weight
            else:
                config = AutoDraftModelConfig.from_file(str(state.draft_path))
                config._attn_implementation = "eager"
                draft = AutoDraftModel.from_config(config, torch_dtype=torch.float32)
                wrapper, attention = OnlineDFlashModel, "eager"
                projection = draft.fc.weight
            head = torch.nn.Linear(16, 64, bias=False).requires_grad_(False)
            embedding = torch.nn.Embedding(64, 16).requires_grad_(False)
            model = wrapper(
                draft,
                head,
                embedding,
                63,
                block_size=4,
                num_anchors=32,
                attention_backend=attention,
                objective_chunk_blocks=0,
            )
            optimizer = torch.optim.AdamW(draft.parameters(), lr=1e-3)
            before = projection.detach().clone()
            loss, _, _ = model(**batch)
            assert torch.isfinite(loss)
            loss.backward()
            gradients = [param.grad for param in draft.parameters() if param.grad is not None]
            assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
            assert projection.grad is not None and projection.grad.abs().sum() > 0
            optimizer.step()
            assert not torch.equal(before, projection)
    finally:
        torch.set_num_threads(threads)
