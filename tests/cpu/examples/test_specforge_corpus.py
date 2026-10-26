# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import copy
import json
from dataclasses import asdict

import pytest

from examples.specforge.corpus import normalize_row
from examples.specforge.prepare_data import main, parse_args


def function_call(call_id="c", name="search"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": '{"q":"你好"}'}}


def test_three_formats_normalize_equally():
    rows = {
        "alpaca": {"id": 0, "instruction": "question", "input": "context", "output": "answer"},
        "sharegpt": {
            "id": 0,
            "conversations": [
                {"from": "human", "value": "question\n\ncontext"},
                {"from": "gpt", "value": "answer"},
            ],
        },
        "openai-chat": {
            "id": 0,
            "messages": [
                {"role": "user", "content": "question\n\ncontext"},
                {"role": "assistant", "content": "answer"},
            ],
        },
    }
    normalized = [normalize_row(row, format_name) for format_name, row in rows.items()]
    assert normalized[0] == normalized[1] == normalized[2]
    assert normalized[0]["id"] == "0"


def test_sharegpt_flattened_tools_and_metadata_are_preserved():
    row = {
        "tools": json.dumps([{"name": "search", "parameters": {}}]),
        "metadata": {"origin": "test"},
        "conversations": [
            {"from": "system", "value": "system"},
            {"from": "human", "value": "question"},
            {"from": "gpt", "value": "checking", "learn": False},
            {"from": "function_call", "value": '{"name":"search","arguments":{"q":"你好"}}', "learn": False},
            {"from": "observation", "value": "result", "name": "search"},
            {"from": "gpt", "value": "answer", "learn": True},
        ],
    }
    original = copy.deepcopy(row)
    normalized = normalize_row(row, "sharegpt")
    assert row == original
    messages = normalized["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert messages[2]["content"] == "checking" and messages[2]["learn"] is False
    assert "id" not in messages[2]["tool_calls"][0] and "tool_call_id" not in messages[3]
    assert messages[3]["name"] == "search" and messages[3]["learn"] is False
    assert normalized["metadata"] == {"origin": "test", "source_dataset": "specforge", "row_index": 0}
    assert normalized["tools"] == [{"name": "search", "parameters": {}}]


def test_openai_parallel_tools_null_content_and_string_arguments():
    row = {
        "messages": [
            {"role": "developer", "content": "rules"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "tool_calls": [function_call("a"), function_call("b")]},
            {"role": "tool", "tool_call_id": "b", "content": "result b"},
            {"role": "tool", "tool_call_id": "a", "content": "result a"},
            {"role": "assistant", "content": "a", "reasoning_content": "r"},
        ]
    }
    result = normalize_row(row, "openai-chat")
    assert result["messages"][2]["content"] == ""
    assert result["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"q": "你好"}
    assert result["messages"][3]["tool_call_id"] == "b"
    assert normalize_row(result, "openai-chat") == result


def sft_sample(row, **kwargs):
    from relax.engine.sft.dataset.streaming import _build_canonical_sample_from_row

    options = dict(
        row_index=0,
        prompt_key="messages",
        label_key=None,
        multimodal_keys=None,
        metadata_key="metadata",
        tool_key="tools",
        system_prompt=None,
        require_response=False,
        source_name="specforge",
    )
    return _build_canonical_sample_from_row(row, **{**options, **kwargs})


def assert_same_sample(prepared, sample):
    from relax.engine.sft.dataset.sample import CanonicalMessage

    assert [CanonicalMessage(**message) for message in prepared["messages"]] == sample.messages
    assert prepared.get("tools") == sample.tools
    assert prepared["metadata"] == sample.metadata
    assert "schema_version" not in prepared


def test_openai_chat_accepts_relax_extensions_and_canonical_roundtrip():
    row = {
        "_sample_id": "relax-1",
        "tools": json.dumps([{"name": "search", "parameters": {}}]),
        "metadata": {"source_dataset": "original", "custom": {"keep": True}},
        "messages": [
            {"role": "system", "content": "rules", "response_format": {"type": "json_object"}},
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "function_call", "content": "ordinary text, not JSON"},
            {"role": "assistant", "content": "checking", "learn": 0},
            {"role": "tool_call", "content": '{"id":"a","name":"search","arguments":{"q":"a"}}', "learn": False},
            {
                "role": "tool_call",
                "tool_call_id": "b",
                "content": {"name": "search", "arguments": "{}"},
                "reasoning_content": "reason for b",
                "learn": True,
            },
            {"role": "tool_response", "name": "search", "tool_call_id": "b", "content": "b result"},
            {"role": "tool_response", "tool_call_id": "a", "content": "a result", "learn": False},
            {"role": "assistant", "content": "answer", "reasoning_content": "final reason", "learn": True},
        ],
    }
    original = copy.deepcopy(row)
    sample = sft_sample(row)
    prepared = normalize_row(row, "openai-chat")
    assert_same_sample(prepared, sample)
    assert row == original and prepared["id"] == "relax-1"
    messages = prepared["messages"]
    assert messages[1]["content"] == [{"type": "text", "text": "q"}]
    assert messages[2]["role"] == "function_call" and messages[2]["learn"] is True
    assert messages[3]["tool_calls"][0]["id"] == "a" and messages[3]["learn"] is False
    assert messages[4]["tool_calls"][0]["id"] == "b" and messages[4]["reasoning_content"] == "reason for b"
    assert messages[5]["tool_call_id"] == "b" and messages[5]["name"] == "search"
    assert_same_sample(normalize_row(asdict(sample), "openai-chat"), sample)


def test_prepare_reuses_sft_prompt_label_and_custom_conversation_mapping():
    row = {"problem": "q", "answer": "a", "learn": False, "meta": {"source_dataset": "origin"}}
    prepared = normalize_row(
        row, "alpaca", input_key="problem", label_key="answer", metadata_key="meta", system_prompt="rules"
    )
    assert_same_sample(
        prepared, sft_sample(row, prompt_key="problem", label_key="answer", metadata_key="meta", system_prompt="rules")
    )
    assert (
        prepared["messages"][-1]["learn"] is True
    )  # SFT labels are supervised; top-level learn is not a message flag.
    chat = {"dialog": [{"speaker": "person", "body": "human gpt"}, {"speaker": "bot", "body": "a", "learn": False}]}
    mapping = {"speaker": "role", "body": "content", "person": "user", "bot": "assistant"}
    expected = sft_sample(chat, prompt_key="dialog", conversation_key_map=mapping)
    for format_name in ("sharegpt", "openai-chat"):
        assert_same_sample(
            normalize_row(chat, format_name, input_key="dialog", conversation_key_map=mapping), expected
        )


def test_legacy_openai_function_call_uses_shared_sft_conversion():
    row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "function_call": {"name": "search", "arguments": "{}"}},
            {"role": "function", "name": "search", "content": "r"},
        ]
    }
    prepared = normalize_row(row, "openai-chat")
    assert_same_sample(prepared, sft_sample(row))
    assert prepared["messages"][1]["content"] == ""
    assert prepared["messages"][1]["tool_calls"][0]["function"]["arguments"] == {}
    assert prepared["messages"][2]["role"] == "tool"
    assert "tool_call_id" not in prepared["messages"][2]


def test_prepare_local_cli_json_and_preserves_existing_file_on_error(tmp_path):
    source = tmp_path / "source.json"
    output = tmp_path / "normalized.jsonl"
    source.write_text(json.dumps([{"instruction": "q", "output": "a", "learn": False}]))
    args = ["--input-format", "alpaca", "--data-path", str(source), "--output-file", str(output)]
    main(args)
    saved = output.read_text()
    assert json.loads(saved)["messages"][-1]["learn"] is True
    source.write_text(json.dumps([{"instruction": "q", "output": "a"}, {"instruction": "bad"}]))
    with pytest.raises(ValueError, match="Invalid sample 1"):
        main(args)
    assert output.read_text() == saved
    main([*args, "--on-error", "skip"])
    assert len(output.read_text().splitlines()) == 1


def test_prepare_requires_explicit_format_and_output_file(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(["--input-format", "openai-chat", "--data-path", str(tmp_path / "input.jsonl")])


def test_unknown_roles_and_multimodal_use_sft_validation():
    with pytest.raises(ValueError, match="CanonicalMessage.role"):
        normalize_row({"messages": [{"role": "unexpected", "content": "x"}]}, "openai-chat")
    with pytest.raises(ValueError, match="multimodal"):
        normalize_row({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "openai-chat")


def test_reader_limit_stops_before_bad_json_and_skip_handles_bad_rows(tmp_path):
    from examples.specforge.corpus import iter_rows

    source = tmp_path / "data.jsonl"
    source.write_text('{"instruction":"q","output":"a"}\ninvalid json\n[]\n')
    assert len(list(iter_rows(source, limit=1))) == 1
    output = tmp_path / "out.jsonl"
    main(["--input-format", "alpaca", "--data-path", str(source), "--output-file", str(output), "--on-error", "skip"])
    assert len(output.read_text().splitlines()) == 1


def test_eval_output_cannot_overwrite_input(tmp_path):
    source = tmp_path / "data_test.jsonl"
    original = '{"instruction":"q","output":"a"}\n'
    source.write_text(original)
    with pytest.raises(ValueError, match="outputs must differ"):
        main(
            [
                "--input-format",
                "alpaca",
                "--data-path",
                str(source),
                "--output-file",
                str(tmp_path / "data.jsonl"),
                "--split-eval",
            ]
        )
    assert source.read_text() == original


def test_partial_tool_transcripts_are_preserved_like_sft():
    row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [function_call("a"), function_call("b")]},
            {"role": "tool", "tool_call_id": "a", "content": "partial result"},
            {"role": "assistant", "tool_calls": [function_call("c")]},
        ]
    }
    assert_same_sample(normalize_row(row, "openai-chat"), sft_sample(row))


def test_prepare_cli_passes_sft_field_mapping_options(tmp_path):
    source = tmp_path / "rows.jsonl"
    source.write_text(
        json.dumps(
            {
                "dialog": [{"who": "person", "body": "q"}, {"who": "bot", "body": "a", "learn": False}],
                "meta": {"origin": "test"},
            }
        )
        + "\n"
    )
    output = tmp_path / "out.jsonl"
    main(
        [
            "--input-format",
            "openai-chat",
            "--data-path",
            str(source),
            "--output-file",
            str(output),
            "--input-key",
            "dialog",
            "--metadata-key",
            "meta",
            "--system-prompt",
            "rules",
            "--conversation-key-map",
            '{"who":"role","body":"content","person":"user","bot":"assistant"}',
        ]
    )
    row = json.loads(output.read_text())
    assert [message["role"] for message in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][-1]["learn"] is False and row["metadata"]["origin"] == "test"


def test_serialization_retains_required_null_content_like_sft():
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "learn": False}]}
    prepared = normalize_row(row, "openai-chat")
    assert_same_sample(prepared, sft_sample(row))
    assert "content" in prepared["messages"][-1]


@pytest.mark.parametrize("missing", ["--input-format", "--data-path", "--output-file"])
def test_prepare_requires_all_explicit_inputs(tmp_path, missing):
    options = {
        "--input-format": "alpaca",
        "--data-path": str(tmp_path / "raw.jsonl"),
        "--output-file": str(tmp_path / "out.jsonl"),
    }
    with pytest.raises(SystemExit):
        parse_args([part for key, value in options.items() if key != missing for part in (key, value)])


@pytest.mark.parametrize("obsolete", [["--dataset", "sharegpt"], ["--opc-subset", "all"], ["--output-path", "out"]])
def test_prepare_rejects_dataset_presets(tmp_path, obsolete):
    with pytest.raises(SystemExit):
        parse_args(["--input-format", "alpaca", "--data-path", "input.jsonl", "--output-file", "out.jsonl", *obsolete])


def test_prepare_directory_and_parquet_use_one_global_row_order(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source"
    source.mkdir()
    (source / "a.json").write_text(json.dumps({"instruction": "first", "output": "answer"}))
    (source / "b.jsonl").write_text('bad json\n{"instruction":"second","output":"answer"}\n')
    pq.write_table(pa.Table.from_pylist([{"instruction": "third", "output": "answer"}]), source / "c.parquet")
    (source / "ignore.txt").write_text("not a dataset")
    output = tmp_path / "prepared.jsonl"
    args = ["--input-format", "alpaca", "--data-path", str(source), "--output-file", str(output), "--on-error", "skip"]
    main(args)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["messages"][0]["content"] for row in rows] == ["first", "second", "third"]
    assert [row["metadata"]["row_index"] for row in rows] == [0, 2, 3]
    assert [row["id"] for row in rows] == ["0", "2", "3"]
    main([*args, "--sample-size", "2"])
    assert len(output.read_text().splitlines()) == 1


def test_prepare_directory_output_cannot_become_input_on_rerun(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "raw.jsonl").write_text('{"instruction":"q","output":"a"}\n')
    with pytest.raises(ValueError, match="outside input directories"):
        main(["--input-format", "alpaca", "--data-path", str(source), "--output-file", str(source / "prepared.jsonl")])
    assert not (source / "prepared.jsonl").exists()


def test_prepare_local_split_is_stable_and_never_splits_duplicate_ids(tmp_path):
    source = tmp_path / "raw.jsonl"
    source.write_text(
        "".join(json.dumps({"id": f"sample-{i // 2}", "instruction": "q", "output": "a"}) + "\n" for i in range(100))
    )
    output = tmp_path / "train.jsonl"
    args = [
        "--input-format",
        "alpaca",
        "--data-path",
        str(source),
        "--output-file",
        str(output),
        "--split-eval",
        "--sample-size",
        "80",
    ]
    main(args)
    train, evaluation = output.read_text(), (tmp_path / "train_test.jsonl").read_text()
    main(args)
    assert (train, evaluation) == (output.read_text(), (tmp_path / "train_test.jsonl").read_text())
    train_rows = [json.loads(line) for line in train.splitlines()]
    eval_rows = [json.loads(line) for line in evaluation.splitlines()]
    assert train_rows and eval_rows and len(train_rows) + len(eval_rows) == 80
    assert {row["id"] for row in train_rows}.isdisjoint(row["id"] for row in eval_rows)


def test_prepare_empty_or_invalid_input_preserves_output(tmp_path):
    source = tmp_path / "raw.jsonl"
    output = tmp_path / "out.jsonl"
    output.write_text("existing corpus\n")
    for contents in ("", "{}\n", "invalid json\n"):
        source.write_text(contents)
        with pytest.raises(ValueError, match="No valid samples"):
            main(
                [
                    "--input-format",
                    "alpaca",
                    "--data-path",
                    str(source),
                    "--output-file",
                    str(output),
                    "--on-error",
                    "skip",
                ]
            )
        assert output.read_text() == "existing corpus\n"
        assert not list(tmp_path.glob(".prepare-*"))


def test_capture_consumes_prepared_rows_without_renormalizing(monkeypatch, tmp_path):
    from examples.specforge import corpus
    from examples.specforge.capture.data import render_corpus
    from examples.specforge.rendering import RenderedSample

    source = tmp_path / "raw.jsonl"
    source.write_text('{}\n{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"answer"}]}\n')
    prepared = tmp_path / "prepared.jsonl"
    main(
        [
            "--input-format",
            "openai-chat",
            "--data-path",
            str(source),
            "--output-file",
            str(prepared),
            "--on-error",
            "skip",
        ]
    )
    row = json.loads(prepared.read_text())
    assert row["metadata"]["row_index"] == 1

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    class Renderer:
        identity = "test"

        def render(self, received):
            assert received == row
            return RenderedSample("answer", [[0, 6]])

    def unexpected(*args, **kwargs):
        raise AssertionError("capture must not normalize prepared data again")

    monkeypatch.setattr(corpus, "normalize_row", unexpected)
    report = render_corpus(str(prepared), str(tmp_path / "rendered.jsonl"), Tokenizer(), Renderer())
    assert report["samples"] == 1 and report["supervised_tokens"] == 6


@pytest.mark.parametrize(
    "raw",
    [
        {"instruction": "q", "output": "a"},
        {"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]},
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
    ],
)
def test_capture_rejects_raw_data_with_prepare_guidance(tmp_path, raw):
    from examples.specforge.capture.data import render_corpus

    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(raw) + "\n")

    class UnusedRenderer:
        identity = "test"

    with pytest.raises(ValueError, match="canonical data from prepare_data"):
        render_corpus(str(source), str(tmp_path / "rendered.jsonl"), None, UnusedRenderer())


def test_alpaca_history_and_system_are_preserved_in_shared_conversion():
    row = {
        "instruction": "q",
        "input": "context",
        "output": "answer",
        "system": "rules",
        "history": [["old q", "old a"]],
    }
    original = copy.deepcopy(row)
    messages = normalize_row(row, "alpaca")["messages"]
    assert row == original
    assert [message["content"] for message in messages] == [
        [{"type": "text", "text": "rules"}],
        "old q",
        "old a",
        "q\n\ncontext",
        "answer",
    ]
    assert [message["learn"] for message in messages] == [False, False, True, False, True]


@pytest.mark.parametrize("history", [[["question"]], [["question", None]], "invalid"])
def test_malformed_alpaca_history_is_not_silently_dropped(history):
    with pytest.raises(ValueError, match="Alpaca history"):
        normalize_row({"instruction": "q", "output": "a", "history": history}, "alpaca")


@pytest.mark.parametrize("media", ["images", "videos", "audios"])
def test_prepare_rejects_top_level_media_instead_of_discarding_it(media):
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], media: ["asset"]}
    with pytest.raises(ValueError, match="multimodal"):
        normalize_row(row, "openai-chat")


def test_capture_requires_a_single_prepared_file(tmp_path):
    from examples.specforge.capture.data import render_corpus

    (tmp_path / "data.jsonl").write_text(
        json.dumps(normalize_row({"instruction": "q", "output": "a"}, "alpaca")) + "\n"
    )
    with pytest.raises(ValueError, match="one canonical JSONL file from prepare_data"):
        render_corpus(str(tmp_path), str(tmp_path / "rendered.jsonl"), None, None)
    assert not (tmp_path / "rendered.jsonl").exists()


@pytest.fixture
def capture_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(
        WordLevel({"[UNK]": 0, "[EOS]": 1, "HISTORY": 2, "ANSWER": 3, "REFUSAL": 4}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + ': ' }}"
        "{% if m.role == 'assistant' %}{% generation %}{{ m.content }}{{ eos_token }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}{{ '\n' }}{% endfor %}"
    )
    return tokenizer


@pytest.mark.parametrize("placement", ["system", "matching_top_level", "matching_systems"])
def test_hf_jinja_promotes_system_tools_without_mutating_input(capture_tokenizer, placement):
    from examples.specforge.rendering import HFJinjaRenderer

    schema = {"name": "lookup", "parameters": {"type": "object", "properties": {}}}
    tools = [{"type": "function", "function": schema}]
    row = normalize_row(
        {
            "messages": [
                {"role": "system", "content": "instructions", "tools": [schema]},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "ANSWER"},
            ]
        },
        "openai-chat",
    )
    if placement == "matching_top_level":
        row["tools"] = tools
    elif placement == "matching_systems":
        row["messages"].insert(1, dict(row["messages"][0], tools=tools))
    original = copy.deepcopy(row)
    capture_tokenizer.chat_template = (
        "{% for tool in tools %}{{ tool.function.name }}{% endfor %}\n" + capture_tokenizer.chat_template
    )
    renderer = HFJinjaRenderer(capture_tokenizer)
    actual = renderer.render(row)
    reference = copy.deepcopy(row)
    reference["tools"] = tools
    for message in reference["messages"]:
        message.pop("tools", None)
    assert actual == renderer.render(reference)
    assert actual.text.count("lookup") == 1
    assert "lookup" not in "".join(actual.text[start:end] for start, end in actual.loss_spans)
    assert row == original


@pytest.mark.parametrize("conflict_source", ["top_level", "second_system"])
def test_hf_jinja_rejects_conflicting_tool_schemas(capture_tokenizer, conflict_source):
    from examples.specforge.rendering import HFJinjaRenderer

    row = normalize_row(
        {
            "messages": [
                {"role": "system", "content": "instructions", "tools": [{"name": "lookup"}]},
                {"role": "assistant", "content": "ANSWER"},
            ]
        },
        "openai-chat",
    )
    if conflict_source == "top_level":
        row["tools"] = [{"name": "different"}]
    else:
        row["messages"].insert(1, dict(row["messages"][0], tools=[{"name": "different"}]))
    original = copy.deepcopy(row)
    with pytest.raises(ValueError, match="Conflicting.*tool schemas"):
        HFJinjaRenderer(capture_tokenizer).render(row)
    assert row == original


@pytest.mark.parametrize("supervision_key", ["learn", "weight"])
def test_prepare_chat_jsonl_parquet_preserves_capture_supervision(tmp_path, capture_tokenizer, supervision_key):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.specforge.capture.data import render_corpus
    from examples.specforge.rendering import HFJinjaRenderer, RenderedSample, tokenize_rendered

    row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "HISTORY", supervision_key: False if supervision_key == "learn" else 0},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "ANSWER"},
        ]
    }
    jsonl, parquet = tmp_path / "raw.jsonl", tmp_path / "raw.parquet"
    jsonl.write_text(json.dumps(row) + "\n")
    pq.write_table(pa.Table.from_pylist([row]), parquet)
    prepared_rows, captures = [], []
    for source in (jsonl, parquet):
        prepared, rendered = tmp_path / f"{source.suffix}.prepared.jsonl", tmp_path / f"{source.suffix}.rendered.jsonl"
        main(["--input-format", "openai-chat", "--data-path", str(source), "--output-file", str(prepared)])
        prepared_rows.append(json.loads(prepared.read_text()))
        report = render_corpus(str(prepared), str(rendered), capture_tokenizer, HFJinjaRenderer(capture_tokenizer))
        assert report["samples"] == 1 and report["skipped_no_supervision"] == 0
        result = json.loads(rendered.read_text())
        captures.append(result)
        ids, mask = tokenize_rendered(RenderedSample(result["text"], result["loss_spans"]), capture_tokenizer)
        assert mask[ids.index(capture_tokenizer.convert_tokens_to_ids("HISTORY"))] == 0
        assert mask[ids.index(capture_tokenizer.convert_tokens_to_ids("ANSWER"))] == 1
    assert prepared_rows[0] == prepared_rows[1]
    assert [m["learn"] for m in prepared_rows[0]["messages"]] == [False, False, False, True]
    assert captures[0] == captures[1]


@pytest.mark.parametrize(
    "format_name, invalid",
    [
        ("openai-chat", {"messages": []}),
        ("openai-chat", {"messages": [{"role": "assistant", "content": None}]}),
        ("openai-chat", {"messages": [{"role": "assistant", "content": [{"type": "text", "text": 123}]}]}),
        ("alpaca", {"instruction": "q", "output": 123}),
        ("sharegpt", {"conversations": [{"from": "gpt", "value": {"bad": "content"}}]}),
    ],
)
def test_prepare_invalid_capture_content_obeys_error_policy(tmp_path, capture_tokenizer, format_name, invalid):
    from examples.specforge.capture.data import render_corpus
    from examples.specforge.rendering import HFJinjaRenderer

    valid = {
        "openai-chat": {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ANSWER"}]},
        "alpaca": {"instruction": "q", "output": "ANSWER"},
        "sharegpt": {"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "ANSWER"}]},
    }[format_name]
    source, prepared = tmp_path / "raw.jsonl", tmp_path / "prepared.jsonl"
    source.write_text(json.dumps(invalid) + "\n" + json.dumps(valid) + "\n")
    prepared.write_text("existing corpus\n")
    args = ["--input-format", format_name, "--data-path", str(source), "--output-file", str(prepared)]
    with pytest.raises(ValueError, match="Invalid sample 0"):
        main(args)
    assert prepared.read_text() == "existing corpus\n"
    main([*args, "--on-error", "skip"])
    row = json.loads(prepared.read_text())
    assert row["metadata"]["row_index"] == 1
    assert not list(tmp_path.glob(".prepare-*"))
    report = render_corpus(
        str(prepared), str(tmp_path / "rendered.jsonl"), capture_tokenizer, HFJinjaRenderer(capture_tokenizer)
    )
    assert report["samples"] == 1 and report["supervised_tokens"] == 2


@pytest.mark.parametrize(
    "assistant",
    [
        {"content": None, "refusal": "REFUSAL"},
        {"content": [{"type": "refusal", "refusal": "REFUSAL"}]},
        {"refusal": "REFUSAL"},
    ],
)
def test_prepare_refusal_reaches_capture_as_supervised_text(tmp_path, capture_tokenizer, assistant):
    from examples.specforge.capture.data import render_corpus
    from examples.specforge.rendering import HFJinjaRenderer, RenderedSample, tokenize_rendered

    source, prepared, rendered = (tmp_path / name for name in ("raw.jsonl", "prepared.jsonl", "rendered.jsonl"))
    source.write_text(
        json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", **assistant}]}) + "\n"
    )
    main(["--input-format", "openai-chat", "--data-path", str(source), "--output-file", str(prepared)])
    render_corpus(str(prepared), str(rendered), capture_tokenizer, HFJinjaRenderer(capture_tokenizer))
    row = json.loads(rendered.read_text())
    ids, mask = tokenize_rendered(RenderedSample(row["text"], row["loss_spans"]), capture_tokenizer)
    assert [token for token, learn in zip(ids, mask) if learn] == [
        capture_tokenizer.convert_tokens_to_ids("REFUSAL"),
        capture_tokenizer.eos_token_id,
    ]
