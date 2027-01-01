# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for shared data processing utilities."""

import itertools
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from relax.utils.chat_template import merge_chat_template_kwargs
from relax.utils.data import data_utils
from relax.utils.data.data import Dataset
from relax.utils.data.data_utils import build_messages, collect_message_multimodal_data
from relax.utils.data.streaming_dataset import StreamingDataset
from relax.utils.types import Sample


@pytest.mark.parametrize(
    "image_url",
    [
        "https://example.test/image.png",
        {"url": "https://example.test/image.png"},
    ],
)
def test_build_messages_normalizes_inline_image_url(image_url):
    row = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image."},
                    {"type": "image_url", "image_url": image_url},
                ],
            }
        ]
    }

    messages = build_messages(
        row,
        prompt_key="messages",
        system_prompt=None,
        as_conversation=True,
        multimodal_keys=None,
    )

    assert messages[0]["content"][1] == {
        "type": "image",
        "image": "https://example.test/image.png",
    }
    assert collect_message_multimodal_data(messages)["image"] == ["https://example.test/image.png"]


def test_build_messages_uses_top_level_media_without_mutating_input():
    row = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {}},
                    {"type": "text", "text": "Describe the image."},
                ],
            }
        ],
        "images": ["/data/image.png"],
    }

    first_messages = build_messages(
        row,
        prompt_key="messages",
        system_prompt=None,
        as_conversation=True,
        multimodal_keys={"image": "images"},
    )
    second_messages = build_messages(
        row,
        prompt_key="messages",
        system_prompt=None,
        as_conversation=True,
        multimodal_keys={"image": "images"},
    )

    assert row["images"] == ["/data/image.png"]
    assert first_messages == second_messages
    assert first_messages[0]["content"][0] == {"type": "image", "image": "/data/image.png"}
    assert collect_message_multimodal_data(first_messages)["image"] == ["/data/image.png"]


@pytest.mark.parametrize("multimodal_keys", [None, {"image": "images"}])
def test_build_messages_accepts_null_tool_body_without_mutating_metadata(multimodal_keys):
    tool_calls = [{"type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": tool_calls,
        "reasoning_content": "Need a lookup",
        "loss": False,
        "learn": False,
    }
    row = {"messages": [message], "images": []}
    result = build_messages(row, "messages", None, True, multimodal_keys)
    assert result[0]["content"] == ([] if multimodal_keys else "")
    assert {k: v for k, v in result[0].items() if k != "content"} == {
        k: v for k, v in message.items() if k != "content"
    }
    assert message["content"] is None


@pytest.mark.parametrize("content", [None, 123])
def test_build_messages_does_not_hide_invalid_non_tool_content(content):
    row = {"messages": [{"role": "assistant", "content": content}]}
    with pytest.raises(ValueError, match="Unsupported content type"):
        build_messages(row, "messages", None, True, {"image": "images"})


@pytest.fixture
def complete_prompt_first(monkeypatch):
    """Let only the chosen worker finish before result iteration begins."""
    worker = data_utils._check_sample_length_worker

    def configure(first_prompt):
        release = threading.Event()

        def check_length(sample, max_length):
            if sample.prompt != first_prompt:
                assert release.wait(timeout=5)
            return worker(sample, max_length)

        def progress(futures, **kwargs):
            for future in futures:
                release.set()
                yield future

        monkeypatch.setattr(data_utils, "ProcessPoolExecutor", ThreadPoolExecutor)
        monkeypatch.setattr(data_utils, "_check_sample_length_worker", check_length)
        monkeypatch.setattr(data_utils.multiprocessing, "cpu_count", lambda: 3)
        monkeypatch.setattr(data_utils.tqdm, "tqdm", progress)

    return configure


def tokenize_characters(text, **kwargs):
    return {"input_ids": list(range(len(text)))}


def test_dataset_loads_preencoded_text_with_multimodal_processor(tmp_path):
    row = {"prompt": "rendered native prompt", "label": "42", "metadata": {"prompt_token_ids": [21, 22, 23]}}
    path = tmp_path / "native.jsonl"
    path.write_text(json.dumps(row) + "\n")
    dataset = Dataset(str(path), object(), object(), max_length=3, prompt_key="prompt", label_key="label")

    assert len(dataset) == 1
    sample = dataset[0]
    assert sample.prompt == row["prompt"]
    assert sample.label == "42"
    assert sample.metadata == row["metadata"]
    assert sample.multimodal_inputs is None


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("prompt", ["Answer: 42", "Explain the literal <image>, <video>, and <audio> markers."])
def test_dataset_loads_raw_nested_labels_and_native_template_ids(tmp_path, monkeypatch, streaming, prompt):
    """The tokenizer boundary returns IDs that cannot be recovered from display
    text."""

    class NativeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, tools, enable_thinking):
            assert messages == [{"role": "user", "content": prompt}]
            assert tokenize and add_generation_prompt and enable_thinking
            return [21, 22, 23]

        def decode(self, ids, **kwargs):
            return "display text"

        def __call__(self, text, **kwargs):
            raise AssertionError("Native template IDs must not be replaced by re-encoding display text")

    monkeypatch.setattr(data_utils, "qwen4_chat_encoder", lambda tokenizer: object())
    rows = [
        {
            "prompt": [{"role": "user", "content": prompt}],
            "reward_model": {"ground_truth": label},
            "extra_info": {"index": index},
        }
        for index, label in enumerate(["42", "42", "7"])
    ]
    path = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    kwargs = dict(
        tokenizer=NativeTokenizer(),
        processor=object(),
        max_length=3,
        prompt_key="prompt",
        label_key="reward_model.ground_truth",
        metadata_key="extra_info",
        apply_chat_template=True,
        apply_chat_template_kwargs={"enable_thinking": True},
    )
    if streaming:
        dataset = StreamingDataset(str(path), **kwargs)
        samples, _ = dataset.get_batch(3)
    else:
        dataset = Dataset(str(path), **kwargs)
        samples = dataset.samples
    assert len(dataset) == len(samples) == 3
    assert {sample.metadata["index"]: sample.label for sample in samples} == {0: "42", 1: "42", 2: "7"}
    assert all(sample.metadata["prompt_token_ids"] == [21, 22, 23] for sample in samples)
    assert all(sample.multimodal_inputs is None for sample in samples)
    assert all(sample.prompt == "display text" for sample in samples)


def test_process_raw_sample_preserves_literal_dotted_label_column():
    row = {"text": "question", "a.b": "literal", "a": {"b": "nested"}}
    sample = data_utils.process_raw_sample(row, object(), None, label_key="a.b")
    assert sample.label == "literal"


def test_process_raw_sample_rejects_missing_nested_label():
    with pytest.raises(KeyError, match="ground_truth"):
        data_utils.process_raw_sample(
            {"text": "question", "reward_model": {}}, object(), None, label_key="reward_model.ground_truth"
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"apply_chat_template": True},
        {"system_prompt": "changed system"},
        {"custom_prompt_func": lambda prompt, row: "changed prompt"},
        {"multimodal_keys": {"image": "images"}},
    ],
)
def test_process_raw_sample_rejects_preencoded_prompt_transforms(kwargs):
    row = {"text": "native text", "images": ["image.png"], "metadata": {"prompt_token_ids": [21]}}
    with pytest.raises(ValueError, match="preencoded prompts"):
        data_utils.process_raw_sample(row, object(), object(), **kwargs)


def test_filter_long_prompts_uses_preencoded_ids_and_accepts_nullable_metadata():
    short_ids = Sample(prompt="a much longer text prompt", metadata={"prompt_token_ids": [21, 22, 23]})
    long_ids = Sample(prompt="a", metadata={"prompt_token_ids": [21, 22, 23, 24]})
    plain = Sample(prompt="yes", metadata={"prompt_token_ids": None})

    def tokenizer(text, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [tokenize_characters(prompt)["input_ids"] for prompt in text]}
        return tokenize_characters(text)

    assert data_utils.filter_long_prompts([short_ids, long_ids, plain], tokenizer, None, 3) == [short_ids, plain]


@pytest.mark.parametrize(
    "token_ids,media",
    [([], None), ([-1], None), ([True], None), ([21], {"images": [object()]})],
)
def test_check_sample_length_rejects_invalid_preencoded_prompts(token_ids, media):
    sample = Sample(prompt="text", metadata={"prompt_token_ids": token_ids}, multimodal_inputs=media)

    with pytest.raises(ValueError, match="metadata.prompt_token_ids"):
        data_utils.check_sample_length(sample, tokenize_characters, None, max_length=10)


def test_filter_long_prompts_in_rollout_thread():
    checked = []

    def tokenizer(text, **kwargs):
        checked.append(text)
        return tokenize_characters(text)

    samples = [Sample(prompt=prompt) for prompt in ["a", "too long", "bc"]]
    with ThreadPoolExecutor(1) as pool:
        filtered = pool.submit(data_utils.filter_long_prompts, samples, tokenizer, object(), 2).result(timeout=15)

    assert [sample.prompt for sample in filtered] == ["a", "bc"]
    assert checked == ["a", "too long", "bc"]


@pytest.mark.parametrize("max_length", [1, 20])
def test_filter_long_prompts_preserves_input_order(complete_prompt_first, max_length):
    samples = [Sample(prompt=prompt) for prompt in ["a", "too long", "c"]]
    complete_prompt_first("c")

    filtered = data_utils.filter_long_prompts(samples, tokenize_characters, object(), max_length, num_workers=3)

    assert [sample.prompt for sample in filtered] == [
        sample.prompt for sample in samples if len(sample.prompt) <= max_length
    ]


def test_dataset_same_seed_preserves_batches_across_completion_orders(tmp_path, monkeypatch, complete_prompt_first):
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"text": prompt}) + "\n" for prompt in ["a", "b", "c"]))
    monkeypatch.setattr(Dataset, "_process_data", lambda self, row: Sample(prompt=row["text"]))
    datasets = []
    for first_prompt in ["a", "c"]:
        complete_prompt_first(first_prompt)
        datasets.append(Dataset(str(path), tokenize_characters, object(), max_length=1, seed=42))

    for epoch in [0, 1]:
        for dataset in datasets:
            dataset.shuffle(epoch)
        batches = [
            [[sample.prompt for sample in dataset.samples[start : start + 2]] for start in range(0, len(dataset), 2)]
            for dataset in datasets
        ]
        assert batches[0] == batches[1]


def test_process_raw_sample_keeps_native_ids_after_custom_prompt(monkeypatch):
    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, enable_thinking, add_generation_prompt, **kwargs):
            text = messages[-1]["content"] + ("<think>" if enable_thinking else "")
            return [*text.encode(), 256] if tokenize and add_generation_prompt else text

        def decode(self, ids, **kwargs):
            return bytes(ids[:-1]).decode()

    def custom_prompt(prompt: str, data: dict) -> str:
        data["extra_info"] = {"conversation_id": "updated", "apply_chat_template_kwargs": {"thinking_mode": "chat"}}
        return prompt + " Respond in JSON."

    monkeypatch.setattr(data_utils, "qwen4_chat_encoder", lambda tokenizer: object())
    sample = data_utils.process_raw_sample(
        {"text": "question", "extra_info": {"conversation_id": "original"}},
        Tokenizer(),
        None,
        metadata_key="extra_info",
        apply_chat_template=True,
        apply_chat_template_kwargs={"enable_thinking": True},
        custom_prompt_func=custom_prompt,
    )

    assert sample.metadata["conversation_id"] == "updated"
    assert sample.prompt == "question Respond in JSON."
    assert sample.prompt_token_ids == [*b"question Respond in JSON.", 256]


@pytest.mark.parametrize(
    ("effort", "enabled", "expected_effort"),
    [("high", False, None), ("off", True, None), ("low", True, "low")],
)
def test_chat_template_sample_switch_keeps_only_compatible_inherited_effort(effort, enabled, expected_effort):
    kwargs = merge_chat_template_kwargs(
        {"reasoning_effort": effort}, {"thinking": enabled}, thinking_key="enable_thinking"
    )
    assert kwargs["enable_thinking"] is enabled
    assert kwargs.get("reasoning_effort") == expected_effort


def test_length_filters_use_native_ids_instead_of_rendered_text():
    native = Sample(prompt="short", prompt_token_ids=list(range(31)))
    plain = Sample(prompt="ok", metadata={"prompt_token_ids": None})

    assert not data_utils.check_sample_length(native, tokenize_characters, None, 30)
    assert data_utils.check_sample_length(native, tokenize_characters, None, 31)
    assert data_utils.filter_long_prompts([native, plain], tokenize_characters, None, 30) == [plain]


def _write_jsonl(path, texts):
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        ("@[1:3]", ["row-1", "row-2"]),
        ("@[-2:]", ["row-3", "row-4"]),
        ("@[:-1]", ["row-0", "row-1", "row-2", "row-3"]),
        ("@[-3:-1]", ["row-2", "row-3"]),
    ],
)
def test_read_file_applies_negative_row_slices(tmp_path, suffix, expected):
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [f"row-{i}" for i in range(5)])

    assert [row["text"] for row in data_utils.read_file(f"{path}{suffix}")] == expected


def test_read_file_applies_negative_row_slices_to_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.Table.from_pylist([{"text": f"row-{i}"} for i in range(5)]), path)

    assert [row["text"] for row in data_utils.read_file(f"{path}@[-2:]")] == ["row-3", "row-4"]


def test_read_file_applies_negative_outer_slice_across_files(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    _write_jsonl(first, [f"row-{i}" for i in range(5)])
    _write_jsonl(second, [f"other-{i}" for i in range(3)])

    rows = data_utils.read_file(f"[{first}, {second}]@[-2:]")

    assert [row["text"] for row in rows] == ["other-1", "other-2"]


def test_read_file_applies_negative_per_file_slice(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    _write_jsonl(first, [f"row-{i}" for i in range(5)])
    _write_jsonl(second, [f"other-{i}" for i in range(3)])

    rows = data_utils.read_file(f"[{first}@[-1:], {second}]@[0:2]")

    assert [row["text"] for row in rows] == ["row-4", "other-0"]


def test_read_file_matches_streaming_reader_for_negative_slices(tmp_path):
    from relax.utils.data.streaming_dataset import StreamingReader

    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [f"row-{i}" for i in range(5)])

    for suffix in ("@[1:3]", "@[-2:]", "@[:-1]", "@[-3:-1]"):
        reader = StreamingReader(f"{path}{suffix}")
        streaming = [reader[index]["text"] for index in range(len(reader))]

        assert [row["text"] for row in data_utils.read_file(f"{path}{suffix}")] == streaming


def test_dataset_accepts_negative_row_slices(tmp_path, monkeypatch):
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [f"row-{i}" for i in range(5)])
    monkeypatch.setattr(Dataset, "_process_data", lambda self, row: Sample(prompt=row["text"]))

    dataset = Dataset(f"{path}@[-2:]", tokenize_characters, object(), None)

    assert [sample.prompt for sample in dataset.samples] == ["row-3", "row-4"]


def test_apply_row_slice_keeps_non_negative_bounds_lazy():
    assert list(data_utils._apply_row_slice(itertools.count(), slice(0, 3))) == [0, 1, 2]
