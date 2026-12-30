# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for the prompt-data based SFT streaming dataset."""

import asyncio
import json
import sys
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from relax.engine.sft.data_state import restore_data_state, save_data_state
from relax.engine.sft.dataset import streaming as streaming_module
from relax.engine.sft.dataset.streaming import (
    ProcessedSample,
    SFTMultimodalContractError,
    SFTStreamingDataset,
    _canonicalize_messages,
    _expand_loss_mask_via_alignment,
    pack_samples_for_tq,
)
from relax.utils.data.processor_pool import MediaLoadError
from relax.utils.utils import dict_to_tensordict


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


@pytest.mark.parametrize(
    ("role", "flags", "expected"),
    [
        ("assistant", {"step_loss_mask": 0}, False),
        ("assistant", {"step_loss_mask": 1}, True),
        ("assistant", {"step_loss_mask": None}, True),
        ("assistant", {"step_loss_mask": 0, "loss": True}, True),
        ("assistant", {"step_loss_mask": 1, "loss": False}, False),
        ("assistant", {"step_loss_mask": 0, "loss": False, "learn": True}, True),
        ("assistant", {"step_loss_mask": 1, "loss": True, "learn": False}, False),
        ("function_call", {"step_loss_mask": 0}, False),
        ("function_call", {"step_loss_mask": 1}, True),
        ("user", {"step_loss_mask": 0}, False),
        ("user", {"step_loss_mask": 1}, False),
        ("tool", {"step_loss_mask": 0}, False),
        ("tool", {"step_loss_mask": 1}, False),
        ("system", {"step_loss_mask": 1}, False),
    ],
)
def test_step_loss_mask_excludes_turns_without_overriding_explicit_flags(role, flags, expected):
    assert streaming_module._resolve_learn_flag(flags, role) is expected


def test_canonicalize_preserves_excluded_step_context_and_independent_reasoning():
    raw = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "Excluded", "reasoning_content": "Context reasoning", "step_loss_mask": 0},
        {"role": "assistant", "content": "Learned", "reasoning_content": "Learned reasoning"},
    ]
    original = deepcopy(raw)
    messages = _canonicalize_messages(raw, require_response=True)
    assert not messages[1].learn
    assert messages[1].content == "Excluded"
    assert messages[1].reasoning_content == "Context reasoning"
    assert messages[2].learn
    assert messages[2].reasoning_content == "Learned reasoning"
    assert raw == original


def test_canonicalize_rejects_all_step_masked_training_response():
    with pytest.raises(ValueError, match="no assistant/function_call response tokens"):
        _canonicalize_messages(
            [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "step_loss_mask": 0}],
            require_response=True,
        )


def test_archived_recipe_key_map_preserves_legacy_supervision_and_explicit_flags():
    raw = [
        {"role": "user", "content": "Q", "step_loss_mask": 0},
        {"role": "assistant", "content": "Legacy target", "step_loss_mask": 0},
        {"role": "assistant", "content": "Excluded", "step_loss_mask": 0, "learn": False},
        {"role": "assistant", "content": "Also excluded", "step_loss_mask": 0, "loss": False},
        {"role": "tool_call", "content": '{"name":"lookup","arguments":{}}', "step_loss_mask": 0, "loss": True},
    ]
    original = deepcopy(raw)
    mapped = streaming_module.apply_conversation_key_map(
        raw, {"tool_call": "assistant", "step_loss_mask": "legacy_step_loss_mask"}
    )
    messages = _canonicalize_messages(mapped, require_response=True)
    assert [message.learn for message in messages] == [False, True, False, False, True]
    assert messages[-1].role == "assistant"
    assert raw == original
    assert all("step_loss_mask" not in message for message in mapped)


def test_restrict_training_size_excludes_held_out_tail_from_every_epoch(tmp_path):
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"messages": []} for _ in range(10)])
    dataset = SFTStreamingDataset(path=str(path), prefetch_max_cached=0, seed=7)

    dataset.restrict_training_size(8)
    dataset.shuffle(0)
    indices, crossed_epoch = dataset.index_manager.get_next_indices(24)

    assert crossed_epoch is True
    assert set(indices) == set(range(8))
    assert all(index < 8 for index in indices)
    assert len(dataset) == 10


def test_restrict_training_indices_shuffles_only_physical_row_ids_and_resumes(tmp_path):
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"messages": []} for _ in range(10)])
    train_indices = (0, 2, 5, 7, 9)

    uninterrupted = SFTStreamingDataset(path=str(path), prefetch_max_cached=0, seed=7)
    uninterrupted.restrict_training_indices(train_indices)
    uninterrupted.shuffle(0)
    uninterrupted.index_manager.get_next_indices(7)
    expected, _ = uninterrupted.index_manager.get_next_indices(8)

    resumed = SFTStreamingDataset(path=str(path), prefetch_max_cached=0, seed=7)
    resumed.restrict_training_indices(train_indices)
    resumed.shuffle(1, position=2)
    actual, crossed_epoch = resumed.index_manager.get_next_indices(8)

    assert actual == expected
    assert crossed_epoch is True
    assert set(actual).issubset(train_indices)


def test_restrict_training_indices_prefetches_physical_row_ids(tmp_path):
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"messages": []} for _ in range(10)])
    train_indices = (0, 2, 5, 7, 9)
    dataset = SFTStreamingDataset(path=str(path), prefetch_max_cached=0, seed=7)
    dataset._prefetch = MagicMock()

    dataset.restrict_training_indices(train_indices)
    dataset.shuffle(0)

    prefetched_indices = dataset._prefetch.set_index_order.call_args.args[0]
    assert set(prefetched_indices) == set(train_indices)
    assert len(prefetched_indices) == len(train_indices)


@pytest.mark.parametrize("indices", [(), (1, 1), (0, 10)])
def test_restrict_training_indices_rejects_invalid_row_ids(tmp_path, indices):
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"messages": []} for _ in range(10)])
    dataset = SFTStreamingDataset(path=str(path), prefetch_max_cached=0)

    with pytest.raises(ValueError):
        dataset.restrict_training_indices(indices)


def test_get_batch_by_indices_preserves_requested_physical_order(tmp_path):
    path = tmp_path / "rows.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": f"Q{index}"},
                    {"role": "assistant", "content": f"A{index}"},
                ]
            }
            for index in range(6)
        ],
    )
    dataset = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        prompt_key="messages",
        prefetch_max_cached=0,
    )

    samples = dataset.get_batch_by_indices((4, 1, 5))

    assert [sample.source_idx for sample in samples] == [4, 1, 5]


@pytest.mark.parametrize(
    ("template_suffix", "expected_stop", "generation_stops"),
    [("", 4, [5, 4]), (" [TURN_END]", 5, [5, 4]), (" [EOS]", 3, None), ("", None, [5, 4])],
)
def test_streaming_sft_completion_stop_is_glm_specific(tmp_path, template_suffix, expected_stop, generation_stops):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from relax.utils.sft_utils import align_loss_mask_for_sft, compute_sft_response_chunk

    vocabulary = {
        "[UNK]": 0,
        "Q": 1,
        "A": 2,
        "[EOS]": 3,
        "[MSG_END]": 4,
        "[TURN_END]": 5,
        "<|user|>": 6,
        "<|assistant|>": 7,
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens(["<|user|>", "<|assistant|>"])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]")
    tokenizer.name_or_path = str(tmp_path)
    tokenizer.chat_template = "{{ messages[0].content }} {% generation %}{{ messages[1].content }}{% endgeneration %}"
    if expected_stop is not None:
        tokenizer.chat_template = "<|user|>" + tokenizer.chat_template.replace(
            "{% generation %}", "<|assistant|>{% generation %}"
        )
        tokenizer.chat_template += template_suffix
    (tmp_path / "config.json").write_text('{"eos_token_id": 4}')
    if generation_stops is not None:
        (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": generation_stops}))
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}])
    dataset = SFTStreamingDataset(str(path), tokenizer=tokenizer, prompt_key="messages", prefetch_max_cached=0)

    [sample] = dataset.get_batch_by_indices([0])

    assert sample.tokens.tolist() == ([1, 2] if expected_stop is None else [6, 1, 7, 2, expected_stop])
    _, labels = compute_sft_response_chunk(
        torch.zeros((sample.total_length, 1)), sample.tokens, 0, sample.total_length
    )
    expected_labels = [2] if expected_stop is None else [2, expected_stop]
    assert labels[align_loss_mask_for_sft(sample.loss_mask).bool()].tolist() == expected_labels


@pytest.mark.parametrize(
    ("generation_marker", "template_kwargs", "expected_tokens", "expected_mask"),
    [
        (True, {"truncation": True, "max_length": 3}, [4, 1, 3], [0, 0, 0]),
        (True, {"truncation": True, "max_length": 5}, [4, 1, 3, 5, 2], [0, 0, 0, 0, 1]),
        (True, {"truncation": True, "max_length": 7}, [4, 1, 3, 5, 2, 2, 3], [0, 0, 0, 0, 1, 1, 1]),
        (True, {"truncation": None, "max_length": 3}, [4, 1, 3], [0, 0, 0]),
        (True, {"max_length": 3}, [4, 1, 3, 5, 2, 2, 3], [0, 0, 0, 0, 1, 1, 1]),
        (False, {"truncation": True, "max_length": 5}, [4, 1, 3, 5, 2], [0, 0, 0, 0, 1]),
    ],
)
def test_streaming_sft_preserves_native_truncated_completion(
    tmp_path, generation_marker, template_kwargs, expected_tokens, expected_mask
):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    vocabulary = {"[UNK]": 0, "Q": 1, "A": 2, "[EOS]": 3, "<|user|>": 4, "<|assistant|>": 5}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens(["<|user|>", "<|assistant|>"])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]")
    answer = "{{ messages[1].content }}"
    if generation_marker:
        answer = "{% generation %}" + answer + "{% endgeneration %}"
    tokenizer.chat_template = "<|user|>{{ messages[0].content }} [EOS] <|assistant|>" + answer + " [EOS]"
    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A A"}]}])
    dataset = SFTStreamingDataset(
        str(path),
        tokenizer=tokenizer,
        prompt_key="messages",
        prefetch_max_cached=0,
        apply_chat_template_kwargs=template_kwargs,
    )
    [sample] = dataset.get_batch_by_indices([0])
    assert sample.tokens.tolist() == expected_tokens
    assert sample.loss_mask.tolist() == expected_mask


@pytest.mark.parametrize(
    ("native_handoff", "declares_handoff"),
    [(False, True), (True, True), (False, False)],
)
def test_streaming_sft_supervises_terminal_glm_tool_group_handoff(tmp_path, native_handoff, declares_handoff):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from relax.utils.sft_utils import align_loss_mask_for_sft, compute_sft_response_chunk

    markers = [
        "<|endoftext|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ]
    vocabulary = {text: i for i, text in enumerate(("[UNK]", "Q", "alpha", "beta", *markers))}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens(markers)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>")
    tokenizer.name_or_path = str(tmp_path)
    tokenizer.chat_template = """
        {{- '<|user|>' + messages[0].content + '<|assistant|><think></think>' -}}
        {%- for call in messages[1].tool_calls -%}
            {{- '<tool_call>' + call.function.name + '</tool_call>' -}}
        {%- endfor -%}
    """
    if native_handoff:
        tokenizer.chat_template += "{{- '<|observation|>' -}}"
    eos_ids = [vocabulary["<|endoftext|>"], vocabulary["<|user|>"]]
    if declares_handoff:
        eos_ids.append(vocabulary["<|observation|>"])
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": eos_ids}))
    path = tmp_path / "rows.jsonl"
    tool_calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("alpha", "beta")]
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "", "tool_calls": tool_calls},
                ]
            }
        ],
    )
    dataset = SFTStreamingDataset(str(path), tokenizer=tokenizer, prompt_key="messages", prefetch_max_cached=0)

    [sample] = dataset.get_batch_by_indices([0])

    expected = ["</think>", "<tool_call>", "alpha", "</tool_call>", "<tool_call>", "beta", "</tool_call>"]
    if declares_handoff:
        expected.append("<|observation|>")
    assert sample.tokens.tolist() == [
        vocabulary[token] for token in ("<|user|>", "Q", "<|assistant|>", "<think>", *expected)
    ]
    _, labels = compute_sft_response_chunk(
        torch.zeros((sample.total_length, 1)), sample.tokens, 0, sample.total_length
    )
    assert labels[align_loss_mask_for_sft(sample.loss_mask).bool()].tolist() == [
        vocabulary[token] for token in expected
    ]


def test_yaml_sft_source_ids_survive_reordering_and_tq(tmp_path):
    for name in ("a", "b"):
        _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": name}]}],
        )
    mixture = tmp_path / "mixture.yaml"
    mixture.write_text("datasets:\n  a: a.jsonl\n  b: b.jsonl\n")
    dataset = SFTStreamingDataset(
        str(mixture), tokenizer=_FakeTokenizer(), prompt_key="messages", prefetch_max_cached=0
    )
    samples = dataset.get_batch_by_indices([1, 0, 1])
    assert [(s.source_idx, s.dataset_id) for s in samples] == [(1, 1), (0, 0), (1, 1)]
    td = dict_to_tensordict(pack_samples_for_tq(samples), batch_size=len(samples))
    assert td["dataset_ids"].dtype == torch.long
    assert td["dataset_ids"].tolist() == [1, 0, 1]
    assert pack_samples_for_tq(samples[:1])["dataset_ids"] == [1]
    samples[0].dataset_id = None
    with pytest.raises(ValueError, match="every sample"):
        pack_samples_for_tq(samples)


class _FakeTokenizer:
    """Minimal tokenizer with generation-mask chat-template support."""

    chat_template = "{% generation %}assistant{% endgeneration %}"

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        tokenize=True,
        return_tensors=None,
        return_dict=False,
        return_assistant_tokens_mask=False,
        **kwargs,
    ):
        ids: list[int] = []
        masks: list[int] = []
        rendered_parts: list[str] = []
        next_id = 1
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                text = "".join(part.get("text", "") for part in content if part.get("type") == "text")
            else:
                text = content
            rendered_parts.append(text)
            n = max(1, len(text))
            ids.extend(range(next_id, next_id + n))
            masks.extend([1 if message["role"] in ("assistant", "function_call") else 0] * n)
            next_id += n
        if not tokenize:
            return "".join(rendered_parts)
        input_ids = torch.tensor([ids], dtype=torch.long)
        if return_assistant_tokens_mask:
            return {"input_ids": input_ids, "assistant_masks": [masks]}
        return input_ids


def test_streaming_dataset_reads_prompt_data_messages(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "Answer"},
                ]
            }
        ],
    )

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys=None,
        seed=42,
        prefetch_max_cached=0,
    )

    ds.shuffle(0)
    samples, crossed = ds.get_batch(1)

    assert crossed is False
    assert len(samples) == 1
    assert samples[0].loss_mask.sum().item() == len("Answer")
    assert samples[0].source_idx == 0
    ds.stop()


def test_pack_samples_for_tq_marks_samples_as_sft(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "A"},
                ]
            }
        ],
    )

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys=None,
        seed=42,
        prefetch_max_cached=0,
    )

    ds.shuffle(0)
    samples, _ = ds.get_batch(1)
    batch = pack_samples_for_tq(samples)

    assert batch is not None
    assert batch["response_lengths"] == batch["total_lengths"]
    assert batch["response_lengths"][0] == batch["tokens"][0].numel()
    assert int(batch["loss_masks"][0].sum().item()) == len("A")
    ds.stop()


def _extract_row_metric_groups(row):
    if row.get("domain_id") is None:
        return {}
    return {"domain": {7: "math"}[row["domain_id"]], "channel": row["details"]["mode"]}


def test_metadata_extractor_reads_raw_row_and_loads_once(tmp_path, monkeypatch):
    from relax.utils import misc
    from relax.utils.training.metadata_metrics import decode_metadata_groups

    path = tmp_path / "mixed.jsonl"
    rows = [
        {
            "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
            "domain_id": value,
            "details": {"mode": "think"},
            "metadata": {"domain": 999},
        }
        for value in (7, None)
    ]
    _write_jsonl(path, rows)
    loader = MagicMock(wraps=misc.load_function)
    monkeypatch.setattr(misc, "load_function", loader)
    config = {"extractor": f"{__name__}._extract_row_metric_groups"}
    ds = SFTStreamingDataset(
        str(path), tokenizer=_FakeTokenizer(), prompt_key="messages", prefetch_max_cached=0, metric_groups=config
    )
    try:
        samples, _ = ds.get_batch(2)
        labels = decode_metadata_groups([sample.metric_groups for sample in samples])
        assert dict(zip([sample.source_idx for sample in samples], labels, strict=True)) == {
            0: {"domain": "math", "channel": "think"},
            1: {},
        }
        loader.assert_called_once_with(config["extractor"])
    finally:
        ds.stop()


@pytest.mark.parametrize("training_mode", ["sft", "cpt"])
def test_metadata_groups_survive_mixed_shard_processing_and_compact_transport(tmp_path, training_mode):
    from relax.engine.sft.dataset.tq_payload import compact_sft_text_payload, restore_sft_text_rows
    from relax.utils.training.metadata_metrics import METADATA_GROUP_FIELD, decode_metadata_groups
    from tests.cpu.engine.sft.dataset.test_cpt import TextTokenizer

    path = tmp_path / "mixed.jsonl"
    metadata = [{"domain": "数学/代数", "channel": "think"}, {"domain": "code"}, {}]
    rows = [
        dict(
            messages=[{"role": "user", "content": "Q"}, {"role": "assistant", "content": "Answer"}],
            text="Training text",
            tags=labels,
        )
        for labels in metadata
    ]
    _write_jsonl(path, rows)
    options = dict(
        path=str(path),
        tokenizer=TextTokenizer() if training_mode == "cpt" else _FakeTokenizer(),
        prompt_key="text" if training_mode == "cpt" else "messages",
        metadata_key="tags",
        training_mode=training_mode,
        prefetch_max_cached=0,
    )
    ds = SFTStreamingDataset(**options, metric_groups={"fields": ["domain", "channel"]})
    ungrouped_ds = SFTStreamingDataset(**options)
    try:
        samples = [ds._process_one(i) for i in range(3)]
        batch = pack_samples_for_tq(samples)
        compact = compact_sft_text_payload(batch)
        assert compact is not None  # Group metadata must keep the text fast path.
        restored = restore_sft_text_rows(dict(compact.items()))
        assert decode_metadata_groups(list(restored[METADATA_GROUP_FIELD].unbind(0))) == metadata
        ungrouped = [ungrouped_ds._process_one(i) for i in range(3)]
        assert METADATA_GROUP_FIELD not in pack_samples_for_tq(ungrouped)
        for before, after in zip(ungrouped, samples, strict=True):
            torch.testing.assert_close(before.tokens, after.tokens, rtol=0, atol=0)
            torch.testing.assert_close(before.loss_mask, after.loss_mask, rtol=0, atol=0)
    finally:
        ds.stop()
        ungrouped_ds.stop()


def _make_classification_dataset(
    path: Path,
    *,
    problem_type: str = "single_label_classification",
    num_labels: int = 3,
    capacity: int | None = None,
) -> SFTStreamingDataset:
    return SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=capacity,
        prompt_key="messages",
        label_key="label",
        multimodal_keys=None,
        seed=42,
        prefetch_max_cached=0,
        oversize_strategy="truncate_right",
        task_type="seq_cls",
        num_labels=num_labels,
        problem_type=problem_type,
        classification_sentinel_token_id=99,
        require_response=False,
    )


def test_streaming_dataset_builds_single_label_classification_sample(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": "Question"}], "label": 2}])
    ds = _make_classification_dataset(path)

    sample = ds.get_batch_in_order(0, 1)[0]
    batch = pack_samples_for_tq([sample])

    assert sample.tokens[-1].item() == 99
    assert sample.loss_mask.tolist() == [1]
    assert sample.classification_label.item() == 2
    assert batch["response_lengths"] == [1]
    assert batch["classification_labels"] == [2]
    ds.stop()


def test_streaming_dataset_builds_multimodal_classification_sample(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Classify this image."},
                            {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
                        ],
                    }
                ],
                "images": [],
                "label": 2,
            }
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=MagicMock(),
        capacity=None,
        prompt_key="messages",
        label_key="label",
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
        task_type="seq_cls",
        num_labels=3,
        problem_type="single_label_classification",
        classification_sentinel_token_id=99,
        require_response=False,
    )
    mm_inputs = {
        "pixel_values": torch.zeros(1, 3, 2, 2),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "image_spans": torch.tensor([[1, 1]]),
    }

    with (
        patch("relax.engine.sft.dataset.streaming.render_to_text", return_value="rendered multimodal prompt"),
        patch(
            "relax.engine.sft.dataset.streaming.preprocess_multimodal",
            return_value=([10, 11, 12], mm_inputs),
        ),
    ):
        sample = ds.get_batch_in_order(0, 1)[0]
    batch = pack_samples_for_tq([sample], force_multimodal_field=True)

    assert sample.tokens.tolist() == [10, 11, 12, 99]
    assert sample.loss_mask.tolist() == [1]
    assert sample.classification_label.item() == 2
    assert sample.multimodal_train_inputs is mm_inputs
    assert batch["classification_labels"] == [2]
    assert batch["multimodal_train_inputs"] == [mm_inputs]
    ds.stop()


def test_streaming_dataset_builds_dense_multi_label_targets(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": "Question"}], "label": [0, 2]}])
    ds = _make_classification_dataset(
        path,
        problem_type="multi_label_classification",
        num_labels=4,
    )

    sample = ds.get_batch_in_order(0, 1)[0]
    batch = pack_samples_for_tq([sample], sample_weights=[1.0])

    assert sample.classification_label.tolist() == [1.0, 0.0, 1.0, 0.0]
    assert batch["classification_labels"] == [[1.0, 0.0, 1.0, 0.0]]
    assert batch["sample_weights"] == [1.0]
    ds.stop()


def test_streaming_dataset_truncates_prompt_but_preserves_classification_sentinel(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": "long prompt"}], "label": 1}])
    ds = _make_classification_dataset(path, capacity=5)

    sample = ds.get_batch_in_order(0, 1)[0]

    assert sample.total_length == 5
    assert sample.tokens[-1].item() == 99
    assert sample.loss_mask.tolist() == [1]
    ds.stop()


@pytest.mark.parametrize(
    ("label", "problem_type", "match"),
    [
        (True, "single_label_classification", "requires an integer label"),
        (3, "single_label_classification", "expected 0 <= label < 3"),
        ([0, 0], "multi_label_classification", "duplicate indices"),
        ([3], "multi_label_classification", "expected 0 <= index < 3"),
    ],
)
def test_streaming_dataset_rejects_invalid_classification_labels(
    tmp_path: Path,
    label,
    problem_type: str,
    match: str,
):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": "Question"}], "label": label}])
    ds = _make_classification_dataset(path, problem_type=problem_type)

    with pytest.raises((TypeError, ValueError), match=match):
        ds.get_batch_in_order(0, 1)
    ds.stop()


class _CountingReader:
    """Reader wrapper that counts ``__getitem__`` calls without changing
    behaviour."""

    def __init__(self, inner):
        self._inner = inner
        self.count = 0

    def __len__(self):
        return len(self._inner)

    def __getitem__(self, idx):
        self.count += 1
        return self._inner[idx]


def test_render_one_reads_reader_once_for_seq_cls(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": "Question"}], "label": 1}])
    ds = _make_classification_dataset(path)
    counting = _CountingReader(ds.reader)
    ds.reader = counting

    rendered = ds._render_one(0)

    assert rendered is not None
    assert rendered.classification_label.item() == 1
    assert counting.count == 1
    ds.stop()


def test_render_one_reads_reader_once_for_causal_lm(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "A"},
                ]
            }
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys=None,
        seed=42,
        prefetch_max_cached=0,
    )
    counting = _CountingReader(ds.reader)
    ds.reader = counting

    rendered = ds._render_one(0)

    assert rendered is not None
    assert rendered.classification_label is None
    assert counting.count == 1
    ds.stop()


def _make_text_only_sample() -> ProcessedSample:
    """A ProcessedSample with no multimodal inputs (text-only)."""
    return ProcessedSample(
        tokens=torch.tensor([1, 2, 3], dtype=torch.long),
        loss_mask=torch.tensor([0, 1, 1], dtype=torch.long),
        total_length=3,
        multimodal_train_inputs=None,
        source_idx=0,
    )


def test_pack_samples_for_tq_omits_multimodal_field_for_text_only_batch():
    # Default behaviour: an all-text batch carries no multimodal key.
    sample = _make_text_only_sample()
    batch = pack_samples_for_tq([sample])

    assert batch is not None
    assert batch["tokens"][0] is sample.tokens
    assert batch["loss_masks"][0] is sample.loss_mask
    assert "multimodal_train_inputs" not in batch


def test_dict_to_tensordict_preserves_tensor_list_as_nested_tensor():
    batch = {
        "tokens": [torch.tensor([1, 2, 3]), torch.tensor([4, 5])],
        "loss_masks": [torch.tensor([0, 1, 1]), torch.tensor([1, 1])],
        "total_lengths": [3, 2],
        "response_lengths": [3, 2],
    }

    td = dict_to_tensordict(batch, batch_size=2)

    assert td["tokens"].is_nested
    assert td["loss_masks"].is_nested
    assert [tensor.tolist() for tensor in td["tokens"]] == [[1, 2, 3], [4, 5]]
    assert [tensor.tolist() for tensor in td["loss_masks"]] == [[0, 1, 1], [1, 1]]
    assert td["total_lengths"].tolist() == [3, 2]


def test_pack_samples_for_tq_forces_multimodal_field_for_text_only_batch():
    # A VL run (multimodal_keys configured) must always emit the field so the
    # consumer's fixed TQ field list stays satisfied even for text-only batches.
    batch = pack_samples_for_tq([_make_text_only_sample()], force_multimodal_field=True)

    assert batch is not None
    assert "multimodal_train_inputs" in batch
    assert batch["multimodal_train_inputs"] == [None]


def test_pack_samples_for_tq_forces_image_refs_field_for_text_only_batch():
    from relax.utils.data.image_refs import SFT_IMAGE_REFS_FIELD

    batch = pack_samples_for_tq([_make_text_only_sample()], force_image_refs_field=True)

    assert batch is not None
    assert batch[SFT_IMAGE_REFS_FIELD] == [None]
    payload = dict_to_tensordict(batch, batch_size=1)
    assert list(payload[SFT_IMAGE_REFS_FIELD]) == [None]


def test_streaming_dataset_builds_messages_from_prompt_and_label_keys(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"prompt": "What is 2+2?", "answer": "4"}])

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="prompt",
        label_key="answer",
        multimodal_keys=None,
        seed=42,
        prefetch_max_cached=0,
    )

    ds.shuffle(0)
    samples, _ = ds.get_batch(1)

    assert len(samples) == 1
    assert samples[0].loss_mask.sum().item() == len("4")
    ds.stop()


def test_streaming_dataset_rejects_messages_when_label_key_is_set(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "A"},
                ],
                "answer": "extra",
            }
        ],
    )

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key="answer",
        multimodal_keys=None,
        seed=42,
        prefetch_max_cached=0,
    )

    with pytest.raises(TypeError, match="--label-key is set"):
        ds.get_canonical_sample(0)
    ds.stop()


def test_streaming_dataset_rejects_prompt_string_without_label_key(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"prompt": "No label"}])

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="prompt",
        label_key=None,
        multimodal_keys=None,
        seed=42,
        prefetch_max_cached=0,
    )

    with pytest.raises(TypeError, match="--label-key is not set"):
        ds.get_canonical_sample(0)
    ds.stop()


def test_streaming_dataset_collects_inline_structured_image_url(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "_sample_id": "inline-image-url",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe the image."},
                            {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
                        ],
                    },
                    {"role": "assistant", "content": "Answer"},
                ],
                "images": [],
            }
        ],
    )

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
    )

    sample = ds.get_canonical_sample(0)

    assert sample.images == ["https://example.test/image.png"]
    assert sample.messages[0].content[1] == {
        "type": "image",
        "image": "https://example.test/image.png",
    }
    ds.stop()


@pytest.mark.parametrize(
    ("messages", "expected_images"),
    [
        (
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.test/inline.png"}},
                    ],
                },
                {"role": "user", "content": "<image>\nDescribe both images."},
                {"role": "assistant", "content": "Answer"},
            ],
            ["https://example.test/inline.png", "/data/top-level.png"],
        ),
        (
            [
                {"role": "user", "content": "<image>\nFirst image."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.test/inline.png"}},
                    ],
                },
                {"role": "assistant", "content": "Answer"},
            ],
            ["/data/top-level.png", "https://example.test/inline.png"],
        ),
    ],
)
def test_streaming_dataset_preserves_mixed_inline_and_top_level_image_order(
    tmp_path: Path,
    messages: list[dict],
    expected_images: list[str],
):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, [{"messages": messages, "images": ["/data/top-level.png"]}])
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
    )

    sample = ds.get_canonical_sample(0)

    assert sample.images == expected_images
    ds.stop()


def test_streaming_dataset_preserves_repeated_inline_image_url(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    image_url = "https://example.test/repeated.png"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    },
                    {"role": "assistant", "content": "Answer"},
                ],
                "images": [],
            }
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
    )

    sample = ds.get_canonical_sample(0)

    assert sample.images == [image_url, image_url]
    ds.stop()


@pytest.mark.parametrize("image_url", [{"url": 123}, {"url": ""}, ""])
def test_streaming_dataset_rejects_malformed_inline_image_url(tmp_path: Path, image_url):
    path = tmp_path / "train.jsonl"
    rows = _invalid_image_url_rows()
    rows[0]["messages"][0]["content"][1]["image_url"] = image_url
    _write_jsonl(path, rows[:1])
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
    )

    with pytest.raises(SFTMultimodalContractError, match="top_level_required_count"):
        ds.get_canonical_sample(0)
    ds.stop()


def _invalid_image_url_rows() -> list[dict]:
    return [
        {
            "_sample_id": "invalid-image-url",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe the image."},
                        {"type": "image_url", "image_url": {}},
                    ],
                },
                {"role": "assistant", "content": "Bad sample"},
            ],
            "images": [],
        },
        {
            "_sample_id": "text-only",
            "messages": [
                {"role": "user", "content": "Text question"},
                {"role": "assistant", "content": "Good sample"},
            ],
            "images": [],
        },
    ]


def _media_fetch_rows() -> list[dict]:
    return [
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe the image."},
                        {"type": "image_url", "image_url": {"url": f"https://example.test/{idx}.png"}},
                    ],
                },
                {"role": "assistant", "content": f"Answer {idx}"},
            ],
            "images": [],
        }
        for idx in range(2)
    ]


@pytest.mark.parametrize("saved,compatible,incompatible", [(0, 8, 4), (4, 4, 5)])
def test_resume_checks_only_effective_sample_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: int, compatible: int, incompatible: int
) -> None:
    path = tmp_path / "train.jsonl"
    rows = [
        {"input": [{"role": "user", "content": text}, {"role": "assistant", "content": "A"}]} for text in ("Q", "long")
    ]
    _write_jsonl(path, rows)
    args = SimpleNamespace(save=str(tmp_path), load=str(tmp_path), max_tokens_per_gpu=8, sft_oversize_strategy="skip")

    def dataset(limit: int) -> SFTStreamingDataset:
        monkeypatch.setenv("RELAX_SFT_MAX_SAMPLE_TOKENS", str(limit))
        return SFTStreamingDataset(
            str(path), tokenizer=_FakeTokenizer(), capacity=8, oversize_strategy="skip", prefetch_max_cached=0
        )

    original = dataset(saved)
    original.shuffle(0)
    samples, _ = original.get_batch(1)
    save_data_state(args, original, 1, len(original), samples)
    restored = dataset(compatible)
    restore_data_state(args, restored, 1, len(restored))
    assert restored.get_batch(1)[0][0].source_idx == original.get_batch(1)[0][0].source_idx

    # The five-token row switches between accepted and skipped at this boundary.
    with pytest.raises(ValueError, match="configuration"):
        restore_data_state(args, dataset(incompatible), 1, len(original))


def test_streaming_dataset_skips_expanded_sample_above_context_with_larger_budget(tmp_path: Path, monkeypatch):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, _media_fetch_rows())
    monkeypatch.setenv("RELAX_SFT_MAX_SAMPLE_TOKENS", "4")
    # The image processor expands a single placeholder to three or two tokens.
    monkeypatch.setattr(
        streaming_module,
        "render_for_training",
        lambda *args, **kwargs: (torch.tensor([1, 99, 2]), torch.tensor([0, 0, 1]), None),
    )

    def preprocess(sample, **kwargs):
        ids = [1, 99, 99, 99, 2] if sample.metadata["row_index"] == 0 else [1, 99, 99, 2]
        return ids, {"pixel_values": torch.zeros(1, 3, 2, 2)}

    monkeypatch.setattr(streaming_module, "preprocess_multimodal", preprocess)
    ds = SFTStreamingDataset(
        str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=MagicMock(),
        prompt_key="messages",
        multimodal_keys={"image": "images"},
        pad_token_ids={99},
        capacity=8,
        oversize_strategy="skip",
        prefetch_max_cached=0,
    )
    try:
        rows = ds.get_batch_by_indices([0, 1])
        assert [row.source_idx for row in rows] == [1]
        assert rows[0].loss_mask.tolist() == [0, 0, 0, 1]
    finally:
        ds.stop()


def test_streaming_dataset_invalid_multimodal_defaults_to_error(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, _invalid_image_url_rows()[:1])
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=0,
        prefetch_max_cached=0,
    )
    ds.shuffle(0)

    try:
        with pytest.raises(SFTMultimodalContractError, match="sample idx=0, sample_id='invalid-image-url'"):
            ds.get_batch(1)
    finally:
        ds.stop()


def test_streaming_dataset_media_fetch_error_defaults_to_error(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, _media_fetch_rows()[:1])
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=MagicMock(),
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=0,
        prefetch_max_cached=0,
    )
    ds.shuffle(0)

    try:
        with (
            patch("relax.engine.sft.dataset.streaming.render_to_text", return_value="rendered prompt"),
            patch(
                "relax.engine.sft.dataset.streaming.preprocess_multimodal",
                side_effect=RuntimeError("429 Too Many Requests"),
            ),
            pytest.raises(RuntimeError, match="429 Too Many Requests"),
        ):
            ds.get_batch(1)
    finally:
        ds.stop()


class _MissingMediaPool:
    """Stands in for ProcessorPool when the media file cannot be read.

    The load now happens inside the pool worker, so an unreadable file comes
    back as a MediaLoadError from the future; the dataset maps that to its
    invalid-multimodal skip policy.
    """

    class _Executor:
        def submit(self, _fn, *_args, **_kwargs):
            # A real Future: the async path goes through loop.run_in_executor.
            future = Future()
            future.set_exception(MediaLoadError("failed to load image position=0: '/data/missing.png'"))
            return future

    def __init__(self):
        self.executor = self._Executor()


@pytest.mark.parametrize("batch_mode", ["inline", "async", "prefetch"])
def test_streaming_dataset_media_fetch_error_skip_refills_batch(tmp_path: Path, caplog, batch_mode: str):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, _media_fetch_rows())
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=MagicMock(),
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=0,
        prefetch_max_cached=4 if batch_mode == "prefetch" else 0,
        prefetch_chunk_size=1,
        prefetch_num_workers=1,
        invalid_multimodal_strategy="skip",
    )

    def _preprocess(sample, **_kwargs):
        if sample.metadata["row_index"] == 0:
            raise RuntimeError("429 Too Many Requests")
        return None, None

    async def _preprocess_async(sample, **_kwargs):
        return _preprocess(sample)

    with (
        patch("relax.engine.sft.dataset.streaming.render_to_text", return_value="rendered prompt"),
        patch("relax.engine.sft.dataset.streaming.preprocess_multimodal", side_effect=_preprocess),
        patch("relax.engine.sft.dataset.streaming.preprocess_multimodal_async", side_effect=_preprocess_async),
    ):
        ds.shuffle(0)
        try:
            if batch_mode == "async":
                samples, _ = asyncio.run(ds.get_batch_async(1))
            else:
                samples, _ = ds.get_batch(1)
        finally:
            ds.stop()

    assert [sample.source_idx for sample in samples] == [1]
    assert "SFTStreamingDataset[invalid-multimodal=skip]" in caplog.text
    assert "sample idx=0" in caplog.text
    assert "429 Too Many Requests" in caplog.text


@pytest.mark.parametrize("batch_mode", ["inline", "async", "prefetch"])
def test_streaming_dataset_invalid_multimodal_skip_refills_batch(tmp_path: Path, caplog, batch_mode: str):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, _invalid_image_url_rows())
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=0,
        prefetch_max_cached=4 if batch_mode == "prefetch" else 0,
        prefetch_chunk_size=1,
        prefetch_num_workers=1,
        invalid_multimodal_strategy="skip",
    )
    ds.shuffle(0)

    try:
        if batch_mode == "async":
            samples, _ = asyncio.run(ds.get_batch_async(1))
        else:
            samples, _ = ds.get_batch(1)
        assert [sample.source_idx for sample in samples] == [1]
        assert "SFTStreamingDataset[invalid-multimodal=skip]" in caplog.text
        assert "sample idx=0, sample_id='invalid-image-url'" in caplog.text
    finally:
        ds.stop()


@pytest.mark.parametrize("batch_mode", ["inline", "async", "prefetch"])
def test_streaming_dataset_missing_media_skip_refills_batch(tmp_path: Path, monkeypatch, batch_mode: str):
    for kind in ("video", "audio"):
        module_name = f"relax.utils.multimodal.{kind}_utils"
        loader_module = ModuleType(module_name)
        setattr(loader_module, f"load_{kind}", MagicMock(side_effect=AssertionError(f"unexpected {kind} load")))
        monkeypatch.setitem(sys.modules, module_name, loader_module)

    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "<image>\nDescribe the image."},
                    {"role": "assistant", "content": "Bad sample"},
                ],
                "images": [str(tmp_path / "missing.png")],
            },
            {
                "messages": [
                    {"role": "user", "content": "Text question"},
                    {"role": "assistant", "content": "Good sample"},
                ],
                "images": [],
            },
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=_MissingMediaPool(),
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=0,
        prefetch_max_cached=4 if batch_mode == "prefetch" else 0,
        prefetch_chunk_size=1,
        prefetch_num_workers=1,
        invalid_multimodal_strategy="skip",
    )
    warning_messages: list[str] = []
    original_warning = streaming_module.logger.warning

    def _capture_warning(message, *args, **kwargs):
        warning_messages.append(message % args)
        return original_warning(message, *args, **kwargs)

    monkeypatch.setattr(streaming_module.logger, "warning", _capture_warning)

    try:
        # shuffle starts prefetch, so warning capture must be installed first.
        ds.shuffle(0)
        if batch_mode == "async":
            samples, _ = asyncio.run(ds.get_batch_async(1))
        else:
            samples, _ = ds.get_batch(1)
        assert [sample.source_idx for sample in samples] == [1]
        captured_warnings = "\n".join(warning_messages)
        assert "SFTStreamingDataset[invalid-multimodal=skip]" in captured_warnings
        assert "image position=0" in captured_warnings
    finally:
        ds.stop()


def test_streaming_dataset_async_prefetch_waits_without_foreground_fallback(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {"messages": [{"role": "assistant", "content": "A"}]},
            {"messages": [{"role": "assistant", "content": "B"}]},
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        seed=0,
        prefetch_max_cached=0,
    )
    ds.shuffle(0)
    ds.index_manager.position = 0
    first_idx = ds.index_manager.indices[0]

    class _FakePrefetch:
        cache_size = 1
        is_alive = True

        def __init__(self) -> None:
            self.get_called = False
            self.get_cached_calls = 0

        def get(self, idx: int):
            self.get_called = True
            raise AssertionError("async prefetch path must not use synchronous fallback")

        def get_cached(self, idx: int, *, record_miss: bool = True):
            self.get_cached_calls += 1
            if self.get_cached_calls == 1:
                return False, None
            return True, ProcessedSample(
                tokens=torch.tensor([1], dtype=torch.long),
                loss_mask=torch.tensor([1], dtype=torch.long),
                total_length=1,
                multimodal_train_inputs=None,
                source_idx=idx,
            )

        def set_index_order(self, indices: list[int]) -> None:
            raise AssertionError("test should not re-prime prefetch")

        def stop(self) -> None:
            pass

    prefetch = _FakePrefetch()
    ds._prefetch = prefetch

    try:
        samples, crossed = asyncio.run(ds.get_batch_async(1))
        assert crossed is False
        assert [item.source_idx for item in samples] == [first_idx]
        assert prefetch.get_called is False
        assert prefetch.get_cached_calls == 2
    finally:
        ds.stop()


def test_streaming_dataset_async_prefetch_rechecks_cache_after_worker_exit(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {"messages": [{"role": "assistant", "content": "A"}]},
            {"messages": [{"role": "assistant", "content": "B"}]},
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        seed=0,
        prefetch_max_cached=0,
    )
    ds.shuffle(0)
    ds.index_manager.position = 0
    first_idx = ds.index_manager.indices[0]

    class _ExitedPrefetch:
        cache_size = 1
        is_alive = False

        def __init__(self) -> None:
            self.get_cached_calls = 0

        def get_cached(self, idx: int, *, record_miss: bool = True):
            self.get_cached_calls += 1
            if self.get_cached_calls == 1:
                return False, None
            return True, ProcessedSample(
                tokens=torch.tensor([1], dtype=torch.long),
                loss_mask=torch.tensor([1], dtype=torch.long),
                total_length=1,
                multimodal_train_inputs=None,
                source_idx=idx,
            )

        def stop(self) -> None:
            pass

    prefetch = _ExitedPrefetch()
    ds._prefetch = prefetch

    try:
        samples, crossed = asyncio.run(ds.get_batch_async(1))
        assert crossed is False
        assert [item.source_idx for item in samples] == [first_idx]
        assert prefetch.get_cached_calls == 2
    finally:
        ds.stop()


def test_streaming_dataset_async_prefetch_reprimes_current_epoch_boundary_index(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {"messages": [{"role": "assistant", "content": "A"}]},
            {"messages": [{"role": "assistant", "content": "B"}]},
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        seed=0,
        prefetch_max_cached=0,
    )
    ds.shuffle(0)
    ds.index_manager.position = len(ds.index_manager.indices)

    class _FakePrefetch:
        cache_size = 0
        is_alive = True

        def __init__(self) -> None:
            self.index_orders: list[list[int]] = []

        def set_index_order(self, indices: list[int]) -> None:
            self.index_orders.append(list(indices))

        def get_cached(self, idx: int, *, record_miss: bool = True):
            return True, ProcessedSample(
                tokens=torch.tensor([1], dtype=torch.long),
                loss_mask=torch.tensor([1], dtype=torch.long),
                total_length=1,
                multimodal_train_inputs=None,
                source_idx=idx,
            )

        def stop(self) -> None:
            pass

    prefetch = _FakePrefetch()
    ds._prefetch = prefetch

    try:
        samples, crossed = asyncio.run(ds.get_batch_async(3))
        assert crossed is True
        assert len(prefetch.index_orders) == 2
        assert [order[0] for order in prefetch.index_orders] == [samples[0].source_idx, samples[2].source_idx]
    finally:
        ds.stop()


def test_streaming_dataset_async_prefetch_raises_when_worker_exits(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {"messages": [{"role": "assistant", "content": "A"}]},
            {"messages": [{"role": "assistant", "content": "B"}]},
        ],
    )
    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        seed=0,
        prefetch_max_cached=0,
    )
    ds.shuffle(0)
    ds.index_manager.position = 0

    class _DeadPrefetch:
        cache_size = 0
        is_alive = False

        def get_cached(self, idx: int, *, record_miss: bool = True):
            return False, None

        def wait_for(self, idx: int, timeout: float | None = None):
            return False

        def stop(self) -> None:
            pass

    ds._prefetch = _DeadPrefetch()

    try:
        with pytest.raises(RuntimeError, match="prefetch worker exited"):
            asyncio.run(ds.get_batch_async(1))
    finally:
        ds.stop()


def test_streaming_dataset_rejects_unknown_invalid_multimodal_strategy(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, _invalid_image_url_rows())

    with pytest.raises(ValueError, match="invalid_multimodal_strategy must be one of"):
        SFTStreamingDataset(
            path=str(path),
            tokenizer=_FakeTokenizer(),
            processor_pool=None,
            capacity=None,
            prompt_key="messages",
            label_key=None,
            multimodal_keys={"image": "images"},
            prefetch_max_cached=0,
            invalid_multimodal_strategy="ignore",
        )


def test_streaming_dataset_rejects_duplicate_inline_and_top_level_image_sources(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe the image."},
                            {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
                        ],
                    },
                    {"role": "assistant", "content": "Answer"},
                ],
                "images": ["/data/image.png"],
            }
        ],
    )

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
    )

    with pytest.raises(
        SFTMultimodalContractError,
        match=r"'inline_count': 1, 'top_level_required_count': 0.*'top_level_count': 1",
    ):
        ds.get_canonical_sample(0)
    ds.stop()


def test_streaming_dataset_accepts_literal_image_placeholder_with_matching_top_level_image(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "<image>\nDescribe the image."},
                    {"role": "assistant", "content": "Answer"},
                ],
                "images": ["/data/image.png"],
            }
        ],
    )

    ds = SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=None,
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
    )

    sample = ds.get_canonical_sample(0)

    assert sample.images == ["/data/image.png"]
    assert sample.messages[0].content[0] == {"type": "image", "image": "/data/image.png"}
    ds.stop()


def test_streaming_dataset_prefetch_and_inline_yield_same_samples(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"A{i}"}]}
            for i in range(8)
        ],
    )

    def _collect(prefetch: int) -> list[int]:
        ds = SFTStreamingDataset(
            path=str(path),
            tokenizer=_FakeTokenizer(),
            processor_pool=None,
            capacity=None,
            prompt_key="messages",
            label_key=None,
            multimodal_keys=None,
            seed=42,
            prefetch_max_cached=prefetch,
        )
        ds.shuffle(0)
        seen: list[int] = []
        for _ in range(2):
            batch, _ = ds.get_batch(4)
            seen.extend(s.source_idx for s in batch)
        ds.stop()
        return seen

    inline_order = _collect(0)
    prefetch_order = _collect(64)
    assert inline_order == prefetch_order
    assert sorted(inline_order) == list(range(8))


def test_process_prefetch_keeps_resumed_order_and_skip_policy(tmp_path: Path):
    from relax.utils.data.processor_pool import ProcessorPool

    # Local-only model directory. The producer tokenizer supplies the chat template.
    (tmp_path / "config.json").write_text('{"model_type": "bert"}')
    (tmp_path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")
    rows = [
        {"messages": [{"role": "user", "content": "Q" * i}, {"role": "assistant", "content": "A"}]}
        for i in range(1, 9)
    ]
    rows[3] = _invalid_image_url_rows()[0]
    _write_jsonl(tmp_path / "a.jsonl", rows[:4])
    _write_jsonl(tmp_path / "b.jsonl", rows[4:])
    pool = ProcessorPool(str(tmp_path), pool_size=1)

    def make_dataset():
        return SFTStreamingDataset(
            path=str(tmp_path),
            prompt_key="messages",
            tokenizer=_FakeTokenizer(),
            processor_pool=pool,
            multimodal_keys={"image": "images"},
            image_preprocess_on_rank=True,
            invalid_multimodal_strategy="skip",
            prefetch_max_cached=4,
            prefetch_num_workers=1,
            prefetch_chunk_size=1,
        )

    first = make_dataset()
    shared = make_dataset()
    try:
        assert first._process_prefetch and not shared._process_prefetch
        for ds in (first, shared):
            ds.shuffle(1, position=1)
        actual, _ = asyncio.run(first.get_batch_async(6))
        expected, _ = asyncio.run(shared.get_batch_async(6))
        assert first._process_prefetch
        assert len(actual) == len(expected) == 6
        assert first.index_manager.position == shared.index_manager.position
        for left, right in zip(actual, expected, strict=True):
            assert left.source_idx == right.source_idx != 3
            assert torch.equal(left.tokens, right.tokens)
            assert torch.equal(left.loss_mask, right.loss_mask)
    finally:
        first.stop()
        shared.stop()
        pool.shutdown()


# ----------------------------------------------------------------------
# _expand_loss_mask_via_alignment
# ----------------------------------------------------------------------


def test_expand_loss_mask_alignment_text_only_is_identity():
    short = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    mask = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    out = _expand_loss_mask_via_alignment(
        short_ids=short, short_mask=mask, expanded_ids=short, pad_token_ids=frozenset({99})
    )
    assert out.tolist() == [0, 1, 1, 0]


def test_expand_loss_mask_alignment_single_image_pad_run():
    pad = 99
    short = torch.tensor([1, pad, 5], dtype=torch.long)
    short_mask = torch.tensor([0, 0, 1], dtype=torch.long)
    expanded = torch.tensor([1, pad, pad, pad, pad, pad, 5], dtype=torch.long)
    out = _expand_loss_mask_via_alignment(
        short_ids=short, short_mask=short_mask, expanded_ids=expanded, pad_token_ids=frozenset({pad})
    )
    assert out.tolist() == [0, 0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize("expanded", [[1, 97, 98, 2], [1, 97, 99, 2]])
def test_gemma4_image_alignment_rejects_empty_or_unterminated_runs(expanded):
    with pytest.raises(ValueError, match="nonempty image run and matching end"):
        _expand_loss_mask_via_alignment(
            short_ids=torch.tensor([1, 99, 2]),
            short_mask=torch.tensor([0, 0, 1]),
            expanded_ids=torch.tensor(expanded),
            pad_token_ids=frozenset({99}),
            media_token_wrappers={99: (97, 98)},
        )


def test_gemma4_dataset_aligns_image_wrappers_and_disables_row_token_types(tmp_path, monkeypatch):
    class Tokenizer(_FakeTokenizer):
        chat_template = "<|turn>user"
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            return {"<|image|>": 99, "<|image>": 97, "<image|>": 98}.get(token, 0)

    path = tmp_path / "images.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe"},
                            {"type": "image_url", "image_url": {"url": "/image-one.png"}},
                            {"type": "image_url", "image_url": {"url": "/image-two.png"}},
                        ],
                    },
                    {"role": "assistant", "content": "Answer"},
                ],
                "images": [],
            }
        ],
    )
    monkeypatch.setattr(
        streaming_module,
        "render_for_training",
        lambda *args, **kwargs: (
            torch.tensor([1, 99, 2, 99, 3]),
            torch.tensor([0, 0, 1, 0, 1]),
            None,
        ),
    )
    monkeypatch.setattr(streaming_module, "render_to_text", lambda *args, **kwargs: "rendered")

    def preprocess(sample, **kwargs):
        assert kwargs["processor_kwargs"] == {
            "return_mm_token_type_ids": False,
            "return_tensors": "pt",
            "add_special_tokens": False,
        }
        assert len(sample.images) == 2
        return [1, 97, 99, 99, 98, 2, 97, 99, 98, 3], {"pixel_values": torch.zeros(2, 3, 2, 2)}

    monkeypatch.setattr(streaming_module, "preprocess_multimodal", preprocess)
    dataset = SFTStreamingDataset(
        str(path),
        tokenizer=Tokenizer(),
        processor_pool=MagicMock(),
        prompt_key="messages",
        multimodal_keys={"image": "images"},
        pad_token_ids={99},
        prefetch_max_cached=0,
    )
    try:
        processed = dataset.get_batch_in_order(0, 1)[0]
        assert processed.loss_mask.tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    finally:
        dataset.stop()


@pytest.mark.parametrize(
    ("prefix", "response", "wrapped"),
    [("Compare", "Answer.", True), ("Cafe\u0301", "Re\u0301ponse.", True), ("Compare", "Answer.", False)],
)
def test_minimax_dataset_masks_wrapped_images(tmp_path, monkeypatch, prefix, response, wrapped):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    image, start, end = "]<]image[>[", "]<]start of image[>[", "]<]end of image[>["
    short_text = f"{prefix} {image} with {image}. {response}"
    second_image = f"{start}{image * 3}{end}" if wrapped else image * 3
    expanded_text = f"{prefix} {start}{image * 2}{end} with {second_image}. {response}"
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special_tokens = [image, start, end]
    backend.train_from_iterator(
        [short_text, expanded_text],
        trainers.BpeTrainer(initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=special_tokens),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, additional_special_tokens=special_tokens)
    canonical = tokenizer(short_text, add_special_tokens=False, return_offsets_mapping=True)
    response_end = len(short_text)
    response_start = response_end - len(response)
    mask = torch.tensor([int(end > response_start) for _, end in canonical["offset_mapping"]])
    short_ids = torch.tensor(canonical["input_ids"])

    path = tmp_path / "visual.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Compare <image> with <image>."},
                    {"role": "assistant", "content": "Answer"},
                ],
                "images": ["/first.png", "/second.png"],
            }
        ],
    )
    monkeypatch.setattr(
        streaming_module,
        "render_for_training",
        lambda *args, **kwargs: (short_ids, mask, None),
    )
    monkeypatch.setattr(streaming_module, "render_to_text", lambda *args, **kwargs: short_text)
    expanded = tokenizer(expanded_text, add_special_tokens=False)["input_ids"]
    monkeypatch.setattr(
        streaming_module,
        "preprocess_multimodal",
        lambda *args, **kwargs: (expanded, {"image_grid_thw": torch.tensor([[1, 2, 4], [1, 2, 6]])}),
    )
    dataset = SFTStreamingDataset(
        str(path),
        tokenizer=tokenizer,
        processor_pool=MagicMock(),
        prompt_key="messages",
        multimodal_keys={"image": "images"},
        prefetch_max_cached=0,
    )
    try:
        if not wrapped:
            with pytest.raises(ValueError, match="image"):
                dataset.get_batch_in_order(0, 1)
            return
        processed = dataset.get_batch_in_order(0, 1)[0]
        assert processed.tokens.tolist() == expanded
        assert torch.equal(processed.tokens[processed.loss_mask.bool()], short_ids[mask.bool()])
    finally:
        dataset.stop()


def test_gemma4_real_processor_image_expansion_aligns_without_token_types():
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from transformers.feature_extraction_utils import FeatureExtractionMixin
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
    from transformers.models.gemma4.processing_gemma4 import Gemma4Processor
    from transformers.video_processing_utils import BaseVideoProcessor

    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, "Q": 2, "A": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        chat_template="<|turn>user",
        extra_special_tokens={
            "image_token": "<|image|>",
            "boi_token": "<|image>",
            "eoi_token": "<image|>",
            "audio_token": "<|audio|>",
            "boa_token": "<|audio>",
            "eoa_token": "<audio|>",
        },
    )
    processor = Gemma4Processor(
        feature_extractor=FeatureExtractionMixin(),
        video_processor=BaseVideoProcessor(),
        tokenizer=tokenizer,
        image_processor=Gemma4ImageProcessor(patch_size=16, pooling_kernel_size=2, max_soft_tokens=70),
    )
    text = "Q <|image|> A"
    expanded = processor(
        text=[text],
        images=[[Image.new("RGB", (32, 32))]],
        return_tensors="pt",
        return_mm_token_type_ids=False,
        add_special_tokens=False,
    )
    assert "mm_token_type_ids" not in expanded
    assert "pixel_values" in expanded and "image_position_ids" in expanded
    short = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    short_mask = torch.zeros_like(short)
    short_mask[-1] = 1
    image_ids = frozenset({tokenizer.image_token_id})
    output = _expand_loss_mask_via_alignment(
        short_ids=short,
        short_mask=short_mask,
        expanded_ids=expanded["input_ids"][0],
        pad_token_ids=image_ids,
        media_token_wrappers=streaming_module._gemma4_media_token_wrappers(tokenizer, image_ids),
    )
    assert output.sum() == 1
    assert expanded["input_ids"][0][output.bool()].tolist() == [tokenizer.convert_tokens_to_ids("A")]


def test_qwen4_mapped_null_supervision_preserves_explicit_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(streaming_module, "qwen4_chat_encoder", lambda tokenizer: _FakeTokenizer)
    path = tmp_path / "mapped.jsonl"
    row = {
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A", "supervise": None, "loss": None},
            {"role": "assistant", "content": "B", "supervise": False, "loss": True},
            {"role": "assistant", "content": "C", "supervise": None, "loss": 0},
            {"role": "assistant", "content": "D", "supervise": True},
        ],
        "message_loss_mask": None,
    }
    _write_jsonl(path, [row])
    dataset = SFTStreamingDataset(
        str(path),
        tokenizer=_FakeTokenizer(),
        prompt_key="messages",
        conversation_key_map={"supervise": "learn"},
        prefetch_max_cached=0,
    )
    sample = dataset.get_canonical_sample(0)
    assert [message.learn for message in sample.messages] == [False, True, False, False, True]


@pytest.mark.parametrize(("field", "excluded"), [("learn", False), ("loss", False), ("step_loss_mask", 0)])
def test_streaming_parquet_preserves_native_and_aliased_supervision(tmp_path, monkeypatch, field, excluded):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(streaming_module, "qwen4_chat_encoder", lambda tokenizer: _FakeTokenizer)
    path = tmp_path / "mixed.parquet"
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A", field: excluded},
        {"role": "assistant", "content": "B", "supervise": excluded},
        {"role": "assistant", "content": "C"},
    ]
    pq.write_table(pa.Table.from_pylist([{"messages": messages}]), path)
    dataset = SFTStreamingDataset(
        str(path),
        tokenizer=_FakeTokenizer(),
        prompt_key="messages",
        conversation_key_map={"supervise": field},
        prefetch_max_cached=0,
    )
    sample = dataset.get_canonical_sample(0)
    assert [message.learn for message in sample.messages] == [False, False, False, True]


@pytest.mark.parametrize(
    ("strategy", "mask"),
    [
        ("truncate_right", [0, 0, 0, 0, 1, 1]),
        ("truncate_left", [0, 0, 1, 0, 0, 0]),
        ("skip", [0, 0, 0, 0, 0, 0]),
    ],
)
def test_qwen4_checks_next_token_targets_after_oversize_policy(tmp_path, monkeypatch, strategy, mask):
    path = tmp_path / "oversize.jsonl"
    _write_jsonl(path, [{"input": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}])
    # Supply the checkpoint tokenizer's output at the renderer boundary.
    monkeypatch.setattr(streaming_module, "qwen4_chat_encoder", lambda tokenizer: _FakeTokenizer)
    monkeypatch.setattr(
        streaming_module,
        "render_for_training",
        lambda *args, **kwargs: (torch.arange(len(mask)), torch.tensor(mask), None),
    )
    dataset = SFTStreamingDataset(
        str(path), tokenizer=_FakeTokenizer(), capacity=4, oversize_strategy=strategy, prefetch_max_cached=0
    )
    if strategy == "skip":
        assert dataset._process_one(0) is None
    else:
        with pytest.raises(ValueError, match="no supervised assistant tokens"):
            dataset._process_one(0)


def test_message_loss_mask_preserves_selected_assistant_round(tmp_path):
    path = tmp_path / "selected.jsonl"
    row = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ],
        "message_loss_mask": [0, 0, 0, 1],
    }
    _write_jsonl(path, [row])
    dataset = SFTStreamingDataset(str(path), prompt_key="messages", prefetch_max_cached=0)
    sample = dataset.get_canonical_sample(0)
    assert [message.learn for message in sample.messages] == [False, False, False, True]
    assert "learn" not in row["messages"][1]


def test_multimodal_tool_call_null_content_normalizes_before_media_resolution(tmp_path):
    path = tmp_path / "tool.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "question"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call1", "type": "function", "function": {"name": "search", "arguments": "{}"}},
                        ],
                    },
                    {"role": "tool", "content": "result", "tool_call_id": "call1"},
                    {"role": "assistant", "content": "answer"},
                ],
                "message_loss_mask": [0, 0, 0, 1],
            }
        ],
    )
    dataset = SFTStreamingDataset(
        str(path),
        prompt_key="messages",
        multimodal_keys={"image": "images"},
        prefetch_max_cached=0,
    )
    sample = dataset.get_canonical_sample(0)
    assert sample.messages[1].content == []
    assert sample.messages[1].tool_calls[0]["function"]["arguments"] == {}


def test_glm_sft_training_and_predict_keep_images_with_reordered_tool_results(tmp_path, monkeypatch):
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    from relax.engine.sft.predict.loop import render_eval_prompts

    markers = ("<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>", "<|image|>", "<|endoftext|>")
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(("[UNK]", *markers))}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens(list(markers))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>")
    tokenizer.chat_template = """
        {%- set effective_reasoning_effort = 'max' -%}
        {%- macro emit_image() -%}<|image|>{%- endmacro -%}
        {%- macro visible(content) -%}
            {%- for item in content -%}
                {%- if item.type == 'image' -%}{{- emit_image() -}}
                {%- else -%}{{- item.text -}}{%- endif -%}
            {%- endfor -%}
        {%- endmacro -%}
        <|user|>{{ visible(messages[0].content) }}
        <|assistant|><think></think><tool_call>lookup</tool_call><|observation|>
        {%- for call in messages[1].tool_calls -%}
            {%- for result in messages[2:] if result.tool_call_id == call.id -%}
                <tool_response>{{ visible(result.content) }}</tool_response>
            {%- endfor -%}
        {%- endfor -%}
        {%- set clear_thinking = false -%}{%- set ns = namespace(last_user_index=0) -%}
        {%- for message in messages[-1:] if message.role == 'assistant' -%}
            <|assistant|>
            {%- set reasoning_content = message.reasoning_content -%}
            {%- if (not clear_thinking or loop.index0 > ns.last_user_index) and reasoning_content is defined -%}
                {{ '<think>' + reasoning_content + '</think>' }}
            {%- else -%}<think></think>{%- endif -%}
            {{- visible(message.content) -}}
        {%- endfor -%}
        {%- if add_generation_prompt -%}<|assistant|>{{- '<think>' -}}{%- endif -%}
    """
    image_paths = {}
    for color in ("green", "red", "blue", "white"):
        path = tmp_path / f"{color}.png"
        Image.new("RGB", (4, 4), color).save(path)
        image_paths[color] = str(path)
    first = {"role": "tool", "tool_call_id": "z", "content": "first<image>"}
    second = {
        "role": "tool",
        "tool_call_id": "a",
        "content": [{"type": "text", "text": "second"}, {"type": "image", "image": image_paths["blue"]}],
    }
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": id_, "type": "function", "function": {"name": "lookup", "arguments": {}}} for id_ in ("z", "a")
        ],
    }
    path = tmp_path / "tool-images.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "query<image>"},
                    assistant,
                    *replies,
                    {"role": "assistant", "content": "answer<image>"},
                ],
                "images": [image_paths["green"], image_paths["red"], image_paths["white"]],
            }
            for replies in ((first, second), (second, first))
        ],
    )
    processor_inputs = []

    def preprocess(sample, *, processor_pool, rendered_text):
        processor_inputs.append((rendered_text, sample.images))
        return None, None

    monkeypatch.setattr(streaming_module, "preprocess_multimodal", preprocess)
    dataset = SFTStreamingDataset(
        str(path),
        tokenizer=tokenizer,
        prompt_key="messages",
        multimodal_keys={"image": "images"},
        prefetch_max_cached=0,
    )
    ordered, reversed_ = dataset.get_batch_by_indices([0, 1])

    assert processor_inputs[0] == processor_inputs[1]
    rendered, paths = processor_inputs[1]
    assert "first<|image|></tool_response><tool_response>second<|image|>" in rendered
    assert paths == [image_paths[color] for color in ("green", "red", "blue", "white")]
    assert torch.equal(ordered.tokens, reversed_.tokens)
    assert torch.equal(ordered.loss_mask, reversed_.loss_mask)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    config = SimpleNamespace(
        hf_checkpoint=str(tmp_path),
        max_tokens_per_gpu=128,
        eval_prompt_data=["eval", str(path)],
        input_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        metadata_key="metadata",
        tool_key=None,
        system_prompt=None,
    )
    predictions = render_eval_prompts(config)
    assert len(predictions) == 2
    for prompt, reference, media in predictions:
        assert "first<|image|></tool_response><tool_response>second<|image|>" in prompt
        assert image_paths["white"] in reference
        assert [image.getpixel((0, 0)) for image in media["images"]] == [(0, 128, 0), (255, 0, 0), (0, 0, 255)]


def test_expand_loss_mask_alignment_multiple_pad_kinds():
    img, aud = 99, 88
    short = torch.tensor([1, img, 2, aud, 3], dtype=torch.long)
    short_mask = torch.tensor([0, 0, 0, 0, 1], dtype=torch.long)
    expanded = torch.tensor([1, img, img, img, 2, aud, aud, 3], dtype=torch.long)
    out = _expand_loss_mask_via_alignment(
        short_ids=short, short_mask=short_mask, expanded_ids=expanded, pad_token_ids=frozenset({img, aud})
    )
    assert out.tolist() == [0, 0, 0, 0, 0, 0, 0, 1]


def test_expand_loss_mask_alignment_disagreement_raises():
    short = torch.tensor([1, 2, 3], dtype=torch.long)
    expanded = torch.tensor([1, 999, 3], dtype=torch.long)
    with pytest.raises(ValueError, match="alignment failed"):
        _expand_loss_mask_via_alignment(
            short_ids=short,
            short_mask=torch.zeros_like(short),
            expanded_ids=expanded,
            pad_token_ids=frozenset(),
        )


def test_expand_loss_mask_alignment_trailing_mismatch_raises():
    short = torch.tensor([1, 2], dtype=torch.long)
    expanded = torch.tensor([1, 2, 3], dtype=torch.long)
    with pytest.raises(ValueError, match="alignment ended early"):
        _expand_loss_mask_via_alignment(
            short_ids=short,
            short_mask=torch.zeros_like(short),
            expanded_ids=expanded,
            pad_token_ids=frozenset(),
        )


def test_canonicalize_messages_extracts_tool_calls():
    """Raw OpenAI-style assistant messages may carry a ``tool_calls`` field;
    ``_canonicalize_messages`` must propagate it onto ``CanonicalMessage`` so
    the chat template can render the tool calls.

    Messages without the field stay None.
    """
    tool_call = {"type": "function", "function": {"name": "f", "arguments": {"x": 1}}}
    raw = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [tool_call]},
        {"role": "tool", "content": "ok"},
    ]
    msgs = _canonicalize_messages(raw, require_response=True)
    assert msgs[0].tool_calls is None
    assert msgs[1].tool_calls == [tool_call]
    assert msgs[2].tool_calls is None


@pytest.mark.parametrize("multimodal_keys", [None, {}, {"image": "images"}])
def test_html_media_tags_remain_literal_training_text(tmp_path, multimodal_keys):
    text = "Use <audio> and <video> in this HTML example."
    path = tmp_path / "html.jsonl"
    _write_jsonl(path, [{"messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "Done"}]}])
    ds = SFTStreamingDataset(
        path=str(path), prompt_key="messages", multimodal_keys=multimodal_keys, prefetch_max_cached=0
    )
    try:
        sample = ds.get_canonical_sample(0)
        content = sample.messages[0].content
        if isinstance(content, list):
            content = "".join(item["text"] for item in content)
        assert content == text
        assert sample.audios is None
        assert sample.videos is None
    finally:
        ds.stop()


@pytest.mark.parametrize("with_tool_call", [False, True])
def test_opt_in_preserves_assistant_literal_media_tags(tmp_path, monkeypatch, with_tool_call):
    text = "Use <image> in the example."
    path = tmp_path / "literal.jsonl"
    messages = [{"role": "user", "content": "Show the tag."}]
    tool_call = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": {}}}
    if with_tool_call:
        messages.extend(
            [
                {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                {"role": "tool", "content": "Example found.", "tool_call_id": "call-1"},
            ]
        )
    messages.append({"role": "assistant", "content": text})
    _write_jsonl(path, [{"messages": messages}])
    ds = SFTStreamingDataset(
        path=str(path), prompt_key="messages", multimodal_keys={"image": "images"}, prefetch_max_cached=0
    )
    try:
        monkeypatch.delenv("RELAX_SFT_ASSISTANT_MEDIA_TAGS_AS_TEXT", raising=False)
        with pytest.raises(SFTMultimodalContractError, match="contract mismatch"):
            ds.get_canonical_sample(0)
        monkeypatch.setenv("RELAX_SFT_ASSISTANT_MEDIA_TAGS_AS_TEXT", "1")
        sample = ds.get_canonical_sample(0)
        assert sample.messages[-1].content == text
        assert sample.images is None
        if with_tool_call:
            assert sample.messages[1].content == ""
            assert sample.messages[1].tool_calls == [tool_call]
    finally:
        ds.stop()


@pytest.mark.parametrize("media_name", ["image", "audio", "video"])
def test_configured_literal_media_still_requires_payload(tmp_path, media_name, monkeypatch):
    monkeypatch.setenv("RELAX_SFT_ASSISTANT_MEDIA_TAGS_AS_TEXT", "1")
    path = tmp_path / "missing.jsonl"
    _write_jsonl(
        path,
        [{"messages": [{"role": "user", "content": f"<{media_name}>"}, {"role": "assistant", "content": "Done"}]}],
    )
    ds = SFTStreamingDataset(
        path=str(path), prompt_key="messages", multimodal_keys={media_name: "media"}, prefetch_max_cached=0
    )
    try:
        with pytest.raises(SFTMultimodalContractError, match="contract mismatch"):
            ds.get_canonical_sample(0)
    finally:
        ds.stop()


def test_literal_filter_does_not_disable_structured_media_counting():
    count = streaming_module.count_message_multimodal_items
    assert count("<audio><video>")["audio"] == 1
    messages = [{"role": "user", "content": [{"type": "audio", "audio": "clip.wav"}]}]
    assert count(messages, literal_modalities=set())["audio"] == 1
    with pytest.raises(SFTMultimodalContractError, match="configure 'audio'"):
        streaming_module._validate_multimodal_contract(
            {}, messages, row_index=0, multimodal_keys=None, source_name="test"
        )
    with pytest.raises(SFTMultimodalContractError, match="source resolution failed"):
        streaming_module._validate_resolved_multimodal_contract(
            [{"role": "user", "content": [{"type": "audio"}]}], row={}, row_index=0, source_name="test"
        )


@pytest.mark.parametrize("encoding", ["objects", "strings", "outer_string"])
@pytest.mark.parametrize("content", [None, ""])
def test_tool_json_normalization_reaches_chat_template_without_mutating_row(encoding, content):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    schema = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    tools = [schema, schema] if encoding == "objects" else [json.dumps(schema), schema]
    if encoding == "outer_string":
        tools = json.dumps(tools)
    arguments = {"query": "hello", "limit": 2}
    row = {
        "tools": tools,
        "messages": [
            {"role": "user", "content": "Find it"},
            {
                "role": "assistant",
                "content": content,
                "reasoning_content": "Choose lookup",
                "loss": False,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": arguments if encoding == "objects" else json.dumps(arguments),
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Found"},
            {"role": "assistant", "content": "Done", "learn": True},
        ],
    }
    original = deepcopy(row)
    sample = streaming_module.build_canonical_sample_from_row(
        row,
        row_index=0,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        metadata_key="metadata",
        tool_key="tools",
        system_prompt=None,
        require_response=True,
        source_name="test",
    )
    assert sample.messages[1].reasoning_content == "Choose lookup"
    assert sample.tools == [schema, schema]
    assert sample.messages[1].tool_calls[0]["function"]["arguments"] == arguments
    assert sample.messages[1].tool_calls[0]["id"] == "call_1"
    assert [message.learn for message in sample.messages] == [False, False, False, True]
    assert row == original
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    # HF rejects string schemas; Qwen-style templates require arguments.items().
    tokenizer.chat_template = (
        "{% for tool in tools %}{{ tool.function.name }};{% endfor %}"
        "{% for message in messages %}{% for call in message.tool_calls | default([]) %}"
        "{% for key, value in call.function.arguments.items() %}{{ key }}={{ value }};{% endfor %}"
        "{% endfor %}{% endfor %}"
    )
    assert streaming_module.render_to_text(sample, tokenizer=tokenizer) == "lookup;lookup;query=hello;limit=2;"


@pytest.mark.parametrize("value", [["null"], ["[]"], [42], {"type": "function"}])
def test_normalize_tools_rejects_non_object_schemas(value):
    with pytest.raises(TypeError):
        streaming_module._normalize_tools(value)


@pytest.mark.parametrize("arguments", ["null", "[]", "42", [], 42])
def test_normalize_tool_calls_rejects_non_object_arguments(arguments):
    with pytest.raises(TypeError, match="arguments must be a JSON object"):
        streaming_module._normalize_tool_calls([{"function": {"name": "lookup", "arguments": arguments}}])


def test_tool_normalization_rejects_malformed_json_and_preserves_empty_values():
    assert streaming_module._normalize_tools(None) is None
    assert streaming_module._normalize_tools("") is None
    assert streaming_module._normalize_tools(" \n\t") is None
    assert streaming_module._normalize_tools([]) == []
    assert streaming_module._normalize_tool_calls(None) is None
    assert streaming_module._normalize_tool_calls([]) == []
    with pytest.raises(json.JSONDecodeError):
        streaming_module._normalize_tools(["{invalid"])
    with pytest.raises(json.JSONDecodeError):
        streaming_module._normalize_tools("{invalid")
    with pytest.raises(json.JSONDecodeError):
        streaming_module._normalize_tool_calls([{"function": {"arguments": "{invalid"}}])


def test_pack_samples_for_tq_preserves_pre_shifted_labels():
    sample = _make_text_only_sample()
    sample.pre_shifted_labels = torch.tensor([-100, 2, 3], dtype=torch.long)

    batch = pack_samples_for_tq([sample])

    assert batch is not None
    assert batch["pre_shifted_labels"][0] is sample.pre_shifted_labels


def test_pack_samples_for_tq_rejects_partial_pre_shifted_labels():
    first = _make_text_only_sample()
    first.pre_shifted_labels = torch.tensor([-100, 2, 3], dtype=torch.long)
    second = _make_text_only_sample()

    with pytest.raises(ValueError, match="every sample"):
        pack_samples_for_tq([first, second])


def test_pack_samples_for_tq_validates_pre_shifted_mask():
    sample = _make_text_only_sample()
    sample.pre_shifted_labels = torch.tensor([-100, -100, 3], dtype=torch.long)

    with pytest.raises(ValueError, match="loss mask"):
        pack_samples_for_tq([sample])


@pytest.mark.parametrize("field", ["pre_shifted_labels", "loss_mask"])
def test_pack_samples_for_tq_rejects_pre_shifted_shape_mismatch(field):
    sample = _make_text_only_sample()
    sample.pre_shifted_labels = torch.tensor([-100, 2, 3], dtype=torch.long)
    setattr(sample, field, getattr(sample, field)[:-1])
    with pytest.raises(ValueError, match="identical shapes"):
        pack_samples_for_tq([sample])


def test_pack_samples_for_tq_rejects_pre_shifted_classification_labels():
    sample = _make_text_only_sample()
    sample.pre_shifted_labels = torch.tensor([-100, 2, 3], dtype=torch.long)
    sample.classification_label = torch.tensor(1)
    with pytest.raises(ValueError, match="cannot be combined"):
        pack_samples_for_tq([sample])


def test_canonicalize_openai_tool_trace_normalizes_arguments_and_links_response():
    raw = [
        {"role": "user", "content": "weather"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"city": "Shanghai"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]

    messages = _canonicalize_messages(raw, require_response=True)

    assert messages[1].content == ""
    assert messages[1].tool_calls[0]["function"]["arguments"] == {"city": "Shanghai"}
    assert messages[2].tool_call_id == "call_1"
    assert messages[2].name == "lookup"
    assert messages[0].learn is False
    assert messages[1].learn is True
    assert messages[2].learn is False
    assert messages[3].learn is True


def test_canonicalize_tool_calls_rejects_invalid_json_arguments():
    raw = [
        {"role": "user", "content": "weather"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": "{invalid"}}],
        },
    ]

    with pytest.raises(json.JSONDecodeError):
        _canonicalize_messages(raw, require_response=True)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"city": "Shanghai"}', {"city": "Shanghai"}),
        ("", {}),
    ],
)
def test_canonicalize_flat_tool_call_normalizes_arguments(arguments, expected):
    raw = [
        {"role": "tool_call", "content": json.dumps({"name": "lookup", "arguments": arguments})},
    ]

    messages = _canonicalize_messages(raw, require_response=True)

    assert messages[0].tool_calls[0]["function"]["arguments"] == expected


@pytest.mark.parametrize(
    ("arguments", "error_type", "message"),
    [
        ("{invalid", json.JSONDecodeError, "Expecting property name"),
        ("[]", TypeError, "function.arguments must be a JSON object"),
    ],
)
def test_canonicalize_flat_tool_call_rejects_invalid_arguments(arguments, error_type, message):
    raw = [
        {"role": "tool_call", "content": json.dumps({"name": "lookup", "arguments": arguments})},
    ]

    with pytest.raises(error_type, match=message):
        _canonicalize_messages(raw, require_response=True)


@pytest.mark.parametrize("prefetch", [0, 8])
def test_mix_chat_and_raw_text_without_template_leakage(tmp_path, prefetch):
    class Tokenizer(_FakeTokenizer):
        eos_token_id = 0

        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens
            return list(map(ord, text))

    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "OK"},
    ]
    _write_jsonl(tmp_path / "chat.jsonl", [{"messages": messages}])
    _write_jsonl(tmp_path / "docs.jsonl", [{"text": " x\n"}, {"text": "Z\0"}])
    config = tmp_path / "mix.yaml"
    config.write_text(
        "datasets:\n  chat: {path: chat.jsonl, weight: 1}\n  docs: {path: docs.jsonl, weight: 2, format: raw_text}\n"
    )
    ds = SFTStreamingDataset(str(config), tokenizer=Tokenizer(), prompt_key="messages", prefetch_max_cached=prefetch)
    try:
        ds.shuffle(0)
        rows, _ = ds.get_batch(3)
        chat, doc, eos = sorted(rows, key=lambda row: row.source_idx)
        assert [chat.dataset_id, doc.dataset_id, eos.dataset_id] == [0, 1, 1]
        assert chat.loss_mask.tolist() == [0, 1, 0, 0, 1, 1]
        assert doc.tokens.tolist() == [32, 120, 10, 0]
        assert doc.loss_mask.tolist() == [1, 1, 1, 1]
        assert eos.tokens.tolist() == [90, 0]
        assert eos.loss_mask.tolist() == [1, 1]
        assert [row.source_idx for row in ds.get_batch_by_indices([2, 0, 1])] == [2, 0, 1]
    finally:
        ds.stop()


def test_raw_text_mixture_obeys_cpt_capacity_and_rejects_images(tmp_path):
    from relax.engine.sft.dataset.preference import PreferenceStreamingDataset

    from .test_cpt import TextTokenizer

    _write_jsonl(tmp_path / "docs.jsonl", [{"text": "ab"}, {"text": "x", "images": ["x.png"]}])
    config = tmp_path / "mix.yaml"
    config.write_text("datasets:\n  docs: {path: docs.jsonl, format: raw_text}\n")
    ds = SFTStreamingDataset(
        str(config),
        tokenizer=TextTokenizer(),
        prompt_key="messages",
        multimodal_keys={"image": "images"},
        apply_chat_template_kwargs={"hy4_opensearch_vl": True},
        capacity=3,
        oversize_strategy="skip",
        prefetch_max_cached=0,
    )
    assert ds.get_batch_in_order(0, 1)[0].tokens.tolist() == [97, 98, 0]
    with pytest.raises(ValueError, match="text-only CPT"):
        ds.get_batch_in_order(1, 1)
    with pytest.raises(ValueError, match="Preference training"):
        PreferenceStreamingDataset(path=str(config), prefetch_max_cached=0)
    with pytest.raises(ValueError, match="causal LM SFT"):
        SFTStreamingDataset(str(config), training_mode="cpt", prefetch_max_cached=0)
