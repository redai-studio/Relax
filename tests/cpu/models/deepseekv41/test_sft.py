# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pickle
from functools import partial
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from relax.models.deepseekv41 import sft
from relax.utils.chat_template import encode_generation_ids
from relax.utils.data.data_utils import check_sample_length, process_raw_sample


def test_sft_preserves_literal_tokens_and_supervision_across_processor_ipc(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the template's two delimiters are controls. The same spelling occurs in both messages.
    literal = Tokenizer(BPE(vocab={"<": 0, "x": 1, ">": 2, "答": 3}, merges=[]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=literal)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<x>"]})
    control = tokenizer.convert_tokens_to_ids("<x>")
    tokenizer.relax_sft_adapter = SimpleNamespace(model_dir="test")
    reference = SimpleNamespace(_literal_tokenizer=lambda *_: (literal, {"<x>": control}))
    monkeypatch.setattr(sft, "_reference", lambda *_: reference)

    text = sft._AnnotatedPrompt("<x><x>答<x><x>")
    text.special_spans = ((3, 6), (10, 13))
    ids, mask = sft.compact_ids_and_mask(tokenizer, pickle.loads(pickle.dumps(text)), [(6, 13)])
    assert ids.tolist() == [0, 1, 2, control, 3, 0, 1, 2, control]
    assert mask.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_generation_preserves_literal_ids_for_rollout_and_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    literal = Tokenizer(BPE(vocab={"<": 0, "x": 1, ">": 2}, merges=[]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=literal, chat_template="{{ messages[0].content }}<x>")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<x>"]})
    control = tokenizer.convert_tokens_to_ids("<x>")
    tokenizer.relax_generation_encoder = partial(sft._encode_generation_prompt, "test")
    messages = [{"role": "user", "content": "<x>"}]
    # Only the checkpoint knows that the second occurrence is the assistant opener.
    prompt = sft._AnnotatedPrompt("<x><x>")
    reference = SimpleNamespace(encode_messages=lambda *args, **kwargs: (prompt, {"images": []}))
    monkeypatch.setattr(sft, "_reference", lambda *_: reference)
    assert encode_generation_ids(tokenizer, messages) == [control, control]  # 1017 fallback

    def tokenize_prompt(rendered: str, tokenizer: PreTrainedTokenizerFast) -> list[int]:
        assert rendered is prompt
        return literal.encode("<x>").ids + [tokenizer.convert_tokens_to_ids("<x>")]

    reference.tokenize_prompt = tokenize_prompt
    sample = process_raw_sample({"text": messages}, tokenizer, None, apply_chat_template=True)
    assert sample.prompt == "<x><x>"
    assert sample.prompt_token_ids == encode_generation_ids(tokenizer, messages) == [0, 1, 2, control]
    assert not check_sample_length(sample, tokenizer, None, max_length=3)
