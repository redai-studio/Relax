# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast
from transformers.utils.chat_template_utils import render_jinja_template

from relax.engine.sft.dataset.chat_template import render_to_text, render_with_loss_mask
from relax.engine.sft.dataset.minimax_chat_template_patch import try_patch_minimax_chat_template
from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample
from relax.engine.sft.predict.loop import render_eval_prompts


_MINIMAX_TEMPLATE = r"""
{%- set ns_token = ']<]minimax[>[' -%}
{%- set bos_token = ']~b]' -%}
{%- set think_begin_token = '<mm:think>' -%}
{%- set think_end_token = '</mm:think>' -%}
{%- for message in messages -%}
    {%- if message.role == 'assistant' -%}
        {{- bos_token ~ 'ai' ~ '\n' }}
        {%- set content = message.content -%}
        {%- set reasoning_content = message.reasoning_content -%}
        {%- if reasoning_content -%}
            {{- think_begin_token ~ reasoning_content ~ think_end_token }}
        {%- else -%}
            {{- think_end_token }}
        {%- endif -%}
        {%- if content -%}
            {{- content }}
        {%- endif -%}
        {%- if message.tool_calls -%}
            {{- ns_token ~ '<tool_call>' ~ message.tool_calls[0].function.name ~ ns_token ~ '</tool_call>' }}
        {%- endif -%}
        {{- eos_token ~ '\n' }}
    {%- elif message.role == 'tool' -%}
        {{- 'tool\n' ~ message.content ~ eos_token }}
    {%- else -%}
        {{- 'user\n' ~ message.content ~ eos_token }}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- bos_token ~ 'ai' ~ '\n' }}
{%- endif -%}
"""


def test_minimax_patch_supervises_full_assistant_replies() -> None:
    sample = CanonicalSample(
        messages=[
            CanonicalMessage(role="user", content="Question", learn=False),
            CanonicalMessage(
                role="assistant",
                content="",
                reasoning_content="Inspect the picture.",
                tool_calls=[{"type": "function", "function": {"name": "crop", "arguments": {}}}],
                learn=True,
            ),
            CanonicalMessage(role="tool", content="Crop result", learn=False),
            CanonicalMessage(role="assistant", content="The answer", learn=True),
        ],
        metadata={"source_dataset": "unit-test", "row_index": 0},
    )
    conversations = [[vars(message) for message in sample.messages]]
    patch = try_patch_minimax_chat_template(sample, _MINIMAX_TEMPLATE, {"eos_token": "<eos>"})
    assert patch is not None
    original, _ = render_jinja_template(conversations, chat_template=_MINIMAX_TEMPLATE, eos_token="<eos>")
    rendered, spans = render_jinja_template(
        conversations, chat_template=patch.template, return_assistant_tokens_mask=True, **patch.kwargs
    )
    assert rendered == original
    learned = "".join(rendered[0][start:end] for start, end in spans[0])
    assert learned == (
        "<mm:think>Inspect the picture.</mm:think>]<]minimax[>[<tool_call>crop]<]minimax[>[</tool_call><eos>\n"
        "</mm:think>The answer<eos>\n"
    )
    assert try_patch_minimax_chat_template(sample, patch.template, patch.kwargs) is None


@pytest.fixture
def minimax_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE(vocab={chr(i): i for i in range(128)}, merges=[]))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", chat_template=_MINIMAX_TEMPLATE)


@pytest.mark.parametrize(
    ("learn_history", "last_turn_only", "last_role"),
    [(False, False, "assistant"), (True, True, "assistant"), (True, True, "function_call")],
)
def test_minimax_excluded_turn_remains_in_context(
    minimax_tokenizer, learn_history: bool, last_turn_only: bool, last_role: str
) -> None:
    tokenizer = minimax_tokenizer
    sample = CanonicalSample(
        messages=[
            CanonicalMessage(role="user", content="First?", learn=False),
            CanonicalMessage(
                role="assistant", content="First reply", reasoning_content="Skipped reasoning", learn=learn_history
            ),
            CanonicalMessage(role="user", content="Second?", learn=False),
            CanonicalMessage(role=last_role, content="Second reply", reasoning_content="Kept reasoning", learn=True),
        ],
        metadata={"source_dataset": "unit-test", "row_index": 0},
    )
    # An equivalent template may reconstruct the input dictionary, dropping
    # nonstandard fields, or use a parenthesized reasoning condition.
    assistant = "{%- if message.role == 'assistant' -%}"
    override = _MINIMAX_TEMPLATE.replace("if reasoning_content ", "if (reasoning_content) ").replace(
        assistant,
        "{%- set message = dict(role=message.role, content=message.content, "
        "reasoning_content=message.reasoning_content, tool_calls=message.tool_calls) -%}" + assistant,
    )
    ids, mask = render_with_loss_mask(
        sample,
        tokenizer=tokenizer,
        last_turn_only=last_turn_only,
        apply_chat_template_kwargs={"chat_template": override},
    )
    reference = [vars(message).copy() for message in sample.messages]
    reference[-1]["role"] = "assistant"
    assert ids.tolist() == tokenizer.apply_chat_template(reference, return_dict=False)
    assert render_to_text(sample, tokenizer=tokenizer) == tokenizer.apply_chat_template(reference, tokenize=False)
    assert sample.messages[-1].role == last_role
    assert "Skipped reasoning</mm:think>First reply" in tokenizer.decode(ids)
    assert tokenizer.decode(ids[mask.bool()]) == "<mm:think>Kept reasoning</mm:think>Second reply<eos>\n"


def test_minimax_disabled_thinking_prefills_only_the_prompt(tmp_path, minimax_tokenizer) -> None:
    tokenizer = minimax_tokenizer
    tokenizer.save_pretrained(tmp_path)
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "crop", "arguments": {}}}]},
        {"role": "tool", "content": "result"},
        {"role": "function_call", "content": "Answer", "reasoning_content": "Hidden thought"},
    ]
    metadata = {"apply_chat_template_kwargs": {"enable_thinking": False}}
    data = tmp_path / "eval.jsonl"
    history = [messages[0], {**messages[1], "role": "function_call"}, messages[2]]
    rows = [messages, history, [*history, {"role": "user", "content": "Continue"}]]
    data.write_text("".join(json.dumps({"messages": row, "metadata": metadata}) + "\n" for row in rows))
    config = SimpleNamespace(
        hf_checkpoint=str(tmp_path),
        max_tokens_per_gpu=512,
        eval_prompt_data=["eval", str(data)],
        input_key="messages",
        label_key=None,
        multimodal_keys=None,
        metadata_key="metadata",
        tool_key=None,
        system_prompt=None,
        apply_chat_template_kwargs={"enable_thinking": True},
    )
    context = (
        "user\nQ<eos>]~b]ai\n</mm:think>]<]minimax[>[<tool_call>crop]<]minimax[>[</tool_call><eos>\ntool\nresult<eos>"
    )
    cue = "]~b]ai\n</mm:think>"
    prompt = context + cue
    assert render_eval_prompts(config) == [
        (prompt, "Answer", None),
        (prompt, "", None),
        (context + "user\nContinue<eos>" + cue, "", None),
    ]
    sample = CanonicalSample(
        messages=[CanonicalMessage(**msg, learn=msg["role"] in ("assistant", "function_call")) for msg in messages],
        metadata={**metadata, "source_dataset": "test", "row_index": 0},
    )
    ids, mask = render_with_loss_mask(
        sample, tokenizer=tokenizer, apply_chat_template_kwargs=config.apply_chat_template_kwargs
    )
    assert tokenizer.decode(ids) == prompt + "Answer<eos>\n"
    assert (
        tokenizer.decode(ids[mask.bool()])
        == "]<]minimax[>[<tool_call>crop]<]minimax[>[</tool_call><eos>\nAnswer<eos>\n"
    )
