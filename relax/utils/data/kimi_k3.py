# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Kimi K3 SFT encoding through the checkpoint's Python XTML encoder.

K3 encodes structural segments as special tokens and message text as ordinary
text. Rendering to a string and tokenizing that string loses this distinction;
the slow TikToken tokenizer also cannot supply character offset mappings.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from relax.utils.chat_template import merge_chat_template_kwargs


if TYPE_CHECKING:
    from relax.engine.sft.dataset.sample import CanonicalSample


KIMI_K3_SFT_REQUEST = "_relax_kimi_k3_sft"
KIMI_K3_SFT_LOSS_MASK = "_relax_kimi_k3_sft_loss_mask"
_OPEN = "<|open|>"
_CLOSE = "<|close|>"
_SEP = "<|sep|>"
_END = "<|end_of_msg|>"


def _segment_builder(tokenizer: Any) -> Callable | None:
    # K2.x also calls its tokenizer TikTokenTokenizer. Detect the K3 Python
    # chat encoder, including inherited methods, rather than the class name.
    method = getattr(type(tokenizer), "apply_chat_template", None)
    namespace = getattr(method, "__globals__", {})
    builder = namespace.get("build_chat_segments") if isinstance(namespace, dict) else None
    if callable(builder) and callable(getattr(tokenizer, "_encode_text_piece", None)):
        return builder
    return None


def is_kimi_k3_tokenizer(tokenizer: Any) -> bool:
    return _segment_builder(tokenizer) is not None


def encode_kimi_k3_rollout_prompt(tokenizer: Any, prompt: str, image_count: int) -> list[int]:
    """Encode one raw SGLang media slot per image, without HF image framing.

    Keep the original prompt for the training processor: it replaces the HF
    placeholder with dimensions and expands the feature span. SGLang performs
    that expansion itself on the single media token sent here.
    """
    placeholder = "<|kimi_image_placeholder|>"
    found = prompt.count(placeholder)
    if found != image_count:
        raise ValueError(f"Kimi K3 rollout expects {image_count} image placeholders, found {found}.")
    # Use the HF call path directly: K3's encode(**kwargs) delegates to it
    # after emitting a warning for every request.
    ids = tokenizer(prompt.replace(placeholder, "<|media_pad|>"), add_special_tokens=False)["input_ids"]
    media_id = tokenizer.convert_tokens_to_ids("<|media_pad|>")
    if ids.count(media_id) != image_count:
        raise ValueError(
            "Kimi K3 rollout requires exactly one media token per image; ambiguous media tokens in prompt."
        )
    return ids


def response_token_ids(tokenizer: Any, token_ids: list[int]) -> list[int]:
    """Preserve generated token IDs for K3's native SGLang parsers."""
    return token_ids


def order_messages(
    messages: list[dict[str, Any]],
    previous_message: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Match K3 XTML's ``tool_call_id`` reordering before extracting media."""
    from relax.utils.data.processing_utils import order_tool_result_messages

    return order_tool_result_messages(messages, previous_message)


def _assistant_tool_stub(previous_message: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(previous_message, dict) or previous_message.get("role") != "assistant":
        return None
    tool_calls = previous_message.get("tool_calls")
    if not isinstance(tool_calls, list) or not tool_calls:
        return None
    stub_calls: list[dict[str, Any]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            return None
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        name = function.get("name") if isinstance(function, dict) else None
        if not name:
            return None
        entry: dict[str, Any] = {
            "type": call.get("type", "function"),
            "function": {"name": name, "arguments": "{}"},
        }
        if call.get("id") is not None:
            entry["id"] = call["id"]
        stub_calls.append(entry)
    return {"role": "assistant", "content": "", "tool_calls": stub_calls}


def _has_leading_tool_message(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            return False
        if role == "tool":
            return True
    return False


def render_agentic_prompt(
    render: Callable[[list[dict[str, Any]], list[dict[str, Any]]], tuple[str, str, str | None]],
    tokenizer: Any,
    messages: list[dict[str, Any]],
    context: list[dict[str, Any]],
    previous_message: dict[str, Any] | None,
    previous_token: int | None,
    *,
    chat_template: str | None = None,
) -> tuple[str, str, str | None]:
    """Render tool deltas with the preceding assistant call stub for K3 XTML.

    Stubs tool arguments to ``"{}"`` so malformed model JSON cannot break delta
    rendering, and preserves ``<|end_of_msg|>`` when the prior turn stopped
    before emitting it.
    """
    if not context or not _has_leading_tool_message(messages) or not is_kimi_k3_tokenizer(tokenizer):
        return render(messages, context)
    assistant_stub = _assistant_tool_stub(previous_message)
    if assistant_stub is None:
        return render(messages, context)
    prompt, prefix, generation_prompt = render(messages, [*context, assistant_stub])
    if not prompt.startswith(prefix):
        raise ValueError("Kimi K3 tool results changed the rendered assistant prefix.")
    end_of_msg_id = tokenizer.convert_tokens_to_ids(_END)
    if previous_token is not None and end_of_msg_id is not None and previous_token != end_of_msg_id:
        prefix = prefix.removesuffix(_END)
    return prompt[len(prefix) :], "", generation_prompt


def visible_content_token_spans(
    tokenizer: Any,
    token_ids: list[int],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    generation_prompt: str | None = None,
) -> list[tuple[int, int]] | None:
    """Return half-open visible ``response`` channel spans on sampled K3 IDs.

    The generation prompt already opens either ``think`` or ``response``. An
    unfinished thinking block has no visible reply, and any trailing ``tools``
    channel is excluded. Returns ``None`` when ``thinking`` is not an explicit
    boolean in ``chat_template_kwargs``.
    """
    del generation_prompt
    thinking = (chat_template_kwargs or {}).get("thinking")
    if type(thinking) is not bool:
        return None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        return None
    names = (_OPEN, _CLOSE, _SEP, _END)
    ids = [convert(name) for name in names]
    unk_id = getattr(tokenizer, "unk_token_id", None)
    convert_back = getattr(tokenizer, "convert_ids_to_tokens", None)
    if (
        any(type(value) is not int or value < 0 or (unk_id is not None and value == unk_id) for value in ids)
        or len(set(ids)) != len(ids)
        or (
            callable(convert_back) and any(convert_back(value) != name for value, name in zip(ids, names, strict=True))
        )
    ):
        raise ValueError("Kimi K3 structural token vocabulary is missing.")
    opening, closing, separator, _ = ids
    structural = set(ids)

    def header(position: int, marker: int, expected: str) -> int | None:
        if position >= len(token_ids) or token_ids[position] != marker:
            return None
        end = position + 1
        while end < len(token_ids) and token_ids[end] not in structural:
            end += 1
        if end == len(token_ids) or token_ids[end] != separator:
            return None
        decoded = tokenizer.decode(token_ids[position + 1 : end], skip_special_tokens=False)
        return end + 1 if decoded == expected else None

    start = 0
    if thinking:
        while start < len(token_ids) and token_ids[start] not in structural:
            start += 1
        after_think = header(start, closing, "think")
        if after_think is None:
            if header(start, closing, "response") is not None:
                return [(0, start)] if start > 0 else []
            return []
        after_open = header(after_think, opening, "response")
        if after_open is None:
            return []
        start = after_open
    end = start
    while end < len(token_ids) and token_ids[end] not in structural:
        end += 1
    return [(start, end)] if start < end else []


def make_kimi_k3_sft_request(
    sample: "CanonicalSample",
    apply_chat_template_kwargs: dict | None = None,
    *,
    last_turn_only: bool = False,
    ignore_empty_think: bool = False,
) -> dict[str, Any]:
    """Make a small, pickleable request shared by text and image SFT paths."""
    if sample.videos or sample.audios:
        raise ValueError("Kimi K3 SFT currently supports images only; video and audio inputs are unsupported.")
    kwargs = merge_chat_template_kwargs(
        apply_chat_template_kwargs, sample.metadata.get("apply_chat_template_kwargs"), thinking_key="thinking"
    )
    if kwargs.get("chat_template") or kwargs.pop("add_non_thinking_prefix", False):
        raise ValueError("Kimi K3 uses its Python XTML encoder; Jinja overrides and ChatML prefixes are unsupported.")
    kwargs.pop("chat_template", None)
    if kwargs.get("add_generation_prompt"):
        raise ValueError("Kimi K3 SFT requires add_generation_prompt=False.")
    kwargs["add_generation_prompt"] = False
    kwargs.setdefault("thinking_effort", "max")
    # The dataset owns length handling and the image worker owns image prompts.
    for key in ("image_prompts", "padding", "truncation", "max_length", "tokenize", "return_tensors", "return_dict"):
        if kwargs.get(key):
            raise ValueError(f"Kimi K3 SFT does not accept chat-template option {key!r}.")
        kwargs.pop(key, None)

    messages: list[dict[str, Any]] = []
    for message in sample.messages:
        content = message.content
        if isinstance(content, list):
            # Media bytes travel through the existing IPC media channel. The
            # encoder only needs their ordered positions in the conversation.
            content = [{"type": "image"} if part["type"] in ("image", "image_url") else part for part in content]
            if any(part["type"] in ("video", "video_url", "audio", "audio_url", "input_audio") for part in content):
                raise ValueError("Kimi K3 SFT currently supports images only; video and audio inputs are unsupported.")
        rendered: dict[str, Any] = {
            "role": "assistant" if message.role == "function_call" else message.role,
            "content": content,
        }
        if message.reasoning_content is not None:
            rendered["reasoning_content"] = message.reasoning_content
        if message.tool_calls is not None:
            rendered["tool_calls"] = message.tool_calls
        messages.append(rendered)
    last_user = max((i for i, message in enumerate(messages) if message["role"] == "user"), default=-1)
    return {
        "messages": messages,
        "tools": sample.tools,
        "learn": [
            message.learn and (not last_turn_only or i > last_user) for i, message in enumerate(sample.messages)
        ],
        "kwargs": kwargs,
        "ignore_empty_think": ignore_empty_think,
    }


def _read_tag(segments: list[Any], index: int) -> tuple[str, str, int] | None:
    """Read only encoder-owned XTML tags; literal text cannot open a tag."""
    segment = segments[index]
    if not segment.allow_special or segment.text not in (_OPEN, _CLOSE):
        return None
    end = index + 1
    header: list[str] = []
    while end < len(segments):
        piece = segments[end]
        if piece.allow_special:
            if piece.text != _SEP:
                raise ValueError("Kimi K3 encoder emitted an unexpected structural token in an XTML tag.")
            return segment.text, "".join(header), end + 1
        header.append(piece.text)
        end += 1
    raise ValueError("Kimi K3 encoder emitted an unterminated XTML tag.")


def encode_kimi_k3_sft(
    tokenizer: Any,
    request: dict[str, Any],
    *,
    image_prompts: list[str] | None = None,
) -> tuple[list[int], list[int]]:
    """Encode official segments once and project SFT spans without offsets."""
    builder = _segment_builder(tokenizer)
    if builder is None:
        raise ValueError("Kimi K3 SFT requires the checkpoint's Python segment tokenizer.")
    segments = builder(request["messages"], tools=request["tools"], image_prompts=image_prompts, **request["kwargs"])
    segment_mask = [0] * len(segments)
    message_index = 0
    cursor = 0
    while cursor < len(segments):
        tag = _read_tag(segments, cursor)
        if tag is None or tag[0] != _OPEN or not tag[1].startswith("message "):
            cursor += 1
            continue
        _, header, body_start = tag
        end = body_start
        while end < len(segments):
            closing = _read_tag(segments, end)
            if closing is not None and closing[:2] == (_CLOSE, "message"):
                end = closing[2]
                break
            end += 1
        if end >= len(segments) or not segments[end].allow_special or segments[end].text != _END:
            raise ValueError("Kimi K3 encoder emitted a message without its closing end_of_msg token.")
        end += 1
        # Tool declarations, thinking effort, and output constraints are
        # additional system messages inserted by the official encoder.
        if ' type="' in header:
            cursor = end
            continue
        if message_index >= len(request["messages"]):
            raise ValueError("Kimi K3 encoder emitted more conversation messages than the SFT sample.")
        role = request["messages"][message_index]["role"]
        if not header.startswith(f'message role="{role}"'):
            raise ValueError(f"Kimi K3 encoder changed the SFT message order at index {message_index}.")
        learn_start = body_start
        scaffold = _read_tag(segments, body_start)
        if role == "assistant" and scaffold is not None and scaffold[0] == _OPEN:
            if scaffold[1] not in ("think", "response"):
                raise ValueError("Kimi K3 assistant message has an unknown leading channel.")
            learn_start = scaffold[2]
            if scaffold[1] == "think" and request["ignore_empty_think"]:
                think_end = learn_start
                while think_end < end:
                    closing = _read_tag(segments, think_end)
                    if closing is not None and closing[:2] == (_CLOSE, "think"):
                        if not "".join(piece.text for piece in segments[learn_start:think_end]).strip():
                            learn_start = closing[2]
                        break
                    think_end += 1
        if request["learn"][message_index]:
            segment_mask[learn_start:end] = [1] * (end - learn_start)
        message_index += 1
        cursor = end
    if message_index != len(request["messages"]):
        raise ValueError("Kimi K3 encoder omitted one or more SFT conversation messages.")

    token_ids: list[int] = []
    loss_mask: list[int] = []
    for segment, learn in zip(segments, segment_mask):
        piece_ids = tokenizer._encode_text_piece(segment.text, allow_special_tokens=segment.allow_special)
        token_ids.extend(piece_ids)
        loss_mask.extend([learn] * len(piece_ids))
    return token_ids, loss_mask


def build_kimi_k3_image_features(processor: Any, images: list[Any]) -> dict[str, Any]:
    """Run the K3 pixel pipeline only: preprocess medias, build pixels and
    grid.

    Shared by the producer's :func:`process_kimi_k3_sft_images` and the rank-
    side rebuild worker (``--sft-image-preprocess-on-rank``), so both sides
    apply the identical processor, resize/crop config and BF16 conversion rule.
    The encoder-side ``image_prompts`` are returned for the producer; the rank-
    side rebuild must ignore them — it never re-tokenizes.
    """
    import numpy as np
    import torch

    medias = [{"type": "image", "image": image} for image in images]
    medias, image_prompts = processor.preprocess_medias(medias)
    features = processor.media_processor.preprocess(medias, return_tensors="pt")
    grid = features["grid_thws"]
    pixel_values = features["pixel_values"]
    if isinstance(pixel_values, np.ndarray):
        pixel_values = torch.from_numpy(pixel_values)
    if pixel_values.dtype == torch.float32:
        # Same rule as processor_pool._BF16_DOWNCAST_KEYS: the pixel tensor is
        # re-cast to the vision tower's weight dtype downstream, so the bf16
        # transfer form is lossless. Producer and consumer must agree on it.
        pixel_values = pixel_values.to(torch.bfloat16)
    return {
        "pixel_values": pixel_values.contiguous(),
        "image_grid_thw": grid,
        "image_prompts": image_prompts,
    }


def process_kimi_k3_sft_images(
    processor: Any,
    multimodal_inputs: dict[str, Any],
    request: dict[str, Any],
) -> dict[str, Any]:
    """Prepare images, then encode dimension prompts and expand visual
    slots."""
    import torch

    if multimodal_inputs.get("videos") or multimodal_inputs.get("audios") or multimodal_inputs.get("audio"):
        raise ValueError("Kimi K3 SFT currently supports images only; video and audio inputs are unsupported.")
    images = multimodal_inputs.get("images", [])
    features = build_kimi_k3_image_features(processor, images)
    pixel_values = features["pixel_values"]
    grid = features["image_grid_thw"]
    token_ids, loss_mask = encode_kimi_k3_sft(processor.tokenizer, request, image_prompts=features["image_prompts"])
    merge = processor.media_processor.media_proc_cfg["merge_kernel_size"]
    merge_h, merge_w = (int(merge), int(merge)) if isinstance(merge, (int, float)) else map(int, merge)
    if merge_h <= 0 or merge_w <= 0:
        raise ValueError("Kimi K3 image merge dimensions must be positive.")
    lengths: list[int] = []
    for temporal, height, width in grid.tolist():
        if temporal != 1 or height <= 0 or width <= 0 or height % merge_h or width % merge_w:
            raise ValueError(f"Kimi K3 SFT received an invalid image grid: {(temporal, height, width)}.")
        lengths.append((height // merge_h) * (width // merge_w))
    if len(lengths) != len(images):
        raise ValueError("Kimi K3 image grid count does not match the input images.")
    placeholder_id = processor.tokenizer.convert_tokens_to_ids("<|media_pad|>")
    expanded_ids: list[int] = []
    expanded_mask: list[int] = []
    image_index = 0
    for token_id, learn in zip(token_ids, loss_mask):
        repeats = 1
        if token_id == placeholder_id:
            if image_index >= len(lengths):
                raise ValueError("Kimi K3 prompt has more media_pad placeholders than image grids.")
            repeats = lengths[image_index]
            image_index += 1
            # Visual inputs are conditioning, including images in assistant turns.
            learn = 0
        expanded_ids.extend([token_id] * repeats)
        expanded_mask.extend([learn] * repeats)
    if image_index != len(lengths):
        raise ValueError("Kimi K3 prompt has fewer media_pad placeholders than image grids.")
    return {
        "input_ids": [expanded_ids],
        "pixel_values": pixel_values,
        "image_grid_thw": grid,
        KIMI_K3_SFT_LOSS_MASK: torch.tensor(expanded_mask, dtype=torch.long),
    }
