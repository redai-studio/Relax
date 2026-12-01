# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Track per-message generation regions without changing template text
output."""

from __future__ import annotations

import re
import uuid
from typing import Any


def generation_spans(
    *,
    template: str,
    reference: str,
    messages: list[dict],
    learns: list[bool],
    tools: list | None,
    template_kwargs: dict,
    tokenizer: Any,
) -> list[tuple[int, int]]:
    """Instrument the generation AST, retaining the model's filters and
    whitespace.

    Literal role tokens and repeated content are safe: only our unique markers
    are inspected. Message identity in the enclosing loop or macro identifies
    the source, including when output is assigned to a local scalar first. A
    block that has lost its source message (e.g. a macro taking only a string)
    fails explicitly rather than guessing which learn flag applies.
    """
    from jinja2 import nodes
    from jinja2.visitor import NodeTransformer
    from transformers.utils.chat_template_utils import _compile_jinja_template

    environment = _compile_jinja_template(template).environment.overlay()
    environment.globals = dict(environment.globals)
    source_labels = {id(message): learn for message, learn in zip(messages, learns)}
    labels = []
    prefix = "\ue000capture_" + uuid.uuid4().hex + ":"
    suffix = "\ue001"

    def mark(scopes: list[list], output_references: list, caller: Any) -> str:
        flags = set()
        for candidates in reversed(scopes):
            flags = {source_labels[id(candidate)] for candidate in candidates if id(candidate) in source_labels}
            if flags:
                break
        if len(flags) != 1:
            raise ValueError(
                "Cannot associate Jinja generation block with one learn value; "
                "the block must be inside a message loop or a macro receiving its source message"
            )
        label = flags.pop()
        if any(source_labels[id(value)] != label for value in output_references if id(value) in source_labels):
            raise ValueError("Jinja generation block references messages with conflicting learn values")
        value = caller()
        index = len(labels)
        labels.append(label)
        return f"{prefix}{index}:start{suffix}{value}{prefix}{index}:end{suffix}"

    class TrackGeneration(NodeTransformer):
        def __init__(self) -> None:
            self.scopes = []

        def visit_For(self, node: Any, *args: Any, **kwargs: Any) -> Any:
            targets = [node.target] if isinstance(node.target, nodes.Name) else node.target.find_all(nodes.Name)
            self.scopes.append([name.name for name in targets])
            try:
                return self.generic_visit(node, *args, **kwargs)
            finally:
                self.scopes.pop()

        def visit_Macro(self, node: Any, *args: Any, **kwargs: Any) -> Any:
            # A string-only macro must not inherit an unrelated outer message.
            previous = self.scopes
            self.scopes = [[argument.name for argument in node.args]]
            try:
                return self.generic_visit(node, *args, **kwargs)
            finally:
                self.scopes = previous

        def visit_CallBlock(self, node: Any, *args: Any, **kwargs: Any) -> Any:
            call = node.call.node
            if isinstance(call, nodes.ExtensionAttribute) and call.name == "_generation_support":
                outputs = list(node.find_all(nodes.Output))
                names = {name.name for output in outputs for name in output.find_all(nodes.Name) if name.ctx == "load"}
                # Only lexical message owners assign labels. Output references
                # detect conflicting owners; condition-only references do not.
                node.call = nodes.Call(
                    nodes.Name("_capture_mark_generation", "load"),
                    [
                        nodes.List(
                            [nodes.List([nodes.Name(name, "load") for name in scope]) for scope in self.scopes]
                        ),
                        nodes.List([nodes.Name(name, "load") for name in sorted(names)]),
                    ],
                    [],
                    None,
                    None,
                )
            return self.generic_visit(node, *args, **kwargs)

    environment.globals["_capture_mark_generation"] = mark
    tree = TrackGeneration().visit(environment.parse(template))
    compiled = environment.from_string(tree)
    kwargs = {**tokenizer.special_tokens_map, **template_kwargs}
    kwargs.pop("chat_template", None)
    kwargs.setdefault("add_generation_prompt", False)
    kwargs.update(messages=messages, tools=tools)
    marked = compiled.render(**kwargs)
    pattern = re.compile(re.escape(prefix) + r"(\d+):(start|end)" + re.escape(suffix))
    chunks = []
    spans = []
    stack = []
    position = cursor = 0
    for match in pattern.finditer(marked):
        chunk = marked[cursor : match.start()]
        chunks.append(chunk)
        position += len(chunk)
        index, kind = int(match[1]), match[2]
        if kind == "start":
            if stack and labels[index] != labels[stack[-1][0]]:
                raise ValueError("Nested Jinja generation blocks have conflicting learn values")
            stack.append((index, position))
        else:
            if not stack or stack[-1][0] != index:
                raise ValueError("Jinja transformed generation tracking markers; cannot safely locate supervision")
            _, start = stack.pop()
            if labels[index]:
                spans.append((start, position))
        cursor = match.end()
    chunks.append(marked[cursor:])
    if stack or "".join(chunks) != reference:
        raise ValueError("Jinja generation tracing changed rendered text; this template needs a dedicated adapter")
    return sorted(spans)
