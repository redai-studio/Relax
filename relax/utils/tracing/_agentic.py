# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Full Session-owned trace data, retained across generation pauses."""

from __future__ import annotations

import copy
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any

from relax.utils.agentic_obs.records import strip_media
from relax.utils.agentic_obs.writers import best_effort
from relax.utils.tracing._runtime import (
    Stage,
    enabled,
    iteration_attributes,
    model_name,
    stages,
)


if TYPE_CHECKING:
    from argparse import Namespace

    from relax.agentic.observability import SessionObservation
    from relax.agentic.pipeline import SessionSpec
    from relax.agentic.session.service import ResidentGroup


def _timestamps(value: Any) -> Any:
    if isinstance(value, list):
        return [_timestamps(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if item is None:
            continue
        if key in ("started_at", "finished_at"):
            if isinstance(item, str):
                item = datetime.fromisoformat(item.replace("Z", "+00:00")).timestamp()
            key = "start_time" if key == "started_at" else "end_time"
        result[key] = _timestamps(item)
    return result


def _request_data(call: dict[str, Any], states: dict[str, dict[str, Any]], *, model: str | None) -> dict[str, Any]:
    fields = (
        "request_id",
        "started_at",
        "finished_at",
        "status",
        "parent_state_hash",
        "resp_state_hash",
        "finish_reason",
    )
    request = {key: call[key] for key in fields if key in call}
    request["model"] = model
    messages = _state_messages(call.get("parent_state_hash"), states)
    if messages is not None:
        request["input_messages"] = messages
    response = states.get(call.get("resp_state_hash"))
    if response is not None and response["type"] == "resp":
        request["response_messages"] = response["messages_delta"]
    if (usage := call.get("usage")) is not None:
        request["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens") if key in usage}
    request["attempts"] = [
        {"backend_request_id": attempt["backend_request_id"]} if "backend_request_id" in attempt else {}
        for attempt in call.get("attempts", [])
    ]
    return _timestamps(request)


def _state_messages(state_hash: str | None, states: dict[str, dict[str, Any]]) -> list[dict[str, Any]] | None:
    if state_hash is None:
        return None
    path = []
    seen = set()
    while state_hash is not None:
        if state_hash in seen or state_hash not in states:
            return None
        seen.add(state_hash)
        state = states[state_hash]
        path.append(state["messages_delta"])
        state_hash = state["parent_hash"]
    return [message for messages in reversed(path) for message in messages]


class SessionTrace:
    """Session-owned spans, with explicit start, data collection and finish.

    An unconfigured instance is inactive. Construction never starts a span.
    """

    def __init__(
        self,
        args: Namespace | None = None,
        *,
        group: ResidentGroup | None = None,
        spec: SessionSpec | None = None,
    ) -> None:
        self._args = args
        self._group = group
        self._spec = spec
        self.sample_span: Stage | None = None
        self.agent_span: Stage | None = None

    @best_effort
    def start(self) -> None:
        if (
            self._args is None
            or self._spec is None
            or self._group is None
            or self.sample_span is not None
            or not enabled()
        ):
            return
        spec, group = self._spec, self._group
        self.session_id = spec.session_id
        self.step: int | None = None
        self._agent_trace_ids: dict[str, None] = {}
        self.exports: list[dict[str, Any]] = []
        self.states: dict[str, dict[str, Any]] = {}
        self.external_links: list[Any] = []
        self.execution = {"start_time": time.time()}
        self.input: dict[str, Any] = {}
        self._label = spec.label
        purpose = "evaluation" if group.rollout_mode == "eval" else "training"
        self.reward_key = getattr(self._args, "reward_key", None)
        if group.rollout_mode == "eval":
            self.reward_key = getattr(self._args, "eval_reward_key", None) or self.reward_key
        self.sample_span = stages.rollout_sample(
            sample_index=spec.index,
            group_index=spec.group_index,
            session_id=self.session_id,
            group_id=group.group_id,
            type="agentic",
            model_name=model_name(self._args),
            purpose=purpose,
            parent=None,
            parent_headers=spec.trace_headers,
        )
        self.agent_span = stages.agent_run(
            agent_name=self._args.agent_command,
            session_id=self.session_id,
            group_id=group.group_id,
            parent=self.sample_span,
            inherit_step=False,
            purpose=purpose,
            attributes={"rl.group.expected_sessions": len(group.result_cells)},
        )
        self._group = None
        self._spec = None

    @best_effort
    def record_config(self, *, input_payload: dict[str, Any], sampling_params: dict[str, Any]) -> None:
        if self.sample_span is None:
            return
        config = {
            "model": getattr(self._args, "hf_checkpoint", None),
            "input_payload": input_payload,
            "sampling_config": sampling_params,
            "label": self._label,
        }
        self.input = strip_media([config])[0]
        payload = self.input["input_payload"]
        self.input["tools"] = payload.get("tools", [])
        if payload.get("messages") is not None:
            self.sample_span.data("rl.sample.input", payload["messages"])

    @best_effort
    def record_chat_trace_id(self, headers: dict[str, str]) -> None:
        if self.agent_span is None:
            return
        from opentelemetry.context import Context
        from opentelemetry.trace import format_trace_id, get_current_span
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        context = TraceContextTextMapPropagator().extract(headers, context=Context())
        incoming = get_current_span(context).get_span_context()
        if incoming.is_valid:
            self._agent_trace_ids[format_trace_id(incoming.trace_id)] = None

    @best_effort
    def record_step(self, step: int) -> None:
        if self.sample_span is None or self.step is not None:
            return
        self.step = step

    @best_effort
    def record_execution_end(self, error: BaseException | None) -> None:
        if self.sample_span is None:
            return
        self.execution.update(end_time=time.time(), result="failed" if error else "completed")
        if error:
            self.execution["reason"] = f"{type(error).__name__}: {error}"
        else:
            self.execution.pop("reason", None)

    @best_effort
    def record_states(self, forest: Any, *, retrying: bool = False) -> None:
        if self.sample_span is None or forest is None:
            return
        # Cleanup of the retired attempt can finish after its replacement.
        if not retrying or not self.states:
            self.external_links = copy.deepcopy(forest.static_metadata.get("external_links", []))
        for node in forest.nodes_by_hash.values():
            if retrying and node.state_hash in self.states:
                continue
            self.states[node.state_hash] = {
                "hash": node.state_hash,
                "parent_hash": node.parent_state_hash,
                "type": node.kind,
                "messages_delta": strip_media(node.messages_delta),
                "request_id": node.export_metadata_patch.get("request_id"),
                "tools": strip_media(node.tools) if node.tools is not None else None,
            }

    @best_effort
    def record_exports(self, prepared: list[tuple[str, dict[str, Any]]], start_time: float) -> None:
        if self.sample_span is None:
            return
        end_time = time.time()
        self.exports = []
        versions = list(
            dict.fromkeys(
                str(version)
                for _, payload in prepared
                for version in (payload["sample_payload"].get("weight_versions") or ())
                if version not in (None, "")
            )
        )
        if versions:
            self.sample_span.set("rl.model.versions", versions)
        for state_hash, payload in prepared:
            sample = payload["sample_payload"]
            item = {
                "export_id": str(sample["sample_export_id"]),
                "name": payload["name"],
                "leaf_state_hash": state_hash,
                "start_time": start_time,
                "end_time": end_time,
                "result": "completed",
                "response_tokens": sample["response_length"],
            }
            if sample.get("reward") is not None:
                item.update(reward=copy.deepcopy(sample["reward"]), reward_source="agent")
            self.exports.append(item)

    @best_effort
    def _finish_data(self, observation: SessionObservation | None) -> None:
        if self.agent_span is None:
            return
        if self._agent_trace_ids:
            self.agent_span.set("rl.agent_trace_ids", list(self._agent_trace_ids))
        calls = list(observation.calls.values()) if observation is not None else []
        committed = [call for call in calls if call.get("resp_state_hash")]
        self.agent_span.set("rl.rollout.assignment", "assigned" if self.step is not None else "unassigned")
        if observation is not None:
            self.agent_span.set("rl.session.turn_count", len(committed))
        self.agent_span.set("rl.session.export_count", len(self.exports))
        if self.step is not None:
            for key, value in iteration_attributes(self.step).items():
                self.agent_span.set(key, value)
        if (
            observation is not None
            and all("usage" in request for request in committed)
            and len(committed) == len(calls)
        ):
            self.agent_span.set(
                "rl.session.output_tokens", sum(request["usage"]["completion_tokens"] for request in committed)
            )
        tools: dict[str, dict[str, Any]] = {}
        for state in self.states.values():
            for message in state["messages_delta"]:
                for call in message.get("tool_calls", []):
                    identity = call.get("id")
                    if identity:
                        tools.setdefault(identity, {"tool_call_id": identity}).update(
                            copy.deepcopy(call.get("function", {}))
                        )
                identity = message.get("tool_call_id")
                if identity:
                    tools.setdefault(identity, {"tool_call_id": identity})["return_message"] = copy.deepcopy(message)
        data = {
            "execution": self.execution,
            "input": self.input,
            "requests": [_request_data(call, self.states, model=self.input.get("model")) for call in calls],
            "states": list(self.states.values()),
            "tools": list(tools.values()),
            "exports": self.exports,
        }
        if self.external_links:
            data["external_links"] = self.external_links
        self.agent_span.data("rl.trajectory.data", data)

    @best_effort
    def finish(
        self,
        success: bool,
        error: RuntimeError | None = None,
        observation: SessionObservation | None = None,
    ) -> None:
        if self.sample_span is None:
            return
        failure = observation.failure if observation is not None else None
        if success:
            status = "completed"
        elif (failure and failure[1] == "selection") or (failure is None and error is None):
            status = "cancelled"
        else:
            status = "failed"
            if error is None and failure is not None:
                error = RuntimeError(f"{failure[0]}: {failure[2]}")

        end_time = self.sample_span.freeze_end()
        if self.agent_span is not None:
            self.agent_span.freeze_end(end_time)
        try:
            self.sample_span.set("rl.sample.status", status)
            self._finish_data(observation)
            responses = []
            for exported in self.exports:
                node = self.states.get(exported["leaf_state_hash"])
                seen = set()
                while node is not None and node["hash"] not in seen:
                    seen.add(node["hash"])
                    messages = [
                        message
                        for message in node["messages_delta"]
                        if node["type"] == "resp" and message.get("role") == "assistant"
                    ]
                    if messages:
                        response = {"export_id": exported["export_id"], "name": exported["name"], "messages": messages}
                        if exported.get("reward") is not None:
                            response["reward"] = exported["reward"]
                            response["reward_key"] = self.reward_key
                        responses.append(response)
                        break
                    node = self.states.get(node["parent_hash"])
            if responses:
                self.sample_span.data("rl.sample.response", responses)
            if self.step is not None:
                for key, value in iteration_attributes(self.step).items():
                    self.sample_span.set(key, value)
        finally:
            if self.agent_span is not None:
                self.agent_span.end()
            self.sample_span.end(error)
