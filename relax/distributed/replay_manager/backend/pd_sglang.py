# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded P/D routing manifests; bodies are published by their owning
engine."""

from concurrent.futures import Future
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np

from ..codecs import moe_route_codec
from ..ref_data import MoERouteSpan, ReplayRef, moe_route_manifest, validate_sample


def disaggregation_phase(processor: Any) -> str | None:
    mode = getattr(processor, "disaggregation_mode", None)
    value = getattr(mode, "value", mode)
    return value if value in ("prefill", "decode") else None


@dataclass(frozen=True)
class PDManifest:
    phase: str
    rid: str
    prompt: int
    completion: int
    start: int
    segments: tuple[MoERouteSpan, ...]

    def to_dict(self) -> dict:
        return {
            "replay_pd": {
                "version": 1,
                "phase": self.phase,
                "rid": self.rid,
                "prompt_tokens": self.prompt,
                "completion_tokens": self.completion,
                "start": self.start,
                "segments": [
                    {"start": span.start, "stop": span.stop, "ref": span.ref.to_dict()} for span in self.segments
                ],
            }
        }

    @classmethod
    def from_dict(cls, value: dict) -> "PDManifest":
        data = value.get("replay_pd")
        fields = {"version", "phase", "rid", "prompt_tokens", "completion_tokens", "start", "segments"}
        if (
            not isinstance(data, dict)
            or set(data) != fields
            or type(data["version"]) is not int
            or data["version"] != 1
        ):
            raise ValueError("Invalid P/D replay manifest version or fields")
        phase, rid = data["phase"], data["rid"]
        prompt, completion, start = (data[key] for key in ("prompt_tokens", "completion_tokens", "start"))
        if (
            phase not in ("prefill", "decode", "merged")
            or not isinstance(rid, str)
            or not rid
            or len(rid) > 1024
            or any(type(n) is not int for n in (prompt, completion, start))
            or not 0 <= start <= prompt
            or prompt < 1
            or completion < 0
            or (phase == "prefill" and completion != 1)
        ):
            raise ValueError("Invalid P/D replay request identity or token range")
        items = data["segments"]
        if not isinstance(items, list) or len(items) > {"prefill": 2, "decode": 1, "merged": 3}[phase]:
            raise ValueError("P/D replay manifest has too many segments")
        cursor = prompt if phase == "decode" else start
        end = max(cursor, prompt + completion - 1)
        spans, records, shape = [], set(), None
        for item in items:
            if not isinstance(item, dict) or set(item) != {"start", "stop", "ref"}:
                raise ValueError("Invalid P/D replay segment")
            ref = ReplayRef.from_dict(item["ref"])
            begin, stop = item["start"], item["stop"]
            dimensions = (ref.owner, ref.run, ref.layers, ref.topk)
            if (
                type(begin) is not int
                or type(stop) is not int
                or not cursor == begin < stop <= end
                or ref.kind != "moe"
                or ref.version != 2
                or ref.rows != stop - begin
                or ref.record in records
                or (shape is not None and shape != dimensions)
            ):
                raise ValueError("P/D replay segments must cover their owning phase exactly")
            # The handoff row is separate so a zero-token D response can omit it.
            if phase == "prefill" and stop != (prompt - 1 if begin < prompt - 1 else prompt):
                raise ValueError("P/D prefill must isolate its handoff row")
            spans.append(MoERouteSpan(ref, begin, stop))
            records.add(ref.record)
            shape, cursor = dimensions, stop
        if cursor != end:
            raise ValueError("P/D replay manifest is missing rows")
        return cls(phase, rid, prompt, completion, start, tuple(spans))

    def routes(self, tokens: list[int]) -> dict | None:
        if self.phase != "merged" or len(tokens) != self.prompt + self.completion - self.start:
            raise ValueError("P/D replay manifest does not match the accepted response")
        if not self.segments:
            return None
        spans = tuple(
            MoERouteSpan(span.ref, span.start - self.start, span.stop - self.start) for span in self.segments
        )
        value = moe_route_manifest(spans, tokens)
        validate_sample({"moe": value}, tokens)
        return value


class PDPublication:
    """One request owns every per-phase writer until the HTTP handoff
    settles."""

    def __init__(self, phase: str, req: Any):
        self.phase = phase
        self.start = getattr(req, "routed_experts_start_len", 0)
        self.prompt = len(req.origin_input_ids)
        if type(self.start) is not int or not 0 <= self.start <= self.prompt or not self.prompt:
            raise ValueError("Invalid P/D routed_experts_start_len")
        self.publications = {}
        self._cpu_slots: np.ndarray | None = None
        self._cpu_slot_stop = self.start

    def _remember_slots(self, start: int, slots: np.ndarray) -> None:
        stop = min(start + len(slots), self.prompt)
        begin = max(start, self.start)
        if begin >= stop or begin > self._cpu_slot_stop:
            return  # Cached prefix mapping is absent; retain the terminal fallback.
        if self._cpu_slots is None:
            self._cpu_slots = np.empty(self.prompt - self.start, dtype=np.int64)
        overlap = min(stop, self._cpu_slot_stop)
        if begin < overlap and not np.array_equal(
            self._cpu_slots[begin - self.start : overlap - self.start], slots[begin - start : overlap - start]
        ):
            raise ValueError("P/D prefill capture changed a stable slot mapping")
        self._cpu_slots[begin - self.start : stop - self.start] = slots[begin - start : stop - start]
        self._cpu_slot_stop = max(stop, self._cpu_slot_stop)

    def abort(self) -> None:
        errors = []
        for publication in self.publications.values():
            try:
                publication.abort()
            except Exception as error:
                errors.append(error)
        if errors:
            for error in errors[1:]:
                errors[0].add_note(f"Additional P/D publication cleanup failure: {error!r}")
            raise errors[0]

    def advance(self, processor, req, target, capturer, manager, *, final, engine_publisher, prefill_slots=None):
        from .sglang import _first_live_row, _snapshot_layer

        prompt = self.prompt
        if prefill_slots is not None:
            if self.phase != "prefill":
                raise ValueError("Prefill capture slots cannot be used by decode")
            self._remember_slots(*prefill_slots)
            # An asynchronous copy contains only this forward's computed rows.
            # Missing cached prefix rows must not trigger another GPU D2H here.
            if self._cpu_slot_stop < min(prompt, target):
                return None
        ranges = (
            [(self.start, prompt - 1), (max(self.start, prompt - 1), prompt)]
            if self.phase == "prefill"
            else [(prompt, target)]
        )
        for start, limit in ranges:
            stop = min(limit, target)
            if stop <= start:
                continue
            host = capturer.host_cache if hasattr(capturer, "host_cache") else capturer.get_host_cache()
            buffer = host.buffer
            if buffer.device.type != "cpu" or str(buffer.dtype) != "torch.int32" or buffer.ndim != 3:
                raise RuntimeError("Replay streaming requires completed int32 CPU capture storage")
            codec = getattr(capturer, "publication_codec", None)
            if start not in self.publications:
                config = getattr(getattr(processor, "model_config", None), "hf_text_config", None)
                experts = getattr(config, "num_experts", None) or getattr(config, "n_routed_experts", None)
                self.publications[start] = manager.register_producer({"moe"}).begin(
                    kind="moe",
                    layers=buffer.shape[1],
                    topk=capturer.topk_size if codec is not None else buffer.shape[2],
                    codec=codec.name if codec is not None else moe_route_codec(experts),
                    engine_publisher=engine_publisher,
                )
            publication = self.publications[start]
            rows = stop - start
            if rows < publication.rows:
                raise RuntimeError("Finalized P/D range overlaps published replay chunks")
            end = rows if final else rows // publication.chunk_rows * publication.chunk_rows
            if end <= publication.rows:
                continue
            flush = getattr(capturer, "_flush_pending_scatter", None)
            if flush is not None:
                flush()
            first = _first_live_row(req, start, publication.rows, end)
            kv = getattr(req, "kv", req)
            if self._cpu_slots is not None and self._cpu_slot_stop >= start + end:
                slots = self._cpu_slots[start + first - self.start : start + end - self.start]
            else:
                slots = (
                    processor.req_to_token_pool.req_to_token[kv.req_pool_idx][start + first : start + end]
                    .cpu()
                    .numpy()
                )
            if len(slots) != end - first or np.any(slots < 0) or np.any(slots >= len(buffer)):
                raise ValueError("P/D replay capture slot range is invalid")
            cache = buffer.numpy()
            while publication.rows < end:
                offset = publication.rows
                tail = min(offset + publication.chunk_rows, end)
                chunk_slots = slots[max(0, offset - first) : max(0, tail - first)]
                # Encoded captures are indexed by absolute sequence position, including the P prefix.
                chunk = range(start + offset, start + tail)
                publication.append(
                    len(chunk),
                    (lambda layer: capturer.snapshot_layer(chunk_slots, layer, chunk.stop))
                    if codec is not None
                    else (lambda layer: _snapshot_layer(cache, chunk_slots, layer, req, chunk)),
                    encoded_width=capturer.encoded_width(chunk.stop) if codec is not None else None,
                )
        if not final:
            return None
        prompt_ids = req.origin_input_ids
        unpadded = getattr(req, "origin_input_ids_unpadded", prompt_ids)
        if len(unpadded) == len(prompt_ids):
            prompt_ids = unpadded
        output_ids = getattr(req, "output_ids_through_stop", req.output_ids)
        tokens = list(prompt_ids) + list(output_ids)
        if target != len(tokens) - 1 or (self.phase == "prefill" and len(output_ids) != 1):
            raise ValueError("P/D capture does not match the accepted token range")
        pending = {
            start: publication.finish_async(tokens[start : start + publication.rows + 1], attempt=req.rid)
            for start, publication in self.publications.items()
        }
        result, lock = Future(), Lock()

        def complete(_=None):
            with lock:
                if result.done() or not all(future.done() for future in pending.values()):
                    return
                try:
                    spans = tuple(
                        MoERouteSpan(future.result(), start, start + future.result().rows)
                        for start, future in sorted(pending.items())
                    )
                    manifest = PDManifest(self.phase, req.rid, prompt, len(output_ids), self.start, spans)
                    PDManifest.from_dict(manifest.to_dict())
                    result.set_result(manifest)
                except BaseException as error:
                    result.set_exception(error)

        for future in pending.values():
            future.add_done_callback(complete)
        complete()
        return result
