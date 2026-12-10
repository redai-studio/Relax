# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point for manager-owned indexer replay channels.

Adapted from the Replay Manager draft aaebc836 (PR #730).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from relax.distributed.replay_manager.consumer import ConsumerRecord, ConsumerSource
from relax.distributed.replay_manager.core import ConsumerChannel, ConsumerConsumptionError, ConsumerPhase


_VALID_STAGES = {"fallthrough", "replay_forward", "replay_backward"}


class _LayerIndexerReplay:
    def __init__(self) -> None:
        self.channel = ConsumerChannel("indexer")

    @property
    def entries(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self.channel.entries

    @property
    def forward_index(self) -> int:
        return self.channel.forward_index

    @forward_index.setter
    def forward_index(self, value: int) -> None:
        self.channel.forward_index = value

    @property
    def backward_index(self) -> int:
        return self.channel.backward_index

    @backward_index.setter
    def backward_index(self, value: int) -> None:
        self.channel.backward_index = value

    def record(self, topk: torch.Tensor, row_valid: torch.Tensor) -> None:
        if topk.ndim != 2 or topk.dtype != torch.int32:
            raise ValueError(f"indexer top-k must be 2-D int32, got shape={tuple(topk.shape)}, dtype={topk.dtype}")
        if row_valid.ndim != 1 or row_valid.dtype != torch.bool or row_valid.shape[0] != topk.shape[0]:
            raise ValueError(
                "indexer replay row-valid mask must be 1-D bool with the same row count as top-k, "
                f"got topk={tuple(topk.shape)}, row_valid={tuple(row_valid.shape)}/{row_valid.dtype}"
            )
        self.channel.bind(ConsumerRecord("indexer", len(self.entries), (topk, row_valid)))

    def pop(
        self, stage: str, *, materialize: bool = True, microbatch_id: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | ConsumerSource:
        if stage not in ("replay_forward", "replay_backward"):
            raise ValueError(f"Cannot pop indexer replay in stage {stage!r}")
        index = self.forward_index if stage == "replay_forward" else self.backward_index
        try:
            return self.channel.consume(
                stage, advance_before_lookup=True, materialize=materialize, microbatch_id=microbatch_id
            )
        except IndexError:
            if index < len(self.entries):
                raise
            raise RuntimeError(
                f"Indexer replay {stage} consumed more microbatches than recorded: index={index}, "
                f"recorded={len(self.entries)}"
            ) from None


class IndexerReplay:
    """Step-local indexer choices, keyed by global one-based layer number."""

    _enabled = False
    _phase = ConsumerPhase()
    _layers: dict[int, _LayerIndexerReplay] = {}

    @classmethod
    def begin_step(cls, layer_numbers: list[int]) -> None:
        cls._release_sources()
        cls._enabled = True
        cls._phase.set("fallthrough")
        cls._layers = {number: _LayerIndexerReplay() for number in dict.fromkeys(layer_numbers)}

    @classmethod
    def is_enabled(cls) -> bool:
        return cls._enabled

    @classmethod
    def get_stage(cls) -> str:
        return cls._phase.get()

    @classmethod
    def set_stage(cls, stage: str) -> None:
        if stage not in _VALID_STAGES:
            raise ValueError(f"Invalid indexer replay stage {stage!r}; expected one of {sorted(_VALID_STAGES)}")
        cls._phase.set(stage)

    @classmethod
    @contextmanager
    def forward_stage(cls) -> Iterator[None]:
        """Use the forward cursor during a train forward, then restore backward
        replay."""
        old_stage = cls._phase.get()
        switch_stage = cls._enabled and old_stage == "replay_backward"
        if switch_stage:
            cls._phase.enter_forward()
        try:
            yield
        finally:
            if switch_stage:
                cls._phase.set(old_stage)

    @classmethod
    def record(
        cls,
        layer_number: int,
        topk: torch.Tensor,
        row_valid: torch.Tensor,
    ) -> None:
        try:
            replay = cls._layers[layer_number]
        except KeyError as exc:
            raise RuntimeError(f"Unexpected indexer replay layer {layer_number}") from exc
        replay.record(topk, row_valid)

    @classmethod
    def read(cls, layer_number: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Consume one local microbatch; chunked models slice the returned
        rows."""
        if not cls._enabled or cls._phase.get() == "fallthrough":
            return None
        try:
            replay = cls._layers[layer_number]
        except KeyError as exc:
            raise RuntimeError(f"Missing rollout indexer replay for layer {layer_number}") from exc
        return replay.pop(cls._phase.get())

    @classmethod
    def _checkpoint_token(cls, layer_number: int) -> tuple[_LayerIndexerReplay, int]:
        if not cls._enabled or cls._phase.get() != "replay_forward":
            raise RuntimeError("QSA checkpoint capture requires forward indexer replay")
        try:
            replay = cls._layers[layer_number]
        except KeyError as exc:
            raise RuntimeError(f"Missing rollout indexer replay for layer {layer_number}") from exc
        return replay, replay.forward_index

    @classmethod
    def _consume_cached(cls, layer_number: int, token: tuple[_LayerIndexerReplay, int]) -> None:
        """Validate and advance a checkpoint's backward record without I/O."""
        if not cls._enabled or cls._phase.get() != "replay_backward":
            raise RuntimeError("Cached QSA selection requires backward indexer replay")
        replay = cls._layers.get(layer_number)
        if replay is None or replay is not token[0]:
            raise RuntimeError("Cached QSA selection belongs to a different replay step or layer")
        replay.pop("replay_backward", materialize=False, microbatch_id=token[1])

    @classmethod
    def replay(cls, layer_number: int, computed_topk: torch.Tensor | None) -> torch.Tensor | None:
        if not cls._enabled or cls._phase.get() == "fallthrough":
            return computed_topk
        try:
            replay = cls._layers[layer_number]
        except KeyError as exc:
            raise RuntimeError(f"Missing rollout indexer replay for Indexer layer {layer_number}") from exc

        rollout_topk, row_valid = replay.pop(cls._phase.get())
        if computed_topk is None:
            return None
        if rollout_topk.shape != computed_topk.shape:
            raise RuntimeError(
                f"indexer replay shape mismatch at layer {layer_number}: "
                f"rollout={tuple(rollout_topk.shape)}, trainer={tuple(computed_topk.shape)}"
            )
        if rollout_topk.device != computed_topk.device or row_valid.device != computed_topk.device:
            raise RuntimeError(
                f"indexer replay device mismatch at layer {layer_number}: "
                f"rollout={rollout_topk.device}, mask={row_valid.device}, trainer={computed_topk.device}"
            )
        return torch.where(row_valid.unsqueeze(1), rollout_topk, computed_topk)

    @classmethod
    def reset_forward(cls, require_consumed: bool = True) -> None:
        for layer_number, replay in cls._layers.items():
            try:
                replay.channel.reset_forward(require_consumed=require_consumed)
            except ConsumerConsumptionError as exc:
                raise RuntimeError(
                    f"Indexer layer {layer_number} consumed {exc.consumed}/{exc.recorded} "
                    "forward indexer replay microbatches"
                ) from None

    @classmethod
    def finish_step(cls, expect_backward: bool) -> None:
        for layer_number, replay in cls._layers.items():
            try:
                replay.channel.check_consumed(expect_backward=expect_backward)
            except ConsumerConsumptionError as exc:
                phase = "training-forward" if exc.phase == "replay_forward" else "recompute-backward"
                raise RuntimeError(
                    f"Indexer layer {layer_number} consumed {exc.consumed}/{exc.recorded} "
                    f"{phase} indexer replay microbatches"
                ) from None
        cls.clear()

    @classmethod
    def clear(cls) -> None:
        cls._release_sources()
        cls._enabled = False
        cls._phase.set("fallthrough")
        cls._layers = {}

    @classmethod
    def _release_sources(cls) -> None:
        error = None
        for layer in cls._layers.values():
            try:
                layer.channel.release_sources()
            except Exception as exc:
                error = error or exc
        if error is not None:
            raise error


def maybe_replay_indexer_topk(layer_number: int, computed_topk: torch.Tensor | None) -> torch.Tensor | None:
    return IndexerReplay.replay(layer_number, computed_topk)
