# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from relax.hot_tune.sft.protocol import PreparedUpdate, UpdatePlan

from .bindings import RuntimeArtifact, prepare_bindings


CALL_SITE = "sft.chunked_ce"
ABI = "chunked-vocab-parallel-ce-v1"


class RuntimeCrossEntropy(RuntimeArtifact):
    call_site = CALL_SITE
    abi = ABI
    level = 1
    binding_attribute = "_sft_runtime_ce"
    entry_point = "cross_entropy"

    def __init__(self, args: Namespace, inbox: Path, directory: Path, model: Sequence[torch.nn.Module]) -> None:
        super().__init__(args, inbox, directory)
        from relax.backends.megatron.model import _find_lm_output_layer

        heads = {head for chunk in model if (head := _find_lm_output_layer(chunk)) is not None}
        self.head = heads.pop() if len(heads) == 1 else None

    def plan(self, candidate: dict[str, Any]) -> UpdatePlan:
        if self.head is None:
            raise ValueError("Runtime CE requires one local language model output layer")
        return super().plan(candidate)

    def prepare(self, candidate: dict[str, Any]) -> PreparedUpdate:
        digest, module = self.load_artifact(candidate)
        implementation = self.entry(module, self.entry_point)
        self.prewarm(implementation)
        return prepare_bindings(digest, [(self.head, self.binding_attribute, implementation)], per_step=True)

    def prewarm(self, implementation: Any) -> None:
        """L1 bindings reuse an existing implementation."""
