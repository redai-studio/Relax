# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Read only the EP, FSDP and host Engram rows owned by this rank."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch


class Checkpoint(ExitStack):
    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards: dict[str, Any] = {}

    def tensor(self, name: str) -> Any:
        from safetensors import safe_open

        filename = self.files[name]
        if filename not in self.shards:
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"Invalid shard filename {filename}")
            self.shards[filename] = self.enter_context(safe_open(self.root / filename, framework="pt", device="cpu"))
        return self.shards[filename].get_slice(name)

    def copy_rows(
        self,
        name: str,
        dest: torch.Tensor,
        rows: int,
        start: int = 0,
        *,
        engram_digests: dict[tuple[str, int], bytes] | None = None,
    ) -> None:
        """Decode complete scale blocks even if FSDP splits a block across
        ranks."""
        weight = self.tensor(name)
        shape = list(weight.get_shape())
        block = 1
        scale = None
        dtype = weight.get_dtype()
        # Engram keeps full-width E4M3 bytes even in a BF16 checkpoint. Experts pack two E2M1 values per byte.
        packed_fp4 = dtype == "I8" or (dtype == "U8" and not name.endswith(".engram.embed.weight"))
        if dtype not in ("BF16", "F32"):
            from transformers.integrations.finegrained_fp8 import Fp8Dequantize

            decoder = Fp8Dequantize(None)
            if packed_fp4:
                shape[-1] *= 2
            scale = self.tensor(name.removesuffix(".weight") + ".scale")
            height, width = scale.get_shape()
            block = rows // height
            if block not in (1, 32) or block * height != rows or width * 32 != shape[1]:
                raise ValueError(f"Invalid scale grid for {name}")
        if shape != [rows, *dest.shape[1:]] or start + len(dest) > rows:
            raise ValueError(f"Incompatible {name} shape {shape} for {tuple(dest.shape)} at row {start}")

        def copy_block(begin: int, values: torch.Tensor, factors: torch.Tensor | None) -> None:
            if factors is not None:
                if values.dtype == torch.uint8:
                    values = values.view(torch.int8 if packed_fp4 else torch.float8_e4m3fn)
                values = decoder._dequantize_one(values, factors, output_dtype=torch.bfloat16)
            lo, hi = max(begin, start), min(begin + len(values), start + len(dest))
            dest[lo - start : hi - start].copy_(values[lo - begin : hi - begin])

        if engram_digests is not None:
            from relax.models.deepseekv41.assets import engram_blocks

            for begin, values, factors, digest in engram_blocks(weight, scale, start, start + len(dest)):
                engram_digests[name, begin] = digest
                copy_block(begin, values, factors)
            return

        step = max(1, 4194304 // math.prod(shape[1:]))
        for i in range(0, len(dest), step):
            j = min(i + step, len(dest))
            begin = (start + i) // block * block
            end = math.ceil((start + j) / block) * block
            factors = scale[begin // block : end // block] if scale is not None else None
            copy_block(begin, weight[begin:end], factors)

    def copy_parameter(self, name: str, param: torch.Tensor) -> None:
        from torch.distributed.tensor import DTensor
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        dest = param
        offset = (0,) * param.ndim
        if isinstance(param, DTensor):
            shape, offset = compute_local_shape_and_global_offset(param.shape, param.device_mesh, param.placements)
            dest = param.to_local()
            if dest.shape != shape:
                raise ValueError(f"Incompatible local shape for {name}: {dest.shape} vs {shape}")
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            if offset[2] or dest.shape[2] != param.shape[2]:
                raise ValueError(f"Unsupported column shard for {name}")
            prefix, projection = name.rsplit(".", 1)
            parts = ("w1", "w3") if projection == "gate_up_proj" else ("w2",)
            if param.shape[1] % len(parts):
                raise ValueError(f"Unexpected packed shape for {name}: {param.shape}")
            rows = param.shape[1] // len(parts)
            # EP splits experts, E-FSDP splits rows of the packed projection.
            left, right = offset[1], offset[1] + dest.shape[1]
            for expert, matrix in enumerate(dest, offset[0]):
                for index, part in enumerate(parts):
                    base = index * rows
                    start, end = max(left, base), min(right, base + rows)
                    if end > start:
                        view = matrix[start - left : end - left]
                        self.copy_rows(f"{prefix}.{expert}.{part}.weight", view, rows, start - base)
        else:
            if any(offset[1:]) or dest.shape[1:] != param.shape[1:]:
                raise ValueError(f"Expected row sharding for {name}")
            self.copy_rows(name, dest, len(param), offset[0])


@torch.no_grad()
def load_weights(
    model: torch.nn.Module,
    checkpoint: str,
    *,
    cpu_offload: bool = False,
    engram_digests: dict[tuple[str, int], bytes] | None = None,
) -> None:
    from fsdp_turbo.models.deepseek.deepseek_v41 import initialize_deepseek_v41_model
    from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import host_engram_tables

    # FSDP shards are still on meta when wrapped. Materialize them directly on
    # their home device so rollout can use the accelerator before the first forward.
    device = torch.device("cpu") if cpu_offload else torch.accelerator.current_accelerator()
    initialize_deepseek_v41_model(model, device=device, initialize_weights=False)
    tables = {id(table.weight): table for table in host_engram_tables(model)}
    with Checkpoint(Path(checkpoint)) as reader:
        for key, param in model.named_parameters():
            name = key.removeprefix("model.")
            table = tables.get(id(param))
            if table is None:
                reader.copy_parameter(name, param)
            else:
                rows = max(0, min(table.local_rows, table.logical_num_embeddings - table.row_start))
                if rows:
                    reader.copy_rows(
                        name,
                        param[:rows],
                        table.logical_num_embeddings,
                        table.row_start,
                        engram_digests=engram_digests,
                    )
                param[rows:].zero_()
        for key, buffer in model.named_buffers():
            if key.endswith("e_score_correction_bias"):
                reader.copy_parameter(key.removeprefix("model."), buffer)
