# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import hashlib
import os
import shutil
import tempfile
import time
import uuid
from argparse import Namespace
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import mpu
from megatron.core.utils import unwrap_model

from relax.backends.megatron.checkpoint_metadata import _collective_checkpoint_probe
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger

from .topology import sft_topology_layout


logger = get_logger(__name__)


def _layout_key(args: Namespace, source: str, *, reshardable: bool = False) -> str:
    root = Path(source).resolve(strict=True)
    files = []
    for path in sorted(root.iterdir()):
        if path.suffix in {".safetensors", ".json", ".bin"} and path.is_file():
            stat = path.stat()
            files.append((path.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    parallel = sft_topology_layout(args)
    # CP partitions activations. For MoE, cache hits additionally require the
    # actual dense/expert rank-coordinate pairs in the target layout.
    parallel["dp"] *= parallel["cp"]
    parallel["cp"] = 1
    layout = (
        "megatron-hf-bf16-reshardable-v2" if reshardable else "megatron-hf-bf16-v2",
        str(root),
        str(args.params_dtype),
        {"pp": parallel["pp"]} if reshardable else parallel,
        None if reshardable else args.use_tp_pp_dp_mapping,
        files,
    )
    return hashlib.sha256(repr(layout).encode()).hexdigest()[:24]


class SFTWeightCache:
    """Session-local CPU shard cache for synchronous BF16 SFT."""

    def __init__(self, args: Namespace, source: str) -> None:
        self.stats = args._sft_trial.timings
        root = Path(args._sft_weight_cache_root)
        _collective_checkpoint_probe(lambda: root.stat() is not None)
        self.directory = root / _layout_key(args, source)
        coordinates = (mpu.get_pipeline_model_parallel_rank(), mpu.get_tensor_model_parallel_rank())
        if getattr(args, "num_experts", None):
            coordinates += (mpu.get_expert_model_parallel_rank(), mpu.get_expert_tensor_parallel_rank())
        group = get_gloo_group()
        all_coordinates = [None] * dist.get_world_size(group)
        dist.all_gather_object(all_coordinates, coordinates, group=group)
        self.shard = self.directory / ("shard-" + "-".join(map(str, coordinates)) + ".pt")
        self.writer = all_coordinates.index(coordinates) == dist.get_rank(group)
        self.expected_shards = {
            self.directory / ("shard-" + "-".join(map(str, item)) + ".pt") for item in all_coordinates
        }

    def load(self, model: list) -> bool:
        started = time.monotonic()
        hit = _collective_checkpoint_probe(lambda: all(shard.is_file() for shard in self.expected_shards))
        self.stats["cache_hit"] = False
        if not hit:
            self.stats["shard_cache_load"] = time.monotonic() - started
            return False

        states = None

        def read() -> None:
            nonlocal states
            states = torch.load(self.shard, map_location="cpu", mmap=True, weights_only=True)

        try:
            _collective_checkpoint_probe(read)
        except RuntimeError as error:
            logger.warning("SFT weight cache cannot be read, loading the fixed HF source: %s", error)
            if self.writer:
                self.shard.unlink(missing_ok=True)
            self.stats["shard_cache_load"] = time.monotonic() - started
            return False
        for module, state in zip(model, states, strict=True):
            module.load_state_dict(state, strict=True)
        torch.cuda.synchronize()
        self.stats["cache_hit"] = True
        self.stats["shard_cache_load"] = time.monotonic() - started
        return True

    def store(self, model: list) -> None:
        if not self.writer:
            return
        started = time.monotonic()
        self.directory.mkdir(mode=0o700, exist_ok=True)
        path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as handle:
                path = Path(handle.name)
                torch.save([module.state_dict() for module in model], handle)
            os.replace(path, self.shard)
        except (OSError, RuntimeError) as error:
            logger.warning("SFT weight shard was not cached: %s", error)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        self.stats["shard_cache_publish"] = time.monotonic() - started


class SFTReshardableWeightCache:
    """Keep a single immutable Megatron weight snapshot for all trial
    layouts."""

    def __init__(self, args: Namespace, source: str) -> None:
        self.stats = args._sft_trial.timings
        self.directory = Path(args._sft_weight_cache_root) / _layout_key(args, source, reshardable=True)

    @staticmethod
    def _sharded_state(model: list) -> dict:
        metadata = {"dp_cp_group": mpu.get_data_parallel_group(with_context_parallel=True)}
        state = {}

        def prepare() -> None:
            state.update(
                (f"model{index}", chunk.sharded_state_dict(metadata=metadata))
                for index, chunk in enumerate(unwrap_model(model))
            )

        _collective_checkpoint_probe(prepare)
        return state

    def load(self, model: list) -> bool:
        from megatron.core import dist_checkpointing
        from torch.distributed.checkpoint import CheckpointException

        started = time.monotonic()
        self.stats["cache_hit"] = False
        if not _collective_checkpoint_probe(lambda: (self.directory / "metadata.json").is_file()):
            self.stats["shard_cache_load"] = time.monotonic() - started
            return False

        def load_and_install() -> None:
            try:
                state = dist_checkpointing.load(sharded_state, str(self.directory), strict="raise_all")
            except CheckpointException as error:
                raise RuntimeError("Distributed checkpoint read failed") from error
            for index, chunk in enumerate(unwrap_model(model)):
                state_dict = state[f"model{index}"]
                current = chunk.state_dict()
                # Native grouped expert checkpoints express TE extra state per
                # expert. These BF16 trials use the target module's fresh TE
                # state and restore every parameter and persistent tensor buffer.
                state_dict = {
                    key: value
                    for key, value in state_dict.items()
                    if not key.rsplit(".", 1)[-1].startswith("_extra_state")
                }
                state_dict.update(
                    (key, value) for key, value in current.items() if key.rsplit(".", 1)[-1].startswith("_extra_state")
                )
                expected = current.keys()
                if state_dict.keys() != expected:
                    missing = sorted(expected - state_dict.keys())
                    unexpected = sorted(state_dict.keys() - expected)
                    raise RuntimeError(
                        f"Model chunk {index} has {len(missing)} missing and {len(unexpected)} unexpected "
                        f"snapshot keys, including missing {missing[:5]} and unexpected {unexpected[:5]}"
                    )
                chunk.load_state_dict(state_dict, strict=True)

        try:
            sharded_state = self._sharded_state(model)
            _collective_checkpoint_probe(load_and_install)
        except RuntimeError as error:
            logger.warning("Cannot reshard the SFT snapshot, loading the fixed HF source: %s", error)
            self.stats["shard_cache_load"] = time.monotonic() - started
            return False
        torch.cuda.synchronize()
        self.stats["cache_hit"] = True
        self.stats["shard_cache_load"] = time.monotonic() - started
        return True

    def store(self, model: list) -> None:
        from megatron.core import dist_checkpointing
        from torch.distributed.checkpoint import CheckpointException

        started = time.monotonic()
        if _collective_checkpoint_probe(self.directory.exists):
            return
        # Reserve a fresh directory, then publish a complete snapshot atomically
        # after every rank has finished writing its local shards.
        suffix = [uuid.uuid4().hex if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(suffix, src=0, group=get_gloo_group())
        staging = self.directory.with_name(f"{self.directory.name}.{suffix[0]}.staging")

        def prepare() -> None:
            if dist.get_rank() == 0:
                staging.mkdir(mode=0o700)

        def publish() -> None:
            if dist.get_rank() == 0:
                staging.rename(self.directory)

        def save() -> None:
            try:
                dist_checkpointing.save(sharded_state, str(staging))
            except CheckpointException as error:
                raise RuntimeError("Distributed checkpoint write failed") from error

        try:
            _collective_checkpoint_probe(prepare)
            sharded_state = self._sharded_state(model)
            _collective_checkpoint_probe(save)
            _collective_checkpoint_probe(publish)
        except RuntimeError as error:
            logger.warning("Could not publish the SFT baseline snapshot: %s", error)
            if dist.get_rank() == 0:
                shutil.rmtree(staging, ignore_errors=True)
        finally:
            self.stats["shard_cache_publish"] = time.monotonic() - started


def load_before_optimizer(args: Namespace, model: list) -> bool | None:
    """Return None if ineligible, False on a cache miss and True on a hit."""
    from relax.engine.sft.runtime import is_rm_mode

    if (
        args.optimizer_cpu_offload
        and args.finetune
        and args.no_load_optim
        and getattr(args, "_sft_reshardable_weight_cache", False)
        and not args.only_load_weight
        and not getattr(args, "fp8_param_gather", False)
        and not getattr(args, "load_main_params_from_ckpt", False)
        and args.load == args.hf_checkpoint
        and args.task_type != "seq_cls"
        and not is_rm_mode(args)
    ):
        from relax.backends.megatron.checkpoint import _select_hf_load_source, is_megatron_checkpoint

        if not is_megatron_checkpoint(args.load):
            source = _select_hf_load_source(args, args.load)
            cache = SFTReshardableWeightCache(args, source)
            return cache.load(model)
    return None
