# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Node-local stages for SpecForge DeepSeek-V4 DSpark draft training.

Combines configuration validation, optional initialization, resolved-config
generation and subprocess supervision. `train_offline.py` drives
`prepare()/run()/stop()` directly; `offline_backend.py` drives the same
per-node prepare/train/export stages through Ray launchers.

`prepare()` writes input/resolved YAML and runs the SpecForge plan. `run()`
trains and exports, with an optional official bundle. RuntimeManifest and
snapshot-provenance verification are not invoked here. SGLang accept-length
validation remains a separate operation. Task status is
owned by the cluster backend and service status by `Draft`; this object
propagates stage failures rather than maintaining another service state.
"""

import json
import os
import threading
import time
from typing import Optional

import yaml

from examples.specforge.common.draft_config import normalize_dflash_export, validate_draft_compatibility
from examples.specforge.train.config_builder import DeepSeekV4DSparkConfigBuilder
from examples.specforge.train.runner import SpecForgeRunner
from examples.specforge.train.schema import SpecforgeWorkflowConfig
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

# Building the warm start copies three target layers (~37 GB) out of a 48-shard
# checkpoint, so a worker may legitimately wait a long time for node 0.
_DRAFT_INIT_WAIT_TIMEOUT_S = 3600.0
_DRAFT_INIT_POLL_INTERVAL_S = 5.0


class SpecForgeWorkflow:
    def __init__(self, config: SpecforgeWorkflowConfig):
        self.config = config
        self.control_dir = os.path.join(config.run.output_dir, "control")
        # Ray launchers and manual CLI fan-out both share one control dir, so
        # anything written there must be either node-scoped or primary-only.
        self.nnodes = config.topology.nnodes
        self.node_rank = config.topology.node_rank
        self.is_multinode = self.nnodes > 1
        self.is_primary = self.node_rank == 0
        self.runner = SpecForgeRunner(
            log_dir=os.path.join(self.control_dir, "logs"),
            log_suffix=f".node{self.node_rank}" if self.is_multinode else "",
        )
        self._resolved_config_path: Optional[str] = None
        self._checkpoint_before_train: Optional[tuple] = None
        self._stop_event = threading.Event()

    def prepare(self) -> None:
        """Validate draft compatibility, generate the SpecForge config, dry-run
        `--plan`."""
        self._resolved_config_path = None
        if self._stop_event.is_set():
            raise RuntimeError("SpecForge workflow has been stopped")
        validate_draft_compatibility(self.config)
        auto_max_steps = self._resolve_offline_max_steps()

        os.makedirs(self.control_dir, exist_ok=True)
        # The warm start must exist before the config is generated: its path is
        # what becomes `model.draft_checkpoint_path`.
        draft_checkpoint_path = self._maybe_init_draft()
        resolved = DeepSeekV4DSparkConfigBuilder(self.config, draft_checkpoint_override=draft_checkpoint_path).build()
        if auto_max_steps is not None:
            resolved["training"]["max_steps"] = auto_max_steps

        # Audit artifacts describe the run, not the node. Letting every node
        # rewrite them concurrently on the shared filesystem risks a torn read
        # for no benefit, so only the primary emits them.
        if self.is_primary:
            with open(os.path.join(self.control_dir, "relax_input.yaml"), "w") as f:
                yaml.safe_dump(self.config.model_dump(), f, sort_keys=False)

        # Node-scoped: identical in content across nodes, but concurrent writes
        # to one path can be observed half-written by a peer's `specforge` CLI.
        suffix = f".node{self.node_rank}" if self.is_multinode else ""
        resolved_config_path = os.path.join(self.control_dir, f"specforge_resolved{suffix}.yaml")
        with open(resolved_config_path, "w") as f:
            yaml.safe_dump(resolved, f, sort_keys=False)
        self.runner.plan(resolved_config_path)  # `specforge train --plan`: real dry-run, no side effects
        self._resolved_config_path = resolved_config_path

    def _resolve_offline_max_steps(self) -> Optional[int]:
        """Stop finite offline training at its last complete accumulation
        window."""
        config = self.config
        training = config.training
        if config.mode != "offline" or "train" not in config.run.stages or training.max_steps is not None:
            return None

        path = config.data.hidden_states_path
        # Match SpecForge's list_feature_files without loading tensor payloads:
        # one input file, or recursive .ckpt/.ckpt.gz files (no directory symlinks).
        if os.path.isfile(path):
            num_samples = 1
        elif os.path.isdir(path):
            num_samples = sum(name.endswith((".ckpt", ".ckpt.gz")) for _, _, names in os.walk(path) for name in names)
        else:
            raise FileNotFoundError(f"offline hidden states path is not accessible: {path}")

        batch_size = training.batch_size
        num_epochs = training.num_epochs if training.num_epochs is not None else 1
        accumulation_steps = training.accumulation_steps
        if min(batch_size, num_epochs, accumulation_steps) < 1:
            raise ValueError("offline batch_size, num_epochs and accumulation_steps must all be positive")

        # DistributedSampler pads each rank to ceil(N / DP); the loader then
        # drops incomplete sample batches. Gradient accumulation spans epochs.
        dp_size = config.topology.nnodes * config.topology.nproc_per_node
        samples_per_rank = (num_samples + dp_size - 1) // dp_size
        micro_batches = (samples_per_rank // batch_size) * num_epochs
        max_steps, remainder = divmod(micro_batches, accumulation_steps)
        if max_steps < 1:
            raise ValueError(
                f"offline data produces no complete optimizer step: features={num_samples}, dp_size={dp_size}, "
                f"batch_size={batch_size}, num_epochs={num_epochs}, accumulation_steps={accumulation_steps}; "
                "reduce batch_size/accumulation_steps or increase data/num_epochs"
            )
        if self.is_primary:
            logger.info(
                f"Auto-resolved offline max_steps={max_steps}: features={num_samples}, dp_size={dp_size}, "
                f"batch_size={batch_size}, num_epochs={num_epochs}, accumulation_steps={accumulation_steps}; "
                f"skipping {remainder} trailing micro-batches per rank"
            )
        return max_steps

    def _maybe_init_draft(self) -> Optional[str]:
        """Build the draft warm start, unless one was supplied or init is off.

        Returns the directory to use as `model.draft_checkpoint_path`, or None
        to let the draft start from random weights.
        """
        draft = self.config.draft
        if self.config.training.resume_from:
            # SpecForge rejects model.draft_checkpoint_path together with
            # training.resume_from; an exact resume already carries the weights.
            logger.info(
                f"training.resume_from={self.config.training.resume_from} is set, so no warm start is "
                "built or passed (the two are mutually exclusive in SpecForge)"
            )
            return None
        if draft.checkpoint_path:
            logger.info(f"using the supplied draft warm start at {draft.checkpoint_path}; skipping init")
            return draft.checkpoint_path
        if draft.init == "random":
            logger.info("draft.init=random: using the configured architecture without a warm-start checkpoint")
            return None
        if "init" not in self.config.run.stages:
            logger.warning(
                "run.stages has no 'init' stage and draft.checkpoint_path is unset, so the draft "
                f"will start from RANDOM weights — draft.init={draft.init!r} is not applied"
            )
            return None
        if draft.init == "from_official":
            # Upstream marks --from-official "validation gates only": it loads
            # the already-trained official drafter, so a training run started
            # this way would not be measuring its own training.
            logger.warning(
                "draft.init=from_official loads the official trained drafter and is intended for "
                "validation gates (e.g. the accept-length reference), not as a training start"
            )

        init_dir = os.path.join(self.config.run.output_dir, "draft_init")
        if not self.is_primary:
            # Every node runs this same code against one shared filesystem. If
            # the workers also ran init_dspark_v4_from_target.py they would all
            # write the same ~37 GB directory concurrently and corrupt it, so
            # they wait for the primary's completion marker instead. Existence
            # of the directory is not a usable signal: a partially written
            # model.safetensors looks identical to a finished one.
            self._await_draft_init(init_dir)
            return init_dir

        marker = self._draft_init_marker(init_dir)
        # Drop any marker left by a previous attempt before rebuilding, so a
        # worker cannot mistake the old run's warm start for this one's.
        if os.path.exists(marker):
            os.remove(marker)
        self.runner.init_draft(
            output_dir=init_dir,
            target_snapshot=self.config.target.model_path,
            draft_config=self.config.draft.config_path,
            from_official=(draft.init == "from_official"),
            main_proj_init=draft.main_proj_init,
            seed=draft.seed,
        )
        if self.is_multinode:
            with open(marker, "w") as f:
                json.dump({"init_dir": init_dir, "completed_at": time.time()}, f)
        logger.info(f"draft warm start ({draft.init}) written to {init_dir}")
        return init_dir

    @staticmethod
    def _draft_init_marker(init_dir: str) -> str:
        return f"{init_dir}.done"

    def _await_draft_init(self, init_dir: str) -> None:
        """Block until the primary signals the warm start is complete.

        Assumes node 0 is started first (or at least within the timeout). The
        primary clears a stale marker before rebuilding, so the only way to
        observe a previous attempt's marker is to start a worker before the
        primary has begun — hence the ordering requirement documented in
        `train_offline.py`.
        """
        marker = self._draft_init_marker(init_dir)
        logger.info(
            f"node_rank={self.node_rank} waiting up to {_DRAFT_INIT_WAIT_TIMEOUT_S:.0f}s for the "
            f"primary's draft warm start at {init_dir}"
        )
        deadline = time.monotonic() + _DRAFT_INIT_WAIT_TIMEOUT_S
        while not os.path.exists(marker):
            if self._stop_event.is_set():
                raise RuntimeError("SpecForge workflow stopped while waiting for draft init")
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"node_rank={self.node_rank} timed out after {_DRAFT_INIT_WAIT_TIMEOUT_S:.0f}s waiting "
                    f"for {marker}. Node 0 builds the draft warm start and signals completion with that "
                    "file; start node 0 first, or drop 'init' from run.stages and set draft.checkpoint_path "
                    "to an already-built warm start."
                )
            self._stop_event.wait(_DRAFT_INIT_POLL_INTERVAL_S)
        logger.info(f"node_rank={self.node_rank} observed the draft warm start at {init_dir}")

    def run(self) -> None:
        """Drive the direct CLI; errors propagate to its caller unchanged."""
        if self._resolved_config_path is None:
            raise RuntimeError("run() called before prepare()")
        self.train()
        self.export()

    def train(self) -> None:
        """Run this node's trainer; the Ray backend waits for all nodes."""
        if self._resolved_config_path is None:
            raise RuntimeError("train() called before prepare()")
        if "train" in self.config.run.stages:
            self._checkpoint_before_train = self._latest_checkpoint_signature()
            role = self.config.training.role if self.config.mode == "online" else None
            self.runner.train(
                self._resolved_config_path,
                role=role,
                node_rank=self.node_rank if self.is_multinode else None,
            )

    def export(self) -> None:
        """Export once, after the caller has joined every trainer."""
        if "export" in self.config.run.stages and self.is_primary:
            self._export_and_bundle()

    def _latest_checkpoint_signature(self) -> Optional[tuple]:
        checkpoint = os.path.join(self.config.run.output_dir, f"{self.config.run.id}-latest", "training_state.pt")
        try:
            stat = os.stat(checkpoint)
        except FileNotFoundError:
            return None
        # Same-step rollback can replace the file without changing its path.
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def _export_and_bundle(self) -> None:
        # `{run_id}-latest` is the pointer symlink SpecForge's checkpoint
        # module maintains (specforge/training/checkpoint.py), not a path we
        # construct from a step number.
        checkpoint = os.path.join(self.config.run.output_dir, f"{self.config.run.id}-latest")
        signature = self._latest_checkpoint_signature()
        if self.config.training.resume_from and (signature is None or signature == self._checkpoint_before_train):
            # A completed resume saves nothing; an unchanged latest may belong to another run.
            checkpoint = self.config.training.resume_from
        serving = self.config.export.format == "sglang"
        hf_export_dir = os.path.join(self.config.export.output_dir, "sglang" if serving else "hf")
        bundle_dir = os.path.join(self.config.export.output_dir, "bundle")

        self.runner.export_to_hf(checkpoint, self.config.draft.config_path, hf_export_dir)
        if serving:
            normalize_dflash_export(hf_export_dir, self.config.draft.config_path)
        if self.config.export.format == "official_bundle":
            self.runner.bundle_official(hf_export_dir, bundle_dir, self.config.target.model_path)

    def stop(self) -> None:
        self._stop_event.set()
        self.runner.stop()
