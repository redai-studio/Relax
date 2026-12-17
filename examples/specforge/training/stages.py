# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Node-local initialization, training and export for an offline recipe."""

import os
import threading
from typing import Optional

import yaml

from examples.specforge.config import SpecforgeWorkflowConfig
from examples.specforge.training.config import OfflineConfigBuilder
from examples.specforge.training.draft_config import normalize_dflash_export, validate_draft_compatibility
from examples.specforge.training.runner import SpecForgeRunner
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class NodeTraining:
    def __init__(self, config: SpecforgeWorkflowConfig):
        self.config = config
        self.control_dir = os.path.join(config.run.output_dir, "control")
        # Ray launchers share one control dir, so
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
        """Validate the resolved recipe before any rank starts training."""
        self._resolved_config_path = None
        if self._stop_event.is_set():
            raise RuntimeError("SpecForge workflow has been stopped")
        validate_draft_compatibility(self.config)
        auto_max_steps = self._resolve_offline_max_steps()

        os.makedirs(self.control_dir, exist_ok=True)
        # The warm start must exist before the config is generated: its path is
        # what becomes `model.draft_checkpoint_path`.
        draft_checkpoint_path = self._maybe_init_draft()
        resolved = OfflineConfigBuilder(self.config, draft_checkpoint_override=draft_checkpoint_path).build()
        if auto_max_steps is not None:
            resolved["training"]["max_steps"] = auto_max_steps

        # Audit artifacts describe the run, not the node. Letting every node
        # rewrite them concurrently on the shared filesystem risks a torn read
        # for no benefit, so only the primary emits them.
        if self.is_primary:
            with open(os.path.join(self.control_dir, "relax_input.yaml"), "w") as f:
                yaml.safe_dump(self.config.model_dump(), f, sort_keys=False)

        # Node-scoped: each node has a different node_rank; concurrent writes
        # to one path can be observed half-written by a peer.
        suffix = f".node{self.node_rank}" if self.is_multinode else ""
        resolved_config_path = os.path.join(self.control_dir, f"specforge_resolved{suffix}.yaml")
        with open(resolved_config_path, "w") as f:
            yaml.safe_dump(resolved, f, sort_keys=False)
        self._validate_recipe(resolved)
        self._resolved_config_path = resolved_config_path

    @staticmethod
    def _validate_recipe(recipe: dict) -> None:
        from specforge.application import resolve_run
        from specforge.config import Config

        config = Config.model_validate(recipe)
        resolve_run(config)
        topology = config.deployment.trainer
        config.validate_world_size(topology.nnodes * topology.nproc_per_node)

    def _resolve_offline_max_steps(self) -> Optional[int]:
        """Stop finite offline training at its last complete accumulation
        window."""
        config = self.config
        training = config.training
        if config.mode != "offline" or "train" not in config.run.stages or training.max_steps is not None:
            return None

        from specforge.runtime.data_plane.offline_reader import list_feature_files
        from specforge.training.schedule import resolve_total_steps

        path = config.data.hidden_states_path
        if not os.path.isfile(path) and not os.path.isdir(path):
            raise FileNotFoundError(f"offline hidden states path is not accessible: {path}")
        num_samples = len(list_feature_files(path))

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
        try:
            max_steps = resolve_total_steps(
                total_steps=None,
                max_steps=None,
                num_samples=samples_per_rank,
                batch_size=batch_size,
                accumulation_steps=accumulation_steps,
                num_epochs=num_epochs,
            )
        except ValueError as exc:
            raise ValueError(
                f"offline data produces no complete optimizer step: features={num_samples}, dp_size={dp_size}, "
                f"batch_size={batch_size}, num_epochs={num_epochs}, accumulation_steps={accumulation_steps}; "
                "reduce batch_size/accumulation_steps or increase data/num_epochs"
            ) from exc
        remainder = micro_batches % accumulation_steps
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
            # The backend awaits node 0's prepare before dispatching peer prepares.
            return init_dir
        from examples.specforge.training.export.init_dspark_v4_from_target import initialize_draft

        initialize_draft(
            output_dir=init_dir,
            target_snapshot=self.config.target.model_path,
            draft_config=self.config.draft.config_path,
            from_official=(draft.init == "from_official"),
            main_proj_init=draft.main_proj_init,
            seed=draft.seed,
        )
        logger.info(f"draft warm start ({draft.init}) written to {init_dir}")
        return init_dir

    def train(self) -> None:
        """Run this node's trainer; the Ray backend waits for all nodes."""
        if self._resolved_config_path is None:
            raise RuntimeError("train() called before prepare()")
        if "train" in self.config.run.stages:
            self._checkpoint_before_train = self._latest_checkpoint_signature()
            self.runner.train(self._resolved_config_path, topology=self.config.topology)

    def _latest_checkpoint_signature(self) -> Optional[tuple]:
        checkpoint = os.path.join(self.config.run.output_dir, f"{self.config.run.id}-latest", "training_state.pt")
        try:
            stat = os.stat(checkpoint)
        except FileNotFoundError:
            return None
        # Same-step rollback can replace the file without changing its path.
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def export(self) -> None:
        """Export once, after the caller has joined every trainer."""
        # `{run_id}-latest` is the pointer symlink SpecForge's checkpoint
        # module maintains (specforge/training/checkpoint.py), not a path we
        # construct from a step number.
        checkpoint = os.path.join(self.config.run.output_dir, f"{self.config.run.id}-latest")
        signature = self._latest_checkpoint_signature() if "train" in self.config.run.stages else None
        if self.config.training.resume_from and (signature is None or signature == self._checkpoint_before_train):
            # A completed resume saves nothing; an unchanged latest may belong to another run.
            checkpoint = self.config.training.resume_from
        serving = self.config.export.format == "sglang"
        hf_export_dir = os.path.join(self.config.export.output_dir, "sglang" if serving else "hf")
        bundle_dir = os.path.join(self.config.export.output_dir, "bundle")

        from specforge.export.to_hf import export_to_hf

        export_to_hf(checkpoint, self.config.draft.config_path, hf_export_dir)
        if serving:
            normalize_dflash_export(hf_export_dir, self.config.draft.config_path)
        if self.config.export.format == "official_bundle":
            from examples.specforge.training.export.bundle_dspark_v4_official import bundle

            bundle(hf_export_dir, bundle_dir, self.config.target.model_path)

    def stop(self) -> None:
        self._stop_event.set()
        self.runner.stop()
