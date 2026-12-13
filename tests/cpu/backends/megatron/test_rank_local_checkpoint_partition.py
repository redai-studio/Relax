# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from tests.cpu.backends.megatron.test_checkpoint_training_resume import _native_checkpoint_runtime


def _checkpoint_partition_worker(rank: int, root: str) -> None:
    from megatron.core import parallel_state
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules
    from megatron.training import checkpointing as native

    from relax.backends.megatron import checkpoint

    pp_pattern = "G-*-G-|*-G-*-"
    vp_pattern = "G-*-|G-*-|G-|*-"
    rebalanced_pattern = "G-|*-G-*-|G-|*-"

    def make_chunks(pattern, virtual_size, value):
        parallel_state.set_virtual_pipeline_model_parallel_world_size(virtual_size)
        args.virtual_pipeline_model_parallel_size = virtual_size
        attention = get_gpt_layer_local_spec()
        ff = ModuleSpec(module=MLPLayer, submodules=TransformerLayerSubmodules(mlp=attention.submodules.mlp))
        attention.submodules.mlp = IdentityOp
        # CPU attention stands in for the GDN kernel. Physical layer assignment
        # and checkpoint naming are handled by the native Hybrid model.
        stack = ModuleSpec(
            module=HybridStack,
            params={"post_layer_norm": False},
            submodules=HybridStackSubmodules(gdn_layer=attention, attention_layer=attention, mlp_layer=ff),
        )
        chunks = []
        for slot in range(virtual_size or 1):
            config = TransformerConfig(
                num_layers=12,
                hidden_size=8,
                num_attention_heads=1,
                use_cpu_initialization=True,
                pipeline_model_parallel_size=2,
                pipeline_dtype=torch.float32,
                virtual_pipeline_model_parallel_size=virtual_size,
            )
            chunk = HybridModel(
                config,
                stack,
                vocab_size=8,
                max_sequence_length=8,
                hybrid_layer_pattern=pattern,
                pre_process=rank == 0 and slot == 0,
                post_process=rank == 1 and slot == (virtual_size or 1) - 1,
                vp_stage=slot if virtual_size is not None else None,
            )
            with torch.no_grad():
                for parameter in chunk.parameters():
                    parameter.fill_(value if value == -7 else value + 2 * slot + rank)
            chunks.append(chunk)
        return chunks

    def reject_load(pattern, error):
        restored = make_chunks(pattern, 2, -7)
        with pytest.raises(RuntimeError, match=error):
            checkpoint.load_checkpoint(restored, None, None, {}, False)
        for chunk in restored:
            for parameter in chunk.parameters():
                torch.testing.assert_close(parameter, torch.full_like(parameter, -7))

    options = "--ckpt-format torch --no-save-optim --no-load-optim --no-save-tokenizer-assets"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        with _native_checkpoint_runtime(
            Path(root), patch, num_layers=6, hidden_size=8, options=options, pp_size=2, rank=rank
        ) as args:
            checkpoint.save_checkpoint(5, make_chunks(pp_pattern, None, 11), None, None, 0)
            reject_load(vp_pattern, "Qwen decoder layout or pipeline partition")

            path = native.get_checkpoint_name(root, 5)
            unmarked = torch.load(path, weights_only=False)
            del unmarked["args"].hybrid_layer_pattern
            torch.save(unmarked, path)
            reject_load(vp_pattern, "incompatible model chunk keys")

            checkpoint.save_checkpoint(6, make_chunks(vp_pattern, 2, 21), None, None, 0)
            path = native.get_checkpoint_name(root, 6)
            partial = torch.load(path, weights_only=False)
            # Keep comparable local slots only, so the saved pattern is needed
            # to distinguish their physical placement across different cuts.
            for model_key in ("model0", "model1"):
                partial[model_key] = {
                    key: value for key, value in partial[model_key].items() if key.startswith("decoder.layers.1.mlp.")
                }
            torch.save(partial, path)
            reject_load(rebalanced_pattern, "Qwen decoder layout or pipeline partition")

            restored = make_chunks(vp_pattern, 2, -7)
            iteration, _ = checkpoint.load_checkpoint(restored, None, None, {}, False)
            assert iteration == 6
            for slot, chunk in enumerate(restored):
                for name, parameter in chunk.named_parameters():
                    expected = 21 + 2 * slot + rank if name.startswith("decoder.layers.1.mlp.") else -7
                    torch.testing.assert_close(parameter, torch.full_like(parameter, expected))


def test_checkpoint_rejects_rank_local_qwen_pipeline_partition_changes(tmp_path):
    pytest.importorskip("megatron.training.state")
    if not dist.is_gloo_available():
        pytest.skip("Requires Gloo for a two-rank CPU checkpoint")
    torch.multiprocessing.spawn(_checkpoint_partition_worker, args=(str(tmp_path),), nprocs=2, join=True)
