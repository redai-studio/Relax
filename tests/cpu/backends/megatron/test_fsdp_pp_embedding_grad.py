# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _pp_embedding_worker(rank, rendezvous):
    from megatron.core import parallel_state
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.distributed.finalize_model_grads import _allreduce_word_embedding_grads
    from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import ParamAndGradBuffer
    from megatron.core.models.common.language_module.language_module import LanguageModule
    from megatron.core.transformer.transformer_config import TransformerConfig
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=25))
    try:
        parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=4,
            num_attention_heads=1,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            mtp_num_layers=1,
        )
        model = LanguageModule(config)
        model.pre_process = rank == 0
        model.mtp_process = rank == 1
        model.share_embeddings_and_output_weights = False
        model.ddp_config = DistributedDataParallelConfig(use_megatron_fsdp=True, megatron_fsdp_use_decoupled_grad=True)

        mesh = DeviceMesh.from_group(parallel_state.get_data_parallel_group(), "cpu")
        embedding = torch.nn.Embedding(2, 4)
        original_weight = embedding.weight
        original_weight.shared_embedding = True
        initial = torch.arange(8.0).reshape(2, 4)
        weight = torch.nn.Parameter(DTensor.from_local(initial.clone(), mesh, [Shard(0)]))
        weight.orig_param = original_weight
        model.embedding = torch.nn.Module()
        model.embedding.word_embeddings = embedding
        embedding.weight = weight

        # Use the native optimizer gradient attachment code with a CPU tensor
        # standing in for the local shard already reduced by its FSDP stage.
        contribution = torch.full_like(initial, 2.0 if rank == 0 else 5.0)
        native_gradient = DTensor.from_local(torch.zeros_like(initial), mesh, [Shard(0)])
        name = "embedding.word_embeddings.weight"
        sharding_strategy = "optim_grads_params"
        state = SimpleNamespace(
            optimizer_named_parameters=[(name, weight)],
            bucketing_policy=SimpleNamespace(data_parallel_sharding_strategy=sharding_strategy),
            parameter_groups=[
                SimpleNamespace(
                    sharding_strategy=sharding_strategy,
                    main_grad_buffer=SimpleNamespace(
                        param_idx={original_weight: 0}, get_item=lambda item, *, only_shard: contribution
                    ),
                    main_weight_buffer=None,
                )
            ],
            param_to_param_group={original_weight: 0},
            dist_main_grad={name: native_gradient},
            use_decoupled_grad=True,
        )
        ParamAndGradBuffer.update_main_grads(state)
        assert weight.grad is None
        _allreduce_word_embedding_grads([model], config)
        assert weight.decoupled_grad is native_gradient
        torch.testing.assert_close(native_gradient.to_local(), torch.full_like(initial, 7.0))

        # A CPU SGD step consumes the same synchronized local gradient that
        # precision-aware FusedAdam receives in the GPU run.
        weight.grad = weight.decoupled_grad
        torch.optim.SGD([weight], lr=0.125).step()
        torch.testing.assert_close(weight.to_local(), initial - 0.875)
        weight.grad = None
        weight.decoupled_grad = None
        _allreduce_word_embedding_grads([model], config)
        assert weight.decoupled_grad is None
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU coverage requires Gloo")
def test_fsdp_v1_sums_pp_mtp_embedding_shards_before_update(tmp_path):
    pytest.importorskip("megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer")
    mp.spawn(_pp_embedding_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
