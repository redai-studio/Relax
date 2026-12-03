# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from datetime import timedelta
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist


@pytest.mark.parametrize(("decoder_overlap", "token_rows"), [(False, 48), (True, 96)], ids=["text", "multimodal"])
def test_init_tp_overlap_sizes_user_buffers_from_training_input(monkeypatch, tmp_path, decoder_overlap, token_rows):
    native = pytest.importorskip("megatron.training.initialize")
    from megatron.core import mpu, tensor_parallel
    from megatron.training import global_vars
    from megatron.training.arguments import parse_args, validate_args

    from relax.backends.megatron import initialize

    overlap_config = tmp_path / "overlap.yaml"
    overlap_config.write_text("qkv_dgrad:\n  method: bulk\n")
    cli = (
        "--num-layers 2 --hidden-size 128 --num-attention-heads 4 "
        "--tensor-model-parallel-size 2 --context-parallel-size 2 --sequence-parallel --tp-comm-overlap "
        "--seq-length 32 --decoder-seq-length 64 --max-position-embeddings 128 "
        "--micro-batch-size 3 --global-batch-size 3 --train-iters 1 --lr 0.001 "
        "--tokenizer-type NullTokenizer --vocab-size 128"
    )
    monkeypatch.setattr(sys, "argv", ["tp-overlap-test", *cli.split(), "--tp-comm-overlap-cfg", str(overlap_config)])
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    # Record the TE user-buffer allocation request without touching CUDA.
    allocations = []
    te = ModuleType("transformer_engine")
    te.pytorch = ModuleType("transformer_engine.pytorch")
    te.pytorch.module = SimpleNamespace(
        base=SimpleNamespace(
            UserBufferQuantizationMode=SimpleNamespace(FP8="fp8", NONE="none"),
            initialize_ub=lambda **kwargs: allocations.append(kwargs),
        )
    )
    monkeypatch.setitem(sys.modules, te.__name__, te)
    monkeypatch.setitem(sys.modules, te.pytorch.__name__, te.pytorch)
    monkeypatch.setattr(native, "is_te_min_version", lambda _: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(major=9, minor=0))
    monkeypatch.setattr(tensor_parallel, "model_parallel_cuda_manual_seed", lambda *_: None)
    # Keep the communicator policy under test while using a singleton Gloo group.
    monkeypatch.setattr(initialize, "_initialize_distributed", lambda _: mpu.initialize_model_parallel())

    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        args = parse_args()
        validate_args(args)
        args.decoder_tp_comm_overlap = decoder_overlap
        args.custom_megatron_init_path = None  # Relax owns this option.
        initialize.init(args)
        [allocation] = allocations
        assert allocation["shape"] == [token_rows, 128]
        assert allocation["tp_size"] == 2
        assert allocation["ub_cfgs"] == {"qkv_dgrad": {"method": "bulk"}}
    finally:
        global_vars.unset_global_variables()
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
