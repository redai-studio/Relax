# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import random
import socket

import numpy as np
import torch
import torch.distributed as dist
from megatron.core import mpu, tensor_parallel
from megatron.core.config import set_experimental_flag
from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator
from megatron.training import global_vars

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _set_random_seed(
    seed_: int,
    data_parallel_random_init: bool = False,
    te_rng_tracker: bool = False,
    inference_rng_tracker: bool = False,
    use_cudagraphable_rng: bool = False,
):
    """Set random seed for reproducability."""
    # Ensure that different pipeline MP stages get different seeds.
    seed = seed_ + (100 * mpu.get_pipeline_model_parallel_rank())
    # Ensure different data parallel ranks get different seeds
    if data_parallel_random_init:
        seed = seed + (10 * mpu.get_data_parallel_rank(with_context_parallel=False))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tensor_parallel.model_parallel_cuda_manual_seed(seed, te_rng_tracker, inference_rng_tracker, use_cudagraphable_rng)


def _initialize_distributed(args, get_embedding_ranks=None, get_position_embedding_ranks=None):
    """Initialize torch.distributed and core model parallel."""
    # Set the tensor model-parallel, pipeline model-parallel, and
    # data-parallel communicators.
    extra_args = dict()
    if getattr(args, "dynamic_context_parallel", False):
        extra_args["dynamic_context_parallel"] = True
    mpu.initialize_model_parallel(
        args.tensor_model_parallel_size,
        args.pipeline_model_parallel_size,
        args.virtual_pipeline_model_parallel_size,
        pipeline_model_parallel_comm_backend=args.pipeline_model_parallel_comm_backend,
        context_parallel_size=args.context_parallel_size,
        hierarchical_context_parallel_sizes=args.hierarchical_context_parallel_sizes,
        expert_model_parallel_size=args.expert_model_parallel_size,
        num_distributed_optimizer_instances=args.num_distributed_optimizer_instances,
        expert_tensor_parallel_size=args.expert_tensor_parallel_size,
        distributed_timeout_minutes=args.distributed_timeout_minutes,
        nccl_communicator_config_path=args.nccl_communicator_config_path,
        order="tp-cp-ep-dp-pp" if not args.use_tp_pp_dp_mapping else "tp-cp-ep-pp-dp",
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        create_gloo_process_groups=args.use_gloo_process_groups,
        **extra_args,
    )

    try:
        host_ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        host_ip = "unknown"
    logger.info(
        f"[mpu] rank={torch.distributed.get_rank()} "
        f"tp={mpu.get_tensor_model_parallel_rank()} "
        f"cp={mpu.get_context_parallel_rank()} "
        f"pp={mpu.get_pipeline_model_parallel_rank()} "
        f"ep={mpu.get_expert_model_parallel_rank()} "
        f"ip={host_ip}"
    )


def init(args):
    global_vars.set_args(args)

    qwen35_bitwise = "relax.models.qwen3_5.bitwise" in {mod.strip() for mod in Envs.RELAX_EXTRA_MODULES.split(",")}
    if getattr(args, "train_infer_bitwise", False) or qwen35_bitwise:
        # These providers own CP and MoE dispatch. Only bind the shared math
        # here. MCore's independent model-wide BI recipe requires CP1/alltoall.
        if qwen35_bitwise:
            import importlib

            importlib.import_module("relax.models.qwen3_5.bitwise")
        from relax.models.qwen4.bitwise import enable_shared_kernels

        enable_shared_kernels()

    if getattr(args, "disable_jit_fuser", False):
        from megatron.core.jit import disable_jit_fuser

        disable_jit_fuser()
        logger.info("JIT fuser disabled (torch.compile → no-op).")

    if args.enable_experimental:
        logger.info("Enable megatron experimental")
        set_experimental_flag(True)

    # Pytorch distributed.
    _initialize_distributed(args)

    # DEBUG: verify which backend each parallel group uses (nccl vs gloo).
    # Remove once the broadcast_object_list UnicodeDecodeError issue is diagnosed.
    rank = dist.get_rank()
    logger.info(
        "[backend-check] rank=%d WORLD=%s TP=%s PP=%s DP=%s",
        rank,
        dist.get_backend(),
        dist.get_backend(mpu.get_tensor_model_parallel_group()),
        dist.get_backend(mpu.get_pipeline_model_parallel_group()),
        dist.get_backend(mpu.get_data_parallel_group()),
    )

    # https://github.com/NVIDIA/Megatron-LM/issues/1563
    assert np.__version__.startswith(("1.", "2.")), f"Megatron supports numpy 1.x/2.x, got {np.__version__}"

    # Random seeds for reproducibility.
    if args.rank == 0:
        logger.info(f"> setting random seeds to {args.seed} ...")
    _set_random_seed(
        args.seed,
        args.data_parallel_random_init,
        args.te_rng_tracker,
        args.inference_rng_tracker,
    )
    run_config = None
    if hasattr(global_vars, "set_run_config"):
        from megatron.training.argument_utils import pretrain_cfg_container_from_args

        # Relax owns model construction and the training loop. Newer MCore
        # still needs its run config for tokenization, model wrapping and DCP.
        run_config = pretrain_cfg_container_from_args(args)
        run_config.finalize()
        # Relax's optimizer scheduler still reads these derived values from args.
        args.start_weight_decay = run_config.scheduler.start_weight_decay
        args.end_weight_decay = run_config.scheduler.end_weight_decay
        global_vars.set_run_config(run_config)
        global_vars._set_train_state()
        global_vars._build_tokenizer(run_config, args)
    else:
        # ROCm Core 4a4de865 has no run config. Remove this when all supported images expose it.
        global_vars._build_tokenizer(args)
    # We won't use this. initialize to pass some validation in megatron.
    init_num_microbatches_calculator(
        args.rank,
        args.rampup_batch_size,
        args.global_batch_size,
        args.micro_batch_size,
        args.data_parallel_size,
        args.decrease_batch_size_if_needed,
    )

    if args.deterministic_mode:
        if args.rank == 0:
            logger.info("> running in deterministic mode")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)

    if args.tp_comm_overlap:
        from megatron.training.initialize import _initialize_tp_communicators

        if run_config is None:
            _initialize_tp_communicators()
        else:
            from megatron.training.argument_utils import core_transformer_config_from_args

            # The VLM decoder includes the image tokens in its padded sequence length.
            sequence_length = (
                args.decoder_seq_length if getattr(args, "decoder_tp_comm_overlap", False) else args.seq_length
            )
            _initialize_tp_communicators(
                core_transformer_config_from_args(args),
                sequence_length=sequence_length,
                micro_batch_size=run_config.train.micro_batch_size,
                tp_comm_overlap_cfg=args.tp_comm_overlap_cfg,
            )

    if args.custom_megatron_init_path:
        from relax.utils.misc import load_function

        custom_init = load_function(args.custom_megatron_init_path)
        custom_init(args)


# TODO shall we use a simpler method to determine which rank to init wandb?
def is_megatron_main_rank():
    return (
        mpu.get_data_parallel_rank(with_context_parallel=True) == 0
        and mpu.get_tensor_model_parallel_rank() == 0
        and mpu.get_pipeline_model_parallel_rank() == mpu.get_pipeline_model_parallel_world_size() - 1
    )
