# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from abc import ABC, abstractmethod

from .param_filter import WeightSyncFilter


class HfWeightIteratorBase(ABC):
    @staticmethod
    def create(args, model, **kwargs):
        from .hf_weight_iterator_bridge import HfWeightIteratorBridge
        from .hf_weight_iterator_direct import HfWeightIteratorDirect

        c = {
            "raw": HfWeightIteratorDirect,
            "bridge": HfWeightIteratorBridge,
        }[args.megatron_to_hf_mode]

        return c(args, model, **kwargs)

    def __init__(self, args, model, model_name, quantization_config):
        self.args = args
        self.model = model
        self.model_name = model_name
        self.quantization_config = quantization_config
        preloaded_ple = args.qwen_ple_skip_frozen_sync and getattr(args, "sglang_external_model_package", None) in (
            "relax.models.qwen4.preload",
            "relax.models.qwen4.verify_refit",
        )
        self.param_filter = WeightSyncFilter(args, model, preloaded_ple=preloaded_ple)

    @abstractmethod
    def get_hf_weight_chunks(self, megatron_local_weights):
        """Mental model of the API:

        megatron_model.to_hf_magically().named_parameters()
        """
        raise NotImplementedError
