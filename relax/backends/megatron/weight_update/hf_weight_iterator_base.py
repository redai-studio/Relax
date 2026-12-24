# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from abc import ABC, abstractmethod

from relax.backends.sglang import should_preload_qwen4_ple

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
        self.param_filter = WeightSyncFilter(args, model, preloaded_ple=should_preload_qwen4_ple(args))

    @abstractmethod
    def get_hf_weight_chunks(self, megatron_local_weights):
        """Mental model of the API:

        megatron_model.to_hf_magically().named_parameters()
        """
        raise NotImplementedError
