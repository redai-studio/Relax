# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Validate the native owner map and derive the dual-layout NVFP4 transport sizes."""


class OwnerBucket:
    def __init__(self, torch, dist, arm, bucket_id, module):
        self.mok, self.bucket_id = module, bucket_id
        native = arm.owner
        buffer = native.param_and_grad_buffer
        group = buffer.parameter_groups[bucket_id]
        self.wbuf = group.model_weight_buffer
        self.members = dist.get_process_group_ranks(self.wbuf.data_parallel_group)
        self.local_elements = self.wbuf.shard_bucket_index.size
        if (
            not group.is_expert_param
            or group.fsdp_unit_id is None
            or group.transpose_weight_buffer is not None
            or group.dtype != torch.bfloat16
            or not self.wbuf.is_data_distributed
            or self.wbuf.dp_world_size != 2
            or self.wbuf.dp_rank not in range(self.wbuf.dp_world_size)
            or self.local_elements <= 0
            or self.local_elements != self.wbuf.data.numel()
            or self.members != dist.get_process_group_ranks(arm.controller.gloo)
        ):
            raise RuntimeError("A pure expert bucket is outside the complete-owner NVFP4 transport contract")
        self.raw_parameters = tuple(group.params)
        experts, hidden, intermediate = module.num_local_experts, module.hidden_size, module.intermediate_size
        shapes = [(2 * intermediate, hidden)] * experts + [(hidden, intermediate)] * experts
        self.projection_slices = (slice(0, experts), slice(experts, len(shapes)))
        masters = dict(buffer.optimizer_named_parameters)
        self.items = []
        offset = 0
        for index, (parameter, shape) in enumerate(zip(self.raw_parameters, shapes, strict=True)):
            name = buffer.param_to_name[parameter]
            if native.raw_param[name] is not parameter or masters[name].orig_param is not parameter:
                raise RuntimeError("Native BF16 owner / FP32 master identity differs")
            item = self.wbuf.item_index_map[index]
            span = self.wbuf.locate_item_in_global_item(index)
            if tuple(parameter.shape) != shape or item.global_data_index != offset or item.size != shape[0] * shape[1]:
                raise RuntimeError("Actual complete FC1/FC2 matrix order/shape differs")
            owner, local_start = divmod(offset, self.local_elements)
            if local_start + item.size > self.local_elements or span not in ((0, 0), (0, item.size)):
                raise RuntimeError("Partial owner matrices require a separately qualified quantization protocol")
            if owner >= self.wbuf.dp_world_size or (span == (0, item.size)) != (owner == self.wbuf.dp_rank):
                raise RuntimeError("Actual native shard disagrees with the complete-matrix owner map")
            self.items.append(
                {
                    "id": index,
                    "name": name,
                    "shape": list(shape),
                    "offset": offset,
                    "elements": item.size,
                    "owner": owner,
                    "local_span": list(span),
                }
            )
            offset += item.size
        if offset != self.wbuf.bucket_index.size or self.local_elements * self.wbuf.dp_world_size != offset:
            raise RuntimeError("Actual pure expert bucket contains unexpected padding")
        self.owned = [item for item in self.items if item["owner"] == self.wbuf.dp_rank]
        # Each direction carries FP4 data, one E4M3 scale per 16 values and a global FP32 amax per matrix.
        self.payload_bytes = self.local_elements // 2
        self.scale_bytes = self.local_elements // 16
        self.amax_bytes = len(self.items) * torch.float32.itemsize
        self.wire_input_bytes = 2 * (self.payload_bytes + self.scale_bytes + self.amax_bytes)

    def signature(self) -> dict:
        return {
            "bucket_id": self.bucket_id,
            "members": self.members,
            "items": [{key: value for key, value in item.items() if key != "local_span"} for item in self.items],
        }

    def report(self) -> dict:
        return {
            "bucket_id": self.bucket_id,
            "EDP_members": self.members,
            "whole_owner_items": self.items,
            "local_owner_matrices": len(self.owned),
            "wire_input_bytes": self.wire_input_bytes,
            "wire_output_bytes": self.wbuf.dp_world_size * self.wire_input_bytes,
        }
