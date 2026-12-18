# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Per-pure-bucket native owner layout; independent of the number of MoK
layers."""

E = 64
F = 640
H = 2560


class OwnerBucket:
    def __init__(self, torch, dist, arm, bucket_id, module):
        self.mok, self.bucket_id = module, bucket_id
        native = arm.owner
        buffer = native.param_and_grad_buffer
        group = buffer.parameter_groups[bucket_id]
        self.wbuf = group.model_weight_buffer
        self.members = dist.get_process_group_ranks(self.wbuf.data_parallel_group)
        if (
            not group.is_expert_param
            or group.fsdp_unit_id is None
            or group.transpose_weight_buffer is not None
            or group.dtype != torch.bfloat16
            or not self.wbuf.is_data_distributed
            or self.wbuf.dp_world_size != 2
            or (module.num_local_experts, module.hidden_size, module.intermediate_size) != (E, H, F)
            or self.members != dist.get_process_group_ranks(arm.controller.gloo)
        ):
            raise RuntimeError("A pure expert bucket is outside the complete-owner NVFP4 transport contract")
        self.raw_parameters = tuple(group.params)
        shapes = [(2 * F, H)] * E + [(H, F)] * E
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
            if span not in ((0, 0), (0, item.size)):
                raise RuntimeError("Partial owner matrices require a separately qualified quantization protocol")
            owner = item.global_data_index // self.wbuf.shard_bucket_index.size
            if owner not in (0, 1) or (span == (0, item.size)) != (owner == self.wbuf.dp_rank):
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
        if offset != self.wbuf.bucket_index.size or self.wbuf.data.numel() * 2 != offset:
            raise RuntimeError("Actual pure expert bucket contains unexpected padding")
        self.owned = [item for item in self.items if item["owner"] == self.wbuf.dp_rank]
        wanted = list(range(48)) if self.wbuf.dp_rank == 0 else list(range(48, 128))
        if [item["id"] for item in self.owned] != wanted:
            raise RuntimeError("Complete owner map differs from the actual two-node qualified layout")
        self.wire_input_bytes = self.wbuf.shard_bucket_index.size * 9 // 8 + 4 * E * 4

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
            "wire_output_bytes": 2 * self.wire_input_bytes,
        }
