# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections import Counter
from types import MethodType, SimpleNamespace

import pytest
import torch


class _Completion:
    def __init__(self, complete):
        self.complete = complete

    def current_stream_wait(self):
        self.complete()


class _ReplicaBuffer:
    """CPU stand-in for the UltraEP extension's shared replica storage."""

    num_local_master_experts = 2

    def __init__(self):
        self.local_replica_weight_buffer = torch.zeros(1, 2)
        self.local_replica_fc1_weight_buffer, self.local_replica_fc2_weight_buffer = (
            self.local_replica_weight_buffer.chunk(2, dim=1)
        )
        self.local_replica_fc1_grad_buffer = torch.zeros(1, 1)
        self.local_replica_fc2_grad_buffer = torch.zeros(1, 1)
        self.masters = {}
        self.next_slot = Counter()
        self.placements = {}
        self.plan_calls = 0
        self.weight_sync_calls = 0
        self.pending_reduce = False

    def construct_local_master_ptr_pool(self, layer, weights1, weights2, grads1, grads2):
        self.masters[layer] = ((weights1, weights2), (grads1, grads2))

    def allocate_microbatch_slot(self, layer):
        slot = 2 * layer + self.next_slot[layer] % 2
        self.next_slot[layer] += 1
        return slot

    def update_placement(self, slot, routing_map):
        self.placements[slot] = routing_map[0].int().argmax().item()
        self.plan_calls += 1

    def weight_sync(self, slot, *, async_finish):
        self.weight_sync_calls += 1
        weights, _ = self.masters[slot // 2]
        expert = self.placements[slot]

        def copy_weights():
            self.local_replica_fc1_weight_buffer.copy_(weights[0][expert])
            self.local_replica_fc2_weight_buffer.copy_(weights[1][expert])

        if async_finish:
            return _Completion(copy_weights)
        copy_weights()

    def reroute(self, slot, probs, routing_map):
        assert routing_map[0, self.placements[slot]]
        return probs, routing_map

    def grad_reduce(self, slot, *, async_finish):
        assert async_finish and not self.pending_reduce
        self.pending_reduce = True
        _, grads = self.masters[slot // 2]
        expert = self.placements[slot]

        def reduce_grads():
            for master, replica in zip(
                grads, (self.local_replica_fc1_grad_buffer, self.local_replica_fc2_grad_buffer), strict=True
            ):
                master[expert].add_(replica[0])
                replica.zero_()
            self.pending_reduce = False

        return _Completion(reduce_grads)

    def mark_master_grad_ready(self, param):
        assert not self.pending_reduce


class _ReplicaLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, fc1, fc2):
        ctx.save_for_backward(value)
        ctx.weights = fc1, fc2
        return value * fc1 * fc2

    @staticmethod
    def backward(ctx, grad):
        (value,) = ctx.saved_tensors
        fc1, fc2 = ctx.weights
        fc1.main_grad.add_(grad * value * fc2)
        fc2.main_grad.add_(grad * value * fc1)
        return grad * fc1 * fc2, None, None


def _layer(expert_balance, manager, layer_number, weights):
    linears = [torch.nn.Module(), torch.nn.Module()]
    for linear, projection_weights in zip(linears, zip(*weights, strict=True), strict=True):
        linear.num_gemms = 3
        for index in range(linear.num_gemms):
            param = torch.nn.Parameter(torch.zeros(1))
            param.main_grad = torch.zeros_like(param)
            linear.register_parameter(f"weight{index}", param)
            if index < manager.num_local_master_experts:
                # Model the DDP bucket's deferred publication before direct reads.
                param._ensure_param_ready_callback = lambda param=param, weight=projection_weights[index]: (
                    param.data.fill_(weight)
                )
                param._ultra_ep_grad_ready = manager.mark_master_grad_ready
    experts = SimpleNamespace(linear_fc1=linears[0], linear_fc2=linears[1])
    balance = expert_balance(manager, experts, layer_number)

    def forward(*, hidden_states, **kwargs):
        hidden, slot = balance.begin(hidden_states)
        route = torch.stack((hidden[0] >= 0, hidden[0] < 0)).unsqueeze(0)
        probs, _ = balance.reroute(slot, route.float(), route)
        hidden, _ = balance.before_dispatch(slot, hidden, probs)
        balance.wait_for_weights()
        output = _ReplicaLinear.apply(hidden, linears[0].weight2, linears[1].weight2)
        return balance.finish(slot, output)

    return forward, linears


def test_flex_shared_expert_overlap_preserves_ultra_ep_restore_backward():
    ultra_ep = pytest.importorskip("megatron.core.transformer.moe.ultra_ep", exc_type=ImportError)
    from megatron.core.transformer.moe.token_dispatcher import MoEFlexTokenDispatcher

    restores = []
    manager = SimpleNamespace(weight_sync=lambda slot, *, async_finish: restores.append((slot, async_finish)))
    balance = SimpleNamespace(manager=manager)
    routed = torch.tensor([[2.0]], requires_grad=True)
    shared = torch.tensor([[3.0]], requires_grad=True)
    dispatcher = SimpleNamespace(
        config=SimpleNamespace(moe_enable_ultraep=True),
        _comm_manager=SimpleNamespace(release_router_probs=lambda: None),
        shared_experts=SimpleNamespace(
            linear_fc2_forward=lambda _: None,
            post_forward_comm=lambda: None,
            get_output=lambda: shared,
        ),
        hidden_shape=routed.shape,
    )
    restore_view = ultra_ep.ExpertBalance.finish(balance, 7, routed)
    output = MoEFlexTokenDispatcher.combine_postprocess(dispatcher, restore_view)
    output.sum().backward()

    torch.testing.assert_close(output, torch.tensor([[5.0]]))
    torch.testing.assert_close(routed.grad, torch.ones_like(routed))
    torch.testing.assert_close(shared.grad, torch.ones_like(shared))
    assert restores == [(7, False)]


@pytest.mark.parametrize(
    "bridge,group_size",
    [(False, 2), (False, 3), (False, 4), (True, 1)],
    ids=["mcore", "partial", "four", "native-vl-bridge"],
)
def test_full_recompute_reuses_placements_and_restores_each_layers_replicas(monkeypatch, bridge, group_size):
    ultra_ep = pytest.importorskip("megatron.core.transformer.moe.ultra_ep", exc_type=ImportError)
    from megatron.core.tensor_parallel import random as tp_random
    from megatron.core.transformer.transformer_block import TransformerBlock

    # Exercise MCore's reentrant checkpoint with only CUDA RNG state replaced.
    monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
    monkeypatch.setattr(tp_random, "_set_all_rng_states", torch.set_rng_state)

    manager = _ReplicaBuffer()
    weights = (((2, 3), (5, 7)), ((11, 13), (17, 19)))
    first, first_linears = _layer(ultra_ep.ExpertBalance, manager, 1, weights[0])
    second, second_linears = _layer(ultra_ep.ExpertBalance, manager, 2, weights[1])
    layers = [first, second]
    if group_size > 2:
        # Group size three leaves a partial checkpoint after the first shared-buffer overwrite.
        layers.extend(_layer(ultra_ep.ExpertBalance, manager, i, ((1, 1), (1, 1)))[0] for i in (3, 4))
    block = SimpleNamespace(
        config=SimpleNamespace(
            moe_enable_ultraep=True,
            enable_mhc_connections=False,
            fp8=None,
            fp4=None,
            distribute_saved_activations=False,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=group_size,
            _relax_ultraep_weight_reuse=group_size > 2,
        ),
        layers=layers,
        pg_collection=SimpleNamespace(tp=None),
        num_layers_per_pipeline_rank=len(layers),
    )

    if bridge:
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock

        def bridge_layer(layer):
            def forward(hidden_states, *, context=None, **kwargs):
                return layer(hidden_states=hidden_states, **kwargs), context

            return forward

        block.layers = [bridge_layer(first), bridge_layer(second)]
        block._get_layer = block.layers.__getitem__
        block.pre_process = False
        block._relax_native_checkpointed_forward = MethodType(
            Qwen3VLTransformerBlock._relax_native_checkpointed_forward, block
        )

    def run(value):
        if not bridge:
            return TransformerBlock._checkpointed_forward(block, value, None, None, None, None, None, None, False)
        return Qwen3VLTransformerBlock._checkpointed_forward(
            block,
            hidden_states=value,
            attention_mask=None,
            context=None,
            context_mask=None,
            rotary_pos_emb=None,
            attention_bias=None,
            packed_seq_params=None,
            padding_mask=None,
            use_inner_fp8_context=False,
        )

    inputs = [torch.tensor([value], requires_grad=True) for value in (2.0, -3.0, 4.0)]
    first_output, second_output = (run(value) for value in inputs[:2])
    first_output.backward()
    # Reuse the first microbatch's ring slot while the second is still live.
    third_output = run(inputs[2])
    second_output.backward()
    third_output.backward()

    torch.testing.assert_close(
        torch.cat((first_output, second_output, third_output)), torch.tensor([1716.0, -33915.0, 3432.0])
    )
    torch.testing.assert_close(torch.cat([value.grad for value in inputs]), torch.tensor([858.0, 11305.0, 858.0]))
    assert manager.plan_calls == 3 * len(layers)
    if group_size > 2:
        # Only original forwards transfer weights. Replay and backward reuse those snapshots.
        assert manager.weight_sync_calls == manager.plan_calls
    expected_grads = (((2574, -6783), (1716, -4845)), ((468, -1995), (396, -1785)))
    for linears, expected_layer in zip((first_linears, second_linears), expected_grads, strict=True):
        for linear, expected in zip(linears, expected_layer, strict=True):
            grads = torch.cat((linear.weight0.main_grad, linear.weight1.main_grad))
            torch.testing.assert_close(grads, torch.tensor(expected, dtype=torch.float32))


def test_ultraep_mtp_requires_a_dense_predictor():
    from megatron.core.transformer.transformer_config import TransformerConfig

    class DenseMTPConfig(TransformerConfig):
        mtp_uses_dense_ffn = True

    options = dict(
        num_layers=2,
        hidden_size=16,
        num_attention_heads=2,
        mtp_num_layers=1,
        num_moe_experts=4,
        moe_ffn_hidden_size=32,
        moe_grouped_gemm=True,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="alltoall",
        moe_enable_ultraep=True,
        moe_num_redundant_experts_per_rank=1,
        gated_linear_unit=True,
        add_bias_linear=False,
        bf16=True,
        gradient_accumulation_fusion=True,
    )
    with pytest.raises(ValueError, match="MTP"):
        TransformerConfig(**options)
    DenseMTPConfig(**options)


class _SparseReplicas(_ReplicaBuffer):
    num_local_physical_experts = 3

    def update_placement_sparse(self, slot, ids):
        assert ids.dtype == torch.int64
        self.placements[slot] = ids[0, 0].item()
        self.plan_calls += 1

    def reroute_sparse(self, slot, ids):
        ids.masked_fill_(ids == self.placements[slot], 2)

    def grad_reduce(self, slot, *, async_finish):
        assert not async_finish
        super().grad_reduce(slot, async_finish=True).current_stream_wait()


@pytest.mark.parametrize("mtp", [False, True], ids=["direct", "gpt-mtp"])
def test_mok_sparse_checkpoint_preserves_routes_and_restores_replicas(monkeypatch, mtp):
    import sys

    ultra_ep = pytest.importorskip("megatron.core.transformer.moe.ultra_ep", exc_type=ImportError)
    if not hasattr(ultra_ep, "MoKExpertBalance"):
        pytest.skip("MoK UltraEP requires the Blackwell Megatron patch")
    from megatron.core.transformer.moe.megakernel.mok.runtime import _MoKAutograd

    manager = _SparseReplicas()
    balance = ultra_ep.MoKExpertBalance(manager)
    fc1, fc2 = (tuple(torch.nn.Parameter(torch.tensor([v])) for v in values) for values in ((2.0, 3.0), (4.0, 5.0)))
    for param in fc1 + fc2:
        param.main_grad = torch.zeros_like(param)
    module = SimpleNamespace(
        ultra_ep=balance,
        autograd_routed_parameters=fc1 + fc2,
        routed_fc1_parameters=fc1,
        routed_fc2_parameters=fc2,
        mok_config=None,
        ep_group=object(),
        fsdp_bf16=False,
        use_mxfp8_weights=False,
        intermediate_size=1,
        swiglu_limit=None,
        situ_beta=None,
        quantized_routed_weights=lambda: (fc1 + balance.replica_weights[0], fc2 + balance.replica_weights[1]),
        main_grad_arguments=lambda: ((None, fc1[0].main_grad, None, fc2[0].main_grad), None),
        finish_routed_weight_gradients=lambda: (None,) * 4,
    )

    def build(workspace, config, ids, *, num_local_experts):
        assert num_local_experts == 3
        assert ids.tolist() == [[2, -1]]
        return ids

    def forward(config, workspace, schedule, x, probs, gate, up, down, w1, _, w2, **kwargs):
        assert schedule.tolist() == [[2, -1]]
        return x * w1[2] * w2[2], None

    def backward(config, workspace, schedule, context, grad, x, probs, gate, up, down, w1, _, w2, **kwargs):
        assert schedule.tolist() == [[2, -1]]
        balance.replica_grads[0][0].add_((grad * x * w2[2]).view(-1))
        balance.replica_grads[1][0].add_((grad * x * w1[2]).view(-1))
        return grad * w1[2] * w2[2], torch.zeros_like(probs)

    functional = SimpleNamespace(
        get_workspace=lambda *args, **kwargs: None, build_schedule=build, forward=forward, backward=backward
    )
    monkeypatch.setitem(sys.modules, "mok", SimpleNamespace(functional=functional))
    ids = torch.tensor([[0, -1]], dtype=torch.int32)
    x = torch.tensor([[2.0]], requires_grad=True)

    def run(hidden_states, input_ids, **kwargs):
        balance.prepare(module, 1)
        probs = torch.ones_like(input_ids, dtype=torch.float32)
        return _MoKAutograd.apply(module, hidden_states, probs, input_ids, None, *fc1, *fc2, None, None)

    if mtp:
        from megatron.core.tensor_parallel import random as tp_random
        from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer

        monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
        monkeypatch.setattr(tp_random, "_set_all_rng_states", torch.set_rng_state)
        layer = SimpleNamespace(
            config=_mok_mtp_config(),
            is_hybrid_mtp=False,
            tp_group=None,
            _proj_and_transformer_layer=run,
        )
        output = MultiTokenPredictionLayer._checkpointed_forward(layer, x, None, input_ids=ids)
    else:
        checkpoint = ultra_ep.with_checkpoint_placements(run)
        with torch.no_grad():
            first = checkpoint(x, ids)
        output = checkpoint(x, ids)
        assert first.item() == 16

    # Overwrite the shared replica before backward, after replay in the direct case.
    other = run(x, torch.tensor([[1, -1]], dtype=torch.int32))
    assert output.item() == 16
    assert other.item() == 30
    output.sum().backward()
    assert ids.tolist() == [[0, -1]]
    assert manager.plan_calls == 2
    assert x.grad.item() == 8
    assert [p.main_grad.item() for p in fc1 + fc2] == [8, 0, 4, 0]
    other.sum().backward()
    assert x.grad.item() == 23
    assert [p.main_grad.item() for p in fc1 + fc2] == [8, 10, 4, 6]


def _mok_mtp_config(**overrides):
    from megatron.core.transformer.transformer_config import TransformerConfig

    options = dict(
        num_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        mtp_num_layers=1,
        num_moe_experts=256,
        moe_ffn_hidden_size=512,
        moe_grouped_gemm=True,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="alltoall",
        moe_megakernel_backend="mok",
        moe_enable_ultraep=True,
        moe_num_redundant_experts_per_rank=2,
        activation_func=torch.nn.functional.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        bf16=True,
        gradient_accumulation_fusion=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
    )
    return TransformerConfig(**(options | overrides))


def test_mok_ultra_ep_routed_mtp_config():
    from megatron.core.transformer.moe import ultra_ep

    if not hasattr(ultra_ep, "MoKExpertBalance"):
        with pytest.raises(ValueError, match="UltraEP"):
            _mok_mtp_config()
        return

    assert _mok_mtp_config().moe_enable_ultraep
    with pytest.raises(ValueError, match="UltraEP"):
        _mok_mtp_config(moe_single_grouped_weight=True)
    with pytest.raises(ValueError, match="UltraEP"):
        _mok_mtp_config(moe_megakernel_backend_config={"fsdp_bf16": True})
    with pytest.raises(ValueError, match="distinct routed MTP layers"):
        _mok_mtp_config(mtp_num_layers=2, mtp_use_repeated_layer=True)


def test_ultra_ep_republishes_ddp_addresses_after_selective_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    ultra_ep = pytest.importorskip("megatron.core.transformer.moe.ultra_ep", exc_type=ImportError)
    from relax.backends.megatron.weight_update import train_offload

    monkeypatch.setattr(train_offload, "_PIN_MEMORY", False)
    monkeypatch.setattr(train_offload, "_NON_BLOCKING", False)
    monkeypatch.setattr(train_offload.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(train_offload, "device_module", SimpleNamespace(empty_cache=lambda: None))
    manager = _ReplicaBuffer()
    layer = torch.nn.Module()
    layer.linear_fc1, layer.linear_fc2 = torch.nn.Module(), torch.nn.Module()
    weights = torch.arange(4, dtype=torch.bfloat16)
    grads = torch.ones(4)
    for i, proj in enumerate((layer.linear_fc1, layer.linear_fc2)):
        for j in range(2):
            start = 2 * i + j
            param = torch.nn.Parameter(weights[start : start + 1])
            param.main_grad = grads[start : start + 1]
            proj.register_parameter(f"weight{j}", param)
        proj.register_parameter("weight2", torch.nn.Parameter(torch.zeros(1)))
    layer.ultra_ep = ultra_ep.ExpertBalance(manager, layer, 1)
    layer.expert_parallel_buffers = [SimpleNamespace(param_data=weights, grad_data=grads)]
    args = SimpleNamespace(
        offload_train=True, selective_offload=True, optimizer_cpu_offload=True, moe_enable_ultraep=True, fp8=None
    )
    offloader = train_offload.MegatronTrainStateOffloader([layer], None, args)
    with torch.no_grad():
        layer.ultra_ep.begin(torch.zeros(1))
        # Clear the stand-in registry to require fresh registration even if the allocator reuses an address.
        for _ in range(2):
            offloader.offload()
            assert weights.untyped_storage().nbytes() == grads.untyped_storage().nbytes() == 0
            offloader.reload()
            torch.testing.assert_close(weights, torch.arange(4, dtype=torch.bfloat16))
            assert grads.count_nonzero() == 0
            manager.masters.clear()
            layer.ultra_ep.begin(torch.zeros(1))
            (fc1, fc2), (grad1, grad2) = manager.masters[1]
            assert [t.data_ptr() for t in fc1 + fc2] == [t.data_ptr() for t in weights]
            assert [t.data_ptr() for t in grad1 + grad2] == [t.data_ptr() for t in grads]
            grads.fill_(1)
