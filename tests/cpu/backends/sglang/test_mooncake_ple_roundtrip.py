# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import ctypes
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version


sglang = pytest.importorskip("sglang")
if Version(sglang.__version__) < Version("1.0.0"):
    pytest.skip("Requires SGLang v1", allow_module_level=True)
else:
    from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
    from sglang.srt.mem_cache.pool_host.mamba import ALLOC_MEMORY_FUNCS, MambaPoolHost
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore


def make_host(*, side_states=True):
    device = object.__new__(MambaPool)
    device.size = 6
    device.device = "cpu"
    device.num_mamba_layers = 2
    device.mamba_layer_ids = [0, 1]
    device._slot_siblings = []
    device.mamba_cache = MambaPool.State(
        conv=[torch.arange(168, dtype=torch.float32).reshape(2, 7, 4, 3)],
        temporal=torch.arange(168, dtype=torch.float32).reshape(2, 7, 2, 2, 3) + 1000,
    )
    if side_states:
        conv = ShortConvPool(
            size=6,
            state_shape=(4, 3),
            layer_ids=[2],
            dtype=torch.bfloat16,
            device="cpu",
        )
        gram = NGramPool(size=6, context_len=2, eos_token_id=0, device="cpu")
        conv.conv_state.copy_(torch.arange(84).reshape(1, 7, 4, 3) + 2000)
        gram.context.copy_(torch.arange(14).reshape(7, 2) + 3000)
        device.register_slot_state(conv)
        device.register_slot_state(gram)

    def allocate(dims, *, dtype, device, **kwargs):
        return torch.empty(dims, dtype=dtype, device=device)

    # Only the GPU host-memory allocator is replaced. Product pool sizing,
    # serialization, indexed copies, keys and receipt validation all execute.
    with patch.dict(ALLOC_MEMORY_FUNCS, {"cpu": allocate}):
        host = MambaPoolHost(
            device.get_device_pool_infos()[0].buffer_info,
            2.0,
            0,
            device_capacity=device.size,
            pin_memory=False,
            layout="page_first_direct",
        )
    return device, host


def payloads(device):
    tensors = [*device.mamba_cache.conv, device.mamba_cache.temporal]
    out = [(tensor, 1) for tensor in tensors]
    for sibling in device._slot_siblings:
        for _, tensor, _, _ in sibling.iter_transfer_state_entries():
            out.append((tensor, 0))
    return out


class BufferStore:
    """External storage boundary: copies the exact bytes at product
    pointers."""

    def __init__(self):
        self.objects = {}
        self.short_key = None

    def batch_is_exist(self, keys):
        return [int(key in self.objects) for key in keys]

    def batch_put_from(self, keys, ptrs, sizes, *args):
        for key, ptr, size in zip(keys, ptrs, sizes):
            self.objects[key] = ctypes.string_at(ptr, size)
        return [0] * len(keys)

    def batch_get_into(self, keys, ptrs, sizes):
        result = []
        for key, ptr, size in zip(keys, ptrs, sizes):
            data = self.objects.get(key)
            if data is None:
                result.append(-1)
                continue
            if key == self.short_key:
                data = data[:-1]
            ctypes.memmove(ptr, data, min(size, len(data)))
            result.append(len(data))
        return result


def make_store(host):
    store = object.__new__(MooncakeStore)
    store.mem_pool_host = SimpleNamespace(kv_buffer=None)
    store.registered_pools = {PoolName.MAMBA: host}
    store.mha_suffix = "0"
    store.mla_suffix = ""
    store.is_mla_backend = False
    store.should_split_heads = False
    store.config_prefix = "test"
    store._use_group_semantics = False
    store.store = BufferStore()
    return store


def transfer(indices):
    return PoolTransfer(
        name=PoolName.MAMBA,
        host_indices=torch.tensor(indices),
        keys=["first", "second"],
        hit_policy=PoolHitPolicy.ALL_PAGES,
    )


@pytest.mark.parametrize("side_states", [False, True])
def test_mamba_host_and_l3_restore_into_different_slots(side_states):
    device, host = make_host(side_states=side_states)
    expected = [tensor.index_select(axis, torch.tensor([1, 4])).clone() for tensor, axis in payloads(device)]
    host.backup_from_device_all_layer(device, torch.tensor([0, 3]), torch.tensor([1, 4]), "kernel_ascend")
    store = make_store(host)
    assert store.batch_set_v2([transfer([0, 3])]) == {PoolName.MAMBA: [True, True]}
    assert store.batch_exists_v2(["first", "second"], [transfer([0, 3])]).kv_hit_pages == 2
    for buffer in host.get_hybrid_pool_buffer():
        buffer.zero_()
    assert store.batch_get_v2([transfer([2, 5])]) == {PoolName.MAMBA: [True, True]}
    for layer in range(device.num_mamba_layers):
        host.load_to_device_per_layer(device, torch.tensor([2, 5]), torch.tensor([5, 2]), layer, "kernel_ascend")
    for (tensor, axis), value in zip(payloads(device), expected):
        torch.testing.assert_close(tensor.index_select(axis, torch.tensor([5, 2])), value, rtol=0, atol=0)
    if side_states:
        assert len([key for key in store.store.objects if "_slot_v1_" in key]) == 4
    else:
        assert sorted(store.store.objects) == [
            "test_first_0_conv_0",
            "test_first_0_temporal",
            "test_second_0_conv_0",
            "test_second_0_temporal",
        ]


@pytest.mark.parametrize("component", ["ple_ngram", "ple_short_conv"])
def test_missing_or_short_ple_component_is_not_a_hit(component):
    device, host = make_host()
    host.backup_from_device_all_layer(device, torch.tensor([0, 3]), torch.tensor([1, 4]), "kernel_ascend")
    store = make_store(host)
    store.batch_set_v2([transfer([0, 3])])
    ple_keys = [key for key in store.store.objects if "first" in key and "_slot_v1_" in key]
    assert len(ple_keys) == 2
    (key,) = (key for key in ple_keys if component in key)
    store.store.short_key = key
    assert store.batch_get_v2([transfer([2, 5])]) == {PoolName.MAMBA: [False, True]}
    del store.store.objects[key]
    assert store.batch_get_v2([transfer([2, 5])]) == {PoolName.MAMBA: [False, True]}
    assert store.batch_exists_v2(["first", "second"], [transfer([0, 3])]).kv_hit_pages == 0


def test_positive_short_read_is_not_a_complete_mamba_page():
    device, host = make_host(side_states=False)
    host.backup_from_device_all_layer(device, torch.tensor([0, 3]), torch.tensor([1, 4]), "kernel_ascend")
    store = make_store(host)
    store.batch_set_v2([transfer([0, 3])])
    store.store.short_key = "test_first_0_temporal"
    assert store.batch_get_v2([transfer([2, 5])]) == {PoolName.MAMBA: [False, True]}


def test_whole_page_short_read_is_rejected_before_writing():
    _, host = make_host()
    for buffer in host.get_hybrid_pool_buffer():
        buffer.fill_(7)
    before = host.get_data_page(0).clone()
    with pytest.raises(ValueError, match="expected"):
        host.set_from_flat_data_page(0, before[:-1])
    torch.testing.assert_close(host.get_data_page(0), before, rtol=0, atol=0)


def test_mamba_legacy_store_rejects_ple_before_writing() -> None:
    from sglang.srt.mem_cache.storage.npu_memcache import NpuMemcacheStore

    device, host = make_host()
    host.backup_from_device_all_layer(device, torch.tensor([0, 3]), torch.tensor([1, 4]), "kernel_ascend")
    store = object.__new__(NpuMemcacheStore)
    store.registered_pools = {PoolName.MAMBA: host}
    store.extra_backend_tag = None
    store.mha_suffix = "0"
    store.store = BufferStore()

    # With only temporal/conv keys, page 1's PLE pointers would overwrite page 2's data.
    with pytest.raises(NotImplementedError, match="slot"):
        store.batch_set_v2([transfer([0, 3])])
    assert not store.store.objects


def test_duplicate_slot_name_rejected():
    _, host = make_host()
    host.slot_state_keys = ("alias", "alias")
    with pytest.raises(ValueError, match="unique"):
        host.get_page_buffer_meta(torch.tensor([0]))
