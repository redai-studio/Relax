# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import activation_offload as offload


def test_activation_offload_budget_declines_new_buffer_without_allocation():
    pool = offload._Pool(0)
    assert pool.take(4096) is None
    assert pool.reserved == 0


def test_attention_input_replays_wide_intermediate_without_losing_residual_gradients():
    import weakref
    from contextvars import ContextVar

    class Mix(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, *, return_residual):
            wide = x * self.weight
            self.intermediate = weakref.ref(wide)
            return wide.square().sum(-1), None, x if return_residual else None

    mix = Mix()
    active = ContextVar("active", default=None)
    offload._checkpoint_attention_input(SimpleNamespace(self_attention_hyper_connection=mix), active)
    x = torch.arange(8.0).reshape(2, 4).requires_grad_()
    token = active.set([])
    try:
        y, _, residual = mix(x, return_residual=True)
    finally:
        active.reset(token)
    assert mix.intermediate() is None  # backward must regenerate the wide square input
    (y.sum() + residual.sum()).backward()
    torch.testing.assert_close(x.grad, 1 + 0.5 * x.detach())
    torch.testing.assert_close(mix.weight.grad, x.detach().square().sum())


@pytest.fixture
def host_copy_queue(monkeypatch):
    from contextlib import nullcontext

    from relax.utils.activation_transfer import TransferQueue

    # Exercise the actual queue and tensor copies. CUDA stream/fence calls are
    # the only device boundary. Hardware ordering is covered in the CUDA suite.
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    def create(record_event, direction="d2h"):
        return TransferQueue(SimpleNamespace(device=torch.device("cpu"), record_event=record_event), direction)

    return create


def test_intermediate_copy_waits_for_compute_and_declines_if_priority_outlasts_it(host_copy_queue, monkeypatch):
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import ContextVar
    from threading import Event

    from relax.utils.activation_transfer import Transfer

    # Control only CUDA completion and the clock. The hook, staging, priority
    # queue and fallback all use the real policy.
    busy = Event()
    stream = SimpleNamespace(record_event=lambda: SimpleNamespace(query=lambda: not busy.is_set()))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(offload, "perf_counter_ns", lambda: 0)
    value = torch.arange(8)
    pool = offload._Pool(value.nbytes)
    block = pool.take(value.nbytes)
    block.buffer = torch.zeros(value.nbytes, dtype=torch.uint8)
    unused = Transfer()
    unused.set_result(stream.record_event())
    pool.put(block, unused)
    queue = host_copy_queue(stream.record_event)
    with ThreadPoolExecutor(max_workers=1) as probes:
        rt = SimpleNamespace(device=value.device, pool=pool, downloads=queue, probes=probes)
        saves = offload._LayerSaves(rt, torch.nn.Module(), 1, {0})
        slot = offload._Candidate(0, weakref.ref(value), value._version, value)
        saves.candidates[id(value)] = slot
        saves.prepare()
        slot.prepared.result(timeout=5)
        layer = torch.nn.Module()
        layer.self_attention = torch.nn.Identity()
        layer.pre_mlp_layernorm = torch.nn.Identity()
        batch = ContextVar("batch")
        batch.set([saves])
        offload._offer_intermediate_window(layer, batch, SimpleNamespace(available=True))
        with queue.priority():
            layer.self_attention(value)
            assert saves.saved is None
            busy.set()
            layer.pre_mlp_layernorm(value)
            assert saves.saved is not None
            busy.clear()
        slot.value.done.result(timeout=5)
        assert slot.value.value.data_ptr() == value.data_ptr()
        assert not block.buffer.any()


def test_activation_prefetch_budget_counts_ready_saves_until_release(host_copy_queue, monkeypatch):
    import weakref

    stream = SimpleNamespace(record_event=lambda: SimpleNamespace(query=lambda: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    src = torch.arange(8)
    monkeypatch.setattr(offload, "_PREFETCH_BYTES", src.nbytes)
    # Real save/restore and queue, substituting pageable CPU storage for pinned memory.
    rt = SimpleNamespace(
        device=src.device,
        pool=offload._Pool(2 * src.nbytes),
        downloads=host_copy_queue(stream.record_event),
        uploads=host_copy_queue(stream.record_event, "h2d"),
        limit=1024,
    )
    first_layer, second_layer = (offload._LayerSaves(rt, torch.nn.Module(), i, set()) for i in (1, 2))

    def save(layer, value):
        buf = rt.pool.take(value.nbytes)
        buf.buffer = torch.empty(value.nbytes, dtype=torch.uint8)
        item = offload._Save(value)
        item.submit(buf, rt, "test/D2H", producer=stream.record_event(), window_open=lambda: True)
        layer.saved = weakref.ref(item)
        item.done.result(timeout=5)
        return item

    first, second = save(first_layer, src), save(second_layer, src + 1)
    second_layer.prefetch()
    second.ready.result(timeout=5)
    rt.uploads.submit(torch.zeros(1), torch.ones(1), None, "marker").result(timeout=5)
    torch.testing.assert_close(second.value, src + 1)
    first_layer.prefetch()
    assert first.ready is None
    del second
    first_layer.prefetch()
    first.ready.result(timeout=5)
    torch.testing.assert_close(first.value, src)


def test_activation_queue_holds_storage_until_copy_completes(host_copy_queue):
    import weakref
    from threading import Event

    polling, complete = Event(), Event()

    def query():
        polling.set()
        return complete.is_set()

    queue = host_copy_queue(lambda: SimpleNamespace(query=query))
    src, dst = torch.arange(8), torch.empty(8, dtype=torch.int64)
    source, target = weakref.ref(src), weakref.ref(dst)
    ticket = queue.submit(dst, src, None, "test/lifetime")
    del src, dst
    try:
        assert polling.wait(timeout=5)
        assert ticket.done() and not ticket.host_reusable()
        assert source() is not None and target() is not None
        torch.testing.assert_close(target(), source())
    finally:
        complete.set()
    queue.submit(torch.zeros(1), torch.ones(1), None, "test/marker").result(timeout=5)
    assert source() is None and target() is None


def test_activation_reclaim_preserves_an_inflight_copy_fence(host_copy_queue):
    from threading import Event, current_thread

    # Stop it between submitting the copy and publishing its fence.
    entered, release, dma_complete = Event(), Event(), Event()
    producer_thread = current_thread()

    def query():
        assert current_thread() is not producer_thread
        return dma_complete.is_set()

    fence = SimpleNamespace(query=query)

    def record_event():
        entered.set()
        if not release.wait(timeout=5):
            raise TimeoutError("copy was never released")
        return fence

    queue = host_copy_queue(record_event)
    source = torch.arange(8, dtype=torch.int32)
    pool = offload._Pool(source.nbytes)
    block = pool.take(source.nbytes)
    assert block is not None
    block.buffer = torch.full_like(source, -1).view(torch.uint8)
    dest = block.allocate(source.nbytes, source.dtype)
    producer = SimpleNamespace(query=lambda: True)
    ticket = queue.submit(dest, source, producer, "test/withdraw")
    try:
        assert entered.wait(timeout=5)
        assert queue.reclaim_source(ticket) is source
        assert not ticket.done()
        pool.put(block, ticket)
        release.set()
        assert ticket.result(timeout=5) is fence
        # The event has been recorded, but the DMA still owns the host pages.
        assert pool.take(source.nbytes) is None
    finally:
        release.set()
        dma_complete.set()
    # A following copy can only start after the previous one has finished.
    queue.submit(torch.empty_like(source), source, None, "test/marker").result(timeout=5)
    assert pool.take(source.nbytes) is block
    assert queue.reclaim_source(ticket) is None
    torch.testing.assert_close(dest, source)


@pytest.mark.parametrize("gate", ["producer", "window"])
def test_priority_enters_during_driver_poll_and_invalidates_previous_admission(host_copy_queue, gate):
    from threading import Event

    polling, resume, checked_fence, completed = (Event() for _ in range(4))

    def poll():
        polling.set()
        if not resume.wait(timeout=5):
            raise TimeoutError("dependency query held the submission lock")
        return True

    def native_ready():
        checked_fence.set()
        return completed.is_set()

    queue = host_copy_queue(lambda: SimpleNamespace(query=completed.is_set))
    src = torch.ones(2)
    dst = torch.zeros_like(src)
    producer = SimpleNamespace(query=poll if gate == "producer" else lambda: True)
    ticket = queue.submit(dst, src, producer, "test/native", admit=poll if gate == "window" else None)
    try:
        assert polling.wait(timeout=5)
        with queue.priority(lambda: SimpleNamespace(query=native_ready)):
            pass
        resume.set()
        assert checked_fence.wait(timeout=5)
        torch.testing.assert_close(dst, torch.zeros_like(src))
    finally:
        resume.set()
        completed.set()
    ticket.result(timeout=5)
    torch.testing.assert_close(dst, src)


def test_activation_offload_version_witness_detects_write_after_original_view_dies():
    import torch

    from relax.backends.megatron.activation_offload import _version_witness

    base = torch.ones(32)
    view = base.view(-1)
    witness = _version_witness(view)
    assert witness.untyped_storage().nbytes() == 0
    initial = base._version
    del view
    base.add_(2)
    assert witness._version == base._version > initial


def test_activation_offload_saves_dynamic_shapes_under_dynamo():
    saves = offload._LayerSaves(SimpleNamespace(device=torch.device("cpu")), torch.nn.Module(), 4, set())

    @torch.compile(backend="eager", dynamic=True)
    def pack(value):
        return saves.pack(value)

    for length in (17, 29):
        x = torch.arange(length, dtype=torch.float32, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, saves.unpack):
            loss = x.square().sum()
        loss.backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())


@pytest.mark.parametrize(
    "modules",
    [
        ("qsa",),
        ("qsa", "gdn"),
        ("gdn",),
        ("CostlyAttention",),
        ("layer",),
    ],
)
def test_selective_offload_splits_mixed_checkpoints_and_leaves_mtp_native(monkeypatch, modules):
    from copy import deepcopy

    from torch.utils.checkpoint import checkpoint

    tp = pytest.importorskip("megatron.core.tensor_parallel")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_layer import TransformerLayer

    # CPU checkpoint uses real reentrant autograd; the CUDA runtime is the only
    # simulated device boundary. GPU DMA has a separate stream/gradient test.
    monkeypatch.setattr(tp, "checkpoint", lambda fn, distribute, *xs: checkpoint(fn, *xs, use_reentrant=True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(offload, "_Runtime", lambda *args: SimpleNamespace(device=torch.device("cpu")))

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.25))
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return torch.sin(x * self.weight)

    class QwenSparseSelfAttention(Attention):
        pass

    class GatedDeltaNet(Attention):
        pass

    class CostlyAttention(Attention):
        pass

    native = modules in (("CostlyAttention",), ("layer",))

    # Retain the installed TransformerLayer checkpoint dispatcher across Core
    # versions. Supply a small differentiable MLP for this synthetic decoder.
    def mlp_with_residual(layer, hidden, *args, **kwargs):
        return hidden + layer.mlp(hidden)

    monkeypatch.setattr(TransformerLayer, "_relax_native_forward_mlp", mlp_with_residual)

    class Layer(TransformerLayer):
        __call__ = torch.nn.Module.__call__

        def __init__(self, i):
            torch.nn.Module.__init__(self)
            self.is_moe_layer = False
            self.layer_number = i
            if native:
                self.self_attention = CostlyAttention() if i == 3 else Attention()
            else:
                self.self_attention = QwenSparseSelfAttention() if i % 4 == 0 else GatedDeltaNet()
            self.mlp = Attention()
            self.self_attention_hyper_connection = Attention()
            self.config = SimpleNamespace(distribute_saved_activations=False)

        def forward(self, hidden_states, **kwargs):
            h = hidden_states + self.self_attention(self.self_attention_hyper_connection(hidden_states))
            return self._forward_mlp(h), None

    class Decoder(TransformerBlock if native else Qwen3VLTransformerBlock):
        __call__ = torch.nn.Module.__call__

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.layers = torch.nn.ModuleList(Layer(i) for i in range(1, 9))
            self.num_layers_per_pipeline_rank = len(self.layers)
            self.config = SimpleNamespace(
                bf16=True,
                fp8=False,
                fp4=False,
                pipeline_model_parallel_size=1,
                recompute_granularity="full",
                recompute_method="uniform",
                recompute_num_layers=2,
                distribute_saved_activations=False,
            )
            self.pg_collection = SimpleNamespace(tp=None)
            self.config.enable_mhc_connections = False
            self.pre_process = False

        def _get_layer(self, i):
            return self.layers[i]

        def reference_forward(self, x):
            for layer in self.layers:
                x, _ = layer(x)
            return x

        def forward(self, x):
            if native:
                return self._checkpointed_forward(x, None, None, None, None, None, None, False)
            return self._checkpointed_forward(x, None, None, None, None, None, None, None, False)

    model = torch.nn.Module()
    if native:
        backbone = model
    else:
        backbone = model.language_model = torch.nn.Module()
    dec = backbone.decoder = Decoder()
    mtp = backbone.mtp = Attention()
    reference = deepcopy(model)
    offload.install(model, 1, modules=modules)
    x = torch.tensor([0.2, -0.6], requires_grad=True)
    z = x.detach().clone().requires_grad_()
    y = dec(x)
    y = y + checkpoint(mtp, y, use_reentrant=True)
    ref_backbone = getattr(reference, "language_model", reference)
    ref = ref_backbone.decoder.reference_forward(z)
    ref = ref + ref_backbone.mtp(ref)
    torch.testing.assert_close(y, ref)
    y.sum().backward()
    ref.sum().backward()
    torch.testing.assert_close(x.grad, z.grad)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    selected = [i for i in range(1, 9) if ("qsa" if i in (4, 8) else "gdn") in modules]
    if native:
        selected = list(range(1, 9)) if modules == ("layer",) else [3]
    assert [layer.self_attention.calls for layer in dec.layers] == [1 if i in selected else 2 for i in range(1, 9)]
    assert all(
        layer.self_attention_hyper_connection.calls == (1 if modules == ("layer",) else 2) for layer in dec.layers
    )
    assert all(layer.mlp.calls == (1 if modules == ("layer",) else 2) for layer in dec.layers)
    assert mtp.calls == 2
