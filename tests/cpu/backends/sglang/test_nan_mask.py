# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU weight publication through the production verl wire and scheduler
loader."""

import json
import math
from contextlib import nullcontext

import pytest
import torch

from relax.backends.sglang.delta_weight_sync import delta_loader, nan_mask
from relax.distributed.delta_weight_sync import codec


@pytest.mark.parametrize("destination_gap", [0, 4])
@pytest.mark.parametrize(
    ("dtype", "word", "infinity", "sign"),
    [
        (torch.float16, torch.int16, 0x7C00, -(1 << 15)),
        (torch.bfloat16, torch.int16, 0x7F80, -(1 << 15)),
        (torch.float32, torch.int32, 0x7F800000, -(1 << 31)),
    ],
)
def test_masked_row_copy_interpreter(monkeypatch, destination_gap, dtype, word, infinity, sign):
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction

    from relax.backends.sglang.delta_weight_sync import masked_copy_kernel as kernel

    words = torch.tensor(
        [0, sign, 1, sign + 1, infinity, sign + infinity, infinity + 1, sign + infinity + 3], dtype=word
    )
    source = words.repeat(155)[: 65 * 19].reshape(65, 19).view(dtype)[:, 1:10]
    backing = torch.full((65, 9 + destination_gap), infinity + 7, dtype=word)
    destination = backing.view(dtype)[:, destination_gap : destination_gap + 9]
    expected = backing.clone()
    expected[:, destination_gap : destination_gap + 9] = torch.where(
        torch.isnan(source), destination.view(word), source.view(word)
    )
    # Execute the actual Triton address/mask expressions on CPU, without a CUDA launch.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(kernel, "_copy_present_rows", InterpretedFunction(kernel._copy_present_rows.fn))
    version, source_version = destination._version, source._version
    assert kernel.copy_present(destination, source)
    assert destination._version == version + 1
    assert source._version == source_version
    assert torch.equal(backing, expected)


def test_masked_row_copy_rejects_general_views_and_overlap(monkeypatch):
    pytest.importorskip("triton")
    from relax.backends.sglang.delta_weight_sync import masked_copy_kernel as kernel

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    matrix = torch.zeros(4, 12)
    pairs = [
        (torch.empty(4, 6), matrix[:, ::2]),
        (torch.empty(12, 4), matrix.T),
        (torch.empty(4, 6), matrix[:1, :6].expand(4, 6)),
        (matrix[:1, :6].expand(4, 6), torch.empty(4, 6)),
        (matrix.to_sparse(), matrix),
        (torch.empty(2, 2, 6), matrix.view(2, 2, 12)[:, :, :6]),
        (matrix[:, :6], matrix[:, 6:]),  # Disjoint columns, overlapping bounding ranges.
        (matrix[:, 1:7], matrix[:, :6]),
        (torch.empty(4, 6), matrix[:1, :6]),  # Broadcasting stays native.
        (torch.empty(4, 6, requires_grad=True), matrix[:, :6]),
        (torch.empty(4, 6), torch._neg_view(matrix[:, :6])),
    ]
    with torch.inference_mode():
        pairs.append((torch.empty(4, 6), matrix[:, :6]))
    for destination, source in pairs:
        assert not kernel.copy_present(destination, source)


def test_masked_row_copy_seed_warmup_is_compile_only(monkeypatch):
    pytest.importorskip("triton")
    from relax.backends.sglang.delta_weight_sync import masked_copy_kernel as kernel

    calls = []
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    for name in ("_copy_present", "_copy_present_rows"):
        monkeypatch.setattr(getattr(kernel, name), "warmup", lambda *args, **kwargs: calls.append((args, kwargs)))
    tensor = torch.ones(4, 8, dtype=torch.bfloat16)
    version = tensor._version
    kernel.warmup_copy_present(tensor)
    assert len(calls) == 2
    assert calls[0][0][2] == 1
    assert calls[1][0][2:6] == (1, 1, 1, 1)
    assert all(kwargs == {"BLOCK": 256, "grid": (1,)} for _, kwargs in calls)
    assert tensor._version == version
    assert torch.equal(tensor, torch.ones_like(tensor))


class NativeCopyModel(torch.nn.Module):
    """The native dispatcher owns each TP slice and every model loader
    invocation."""

    def __init__(self, templates, *, tp_axis=0, tp_rank=0, tp_size=1):
        super().__init__()
        self.tp_axis, self.tp_rank, self.tp_size = tp_axis, tp_rank, tp_size
        self.weights = torch.nn.ParameterDict(
            {
                name: torch.nn.Parameter(torch.zeros_like(self.local_slice(value)), requires_grad=False)
                for name, value in templates.items()
            }
        )
        self.register_buffer("untargeted", torch.tensor([17, 29], dtype=torch.int32))
        self.calls = []

    def local_slice(self, value):
        width, remainder = divmod(value.shape[self.tp_axis], self.tp_size)
        assert not remainder
        return value.narrow(self.tp_axis, self.tp_rank * width, width)

    def load_weights(self, weights):
        self.calls.append([name for name, _ in weights])
        for name, value in weights:
            self.weights[name].copy_(self.local_slice(value))


@pytest.fixture
def small_bitmap_slots(monkeypatch):
    from relax.distributed.delta_weight_sync import bitmap_codec

    monkeypatch.setattr(bitmap_codec, "MIN_POSITION_SAVINGS", 8)


def row(name, shape, values, positions=None):
    indices = None if positions is None else torch.tensor(positions, dtype=torch.int32)
    return name, shape, values.dtype, indices, values.reshape(-1)


def packed(*groups, budget=1024):
    bucket = codec.WireBucket(budget)
    frames = []
    for group in groups:
        ready = bucket.offer(*codec.encode(group, max_bytes=budget))
        if ready is not None:
            frames.append(ready)
    tail = bucket.finish()
    if tail is not None:
        frames.append(tail)
    return frames


def install(model, frames, *, budget=1024):
    for metadata, raw in frames:
        codec.validate_directory(metadata, max_bytes=budget)
        assert raw.nbytes == metadata["bytes"]
        for spec, positions, values in codec.frame_flushes(metadata, raw):
            for blob in (positions, values):
                if blob.numel():
                    assert blob.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
            nan_mask.apply_flush(model, spec, positions, values)


@pytest.mark.parametrize(
    ("dtype", "word", "one", "two", "minus_zero", "old_nan", "new_nan", "new_payload", "untouched_nan"),
    [
        (torch.bfloat16, torch.int16, 0x3F80, 0x4000, -32768, 0x7FC1, 0x7FC2, 0x7FC3, 0x7F81),
        (
            torch.float32,
            torch.int32,
            0x3F800000,
            0x40000000,
            -(2**31),
            0x7FC00001,
            0x7FC00002,
            0x7FC00003,
            0x7F800001,
        ),
    ],
)
def test_full_writes_true_nan_and_sparse_treats_it_as_an_unmodified_coordinate(
    dtype, word, one, two, minus_zero, old_nan, new_nan, new_payload, untouched_nan
):
    initial = torch.tensor([minus_zero, 0, one, one, old_nan, untouched_nan], dtype=word)
    reference = torch.tensor([0, minus_zero, new_nan, two, new_payload, untouched_nan], dtype=word)
    names = ("weight", "empty", "unlisted")
    model = NativeCopyModel({name: initial.view(dtype) for name in names})
    install(model, packed([row(name, (6,), initial.view(dtype)) for name in names]))
    for parameter in model.weights.values():
        assert torch.equal(parameter.view(word), initial)

    # Positions 2 and 4 deliberately carry real NaNs. Fixed verl treats both as
    # placeholders; the expected sparse bits differ from the independent FULL.
    changed = reference[:5].view(dtype)
    empty = changed[:0]
    frames = packed([row("weight", (6,), changed, [0, 1, 2, 3, 4]), row("empty", (6,), empty, [])])
    install(model, frames)

    dense_oracle = NativeCopyModel({"weight": reference.view(dtype)})
    install(dense_oracle, packed([row("weight", (6,), reference.view(dtype))]))
    sparse_bits = model.weights["weight"].view(word)
    assert torch.equal(sparse_bits, torch.tensor([0, minus_zero, one, two, old_nan, untouched_nan], dtype=word))
    assert (sparse_bits != dense_oracle.weights["weight"].view(word)).nonzero().flatten().tolist() == [2, 4]
    assert torch.equal(model.weights["empty"].view(word), initial)
    assert torch.equal(model.weights["unlisted"].view(word), initial)
    assert model.calls == [list(names), ["weight", "empty"]]
    assert model.untargeted.tolist() == [17, 29]

    # Updating an existing NaN to a non-NaN is still representable.
    install(model, packed([row("weight", (6,), torch.tensor([2.0], dtype=dtype), [4])]))
    assert model.weights["weight"].view(word)[4] == two


@pytest.mark.parametrize(("shape", "axis", "tp_size"), [((6, 5), 0, 3), ((2, 8, 3), 1, 2)])
def test_native_tp_slice_and_loader_invocations_survive_packing(shape, axis, tp_size):
    before = (torch.arange(math.prod(shape), dtype=torch.float32) + 1).reshape(shape)
    indices = [0, before.numel() // 2, before.numel() - 1]
    changed = torch.tensor([-0.0, -2.0, 5.0], dtype=torch.float32)
    expected = before.clone()
    expected.view(torch.int32).reshape(-1)[indices] = changed.view(torch.int32)
    frames = packed(
        [row("table", shape, before)],
        [row("table", shape, changed, indices)],
        [row("table", shape, changed[:0], [])],
    )
    assert len(frames) == 1
    assert [group["encoding"] for group in frames[0][0]["flushes"]] == ["dense", "indices", "indices"]
    for rank in range(tp_size):
        model = NativeCopyModel({"table": before}, tp_axis=axis, tp_rank=rank, tp_size=tp_size)
        install(model, frames)
        local_width = shape[axis] // tp_size
        oracle = expected.view(torch.int32).narrow(axis, rank * local_width, local_width)
        assert torch.equal(model.weights["table"].view(torch.int32), oracle)
        assert model.calls == [["table"], ["table"], ["table"]]


def test_mixed_dense_and_sparse_flushes_are_typed_and_ordered():
    float_words = torch.tensor([0x7FC00005, 0x3F800000], dtype=torch.int32)
    index_values = torch.tensor([11, 22], dtype=torch.int32)
    floating = float_words.view(torch.float32)
    model = NativeCopyModel({"float_weight": floating, "int_weight": index_values})
    model.weights["float_weight"].fill_(1.0)
    frames = packed(
        [
            row("float_weight", (2,), floating),
            row("int_weight", (2,), index_values),
            row("float_weight", (2,), torch.tensor([-0.0]), [1]),
        ]
    )
    ((metadata, _),) = frames
    assert [group["encoding"] for group in metadata["flushes"]] == ["dense", "dense", "indices"]
    install(model, frames)
    assert model.calls == [["float_weight"], ["int_weight"], ["float_weight"]]
    assert model.weights["int_weight"].dtype == torch.int32
    assert torch.equal(model.weights["int_weight"], index_values)
    assert model.weights["float_weight"].view(torch.int32).tolist() == [0x7FC00005, -(2**31)]

    # The NaN-sentinel codec supports floating sparse storage. Integer FULL is
    # eligible; encoding sparse integer or complex input fails before delivery.
    for dtype in (torch.int32, torch.complex64):
        with pytest.raises(ValueError, match="sparse storage dtype"):
            codec.encode([row("not_a_floating_sparse_slot", (2,), torch.ones(1, dtype=dtype), [0])], max_bytes=1024)


@pytest.mark.parametrize("corrupt", ["positions", "values"])
def test_wire_checksum_rejects_corruption_before_the_native_loader(corrupt):
    data = torch.tensor([7.0], dtype=torch.bfloat16)
    model = NativeCopyModel({"weight": torch.zeros(2, dtype=data.dtype)})
    ((metadata, raw),) = packed([row("weight", (2,), data, [1])])
    altered = raw.clone()
    group = metadata["flushes"][0]
    offset = group["offset" if corrupt == "positions" else "value_offset"]
    altered[offset] ^= 1
    with pytest.raises(RuntimeError, match="delta checksum mismatch"):
        install(model, [(metadata, altered)])
    assert not model.calls
    assert not model.weights["weight"].any()
    install(model, [(metadata, raw)])
    assert torch.equal(model.weights["weight"], torch.tensor([0.0, 7.0], dtype=data.dtype))


def test_loader_failure_restores_normal_copy_before_next_full_publication():
    class FailingLoader(NativeCopyModel):
        def load_weights(self, weights):
            assert torch.Tensor.copy_ is not original
            raise RuntimeError("native loader failed")

    original = torch.Tensor.copy_
    values = torch.tensor([2.0])
    frames = packed([row("weight", (2,), values, [0])])
    with pytest.raises(RuntimeError, match="native loader failed"):
        install(FailingLoader({"weight": torch.zeros(2)}), frames)
    assert torch.Tensor.copy_ is original

    model = NativeCopyModel({"weight": torch.zeros(2)})
    full = torch.tensor([0x7FC00003, 0x40000000], dtype=torch.int32)
    install(model, packed([row("weight", (2,), full.view(torch.float32))]))
    assert torch.equal(model.weights["weight"].view(torch.int32), full)


def test_wire_budget_includes_alignment_between_packed_groups():
    values = torch.tensor([1.0])
    group = [row("weight", (2,), values, [0])]
    with pytest.raises(ValueError, match="budget"):
        codec.encode(group, max_bytes=11)

    single = codec.encode(group, max_bytes=12)
    assert single[1].nbytes == 12
    with pytest.raises(ValueError, match="bounds"):
        codec.validate_directory(single[0], max_bytes=11)

    # Two 12-byte flushes need 28 bytes with alignment. A cap of 26
    # admits each flush but forces the bucket to release the first.
    frames = packed(group, group, budget=26)
    assert [raw.nbytes for _, raw in frames] == [12, 12]
    ((metadata, raw),) = packed(group, group, budget=28)
    assert raw.nbytes == 28
    assert [group["offset"] for group in metadata["flushes"]] == [0, 16]
    codec.validate_directory(metadata, max_bytes=28)


@pytest.mark.parametrize("has_pending_frame", [False, True])
def test_bucket_rejects_an_oversize_packet_without_changing_existing_state(has_pending_frame):
    values = torch.arange(8, dtype=torch.float32)
    oversized = codec.encode([row("large", (8,), values)], max_bytes=32)
    legal = codec.encode([row("small", (4,), values[:4])], max_bytes=16)
    bucket = codec.WireBucket(16)
    if has_pending_frame:
        assert bucket.offer(*legal) is None
    with pytest.raises(ValueError, match="budget|limit"):
        bucket.offer(*oversized)
    pending = bucket.finish()
    if has_pending_frame:
        assert pending is not None
        assert pending[0] == legal[0] and torch.equal(pending[1], legal[1])
    else:
        assert pending is None


@pytest.mark.parametrize("sparse", [False, True])
def test_receiver_decoded_chunk_budget_preserves_complete_tensor_order(sparse, monkeypatch):
    monkeypatch.setattr(nan_mask, "CHUNK_BYTES", 40)
    shapes = {"first": (4,), "second": (2, 3), "third": (8,)}
    templates = {name: torch.zeros(shape) for name, shape in shapes.items()}
    model = NativeCopyModel(templates)
    entries = [
        row(
            name,
            shape,
            torch.tensor([7.0]) if sparse else torch.full(shape, 7.0),
            [0] if sparse else None,
        )
        for name, shape in shapes.items()
    ]
    install(model, packed(entries))
    assert model.calls == [["first", "second"], ["third"]]
    for name, parameter in model.weights.items():
        expected = templates[name].reshape(-1).clone()
        expected[: 1 if sparse else len(expected)] = 7
        assert torch.equal(parameter.reshape(-1), expected)


def command(model, control, raw=None, status=None):
    weights = [(json.dumps(control), raw if raw is not None else torch.empty(0, dtype=torch.uint8))]
    if status is not None:
        weights.append(("__delta_capability__", status))
    delta_loader.load_delta_weights(model, weights)


def publish(model, frames, version, *, base=None):
    control = dict(
        version=version, base=base, seed=base is None, staging_budget_bytes=1024, receiver_gpu_budget_bytes=8192
    )
    command(model, dict(op="begin", **control))
    for frame, (metadata, raw) in enumerate(frames):
        status = torch.full((len(metadata["tensors"]),), 255, dtype=torch.uint8)
        command(model, dict(op="consume", version=version, frame=frame, metadata=metadata), raw, status)
        assert status.tolist() == [0] * len(metadata["tensors"])
    status = torch.full((1,), 255, dtype=torch.uint8)
    command(model, dict(op="finalize", version=version, frames=len(frames)), status=status)
    assert status.item() == 0
    assert model._relax_delta_receiver.version == version


@pytest.mark.parametrize(
    ("tp_rank", "own_rows"),
    [(0, [0, 1, 4, 5, 8, 9, 10]), (1, [2, 3, 6, 7, 11, 12, 13])],
)
def test_mamba_native_assignment_preserves_unchanged_bf16_tp_shards(tp_rank, own_rows):
    mamba = pytest.importorskip("sglang.srt.layers.attention.mamba.mamba", exc_type=ImportError)

    class ConvModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Parameter(torch.zeros(7, 1, 3, dtype=torch.bfloat16), requires_grad=False)
            # The Qwen3.5 GDN convolution uses the same query, key, value
            # loader registration, including unequal query/key and value widths.
            self.conv.weight_loader = mamba.mamba_v2_sharded_weight_loader(
                [(4, 0, False), (4, 0, False), (6, 0, False)], 2, tp_rank
            )

        def load_weights(self, items):
            params = dict(self.named_parameters())
            for name, loaded in items:
                param = params[name]
                param.weight_loader(param, loaded)

    before = torch.arange(20, 62).to(torch.bfloat16).reshape(14, 1, 3).view(torch.int16)
    before[0, 0, 1], before[2, 0, 1] = 0x7FC1, 0x7FC2
    before[1, 0, 2], before[3, 0, 2] = -32768, -32768
    model = ConvModel()
    publish(model, packed([row("conv", before.shape, before.view(torch.bfloat16))]), "1")
    assert torch.equal(model.conv.view(torch.int16), before[own_rows])
    initial_ptr = model.conv.data_ptr()

    # Change one element in every rank's query, key and value slices.
    positions = [0, 6, 12, 18, 24, 33]
    changed = torch.tensor([-32768, 0, 0x4000, 0x4040, 0x4080, 0x40A0], dtype=torch.int16)
    publish(model, packed([row("conv", before.shape, changed.view(torch.bfloat16), positions)]), "2", base="1")
    expected = before.clone()
    expected.reshape(-1)[positions] = changed
    assert model.conv.data_ptr() == initial_ptr
    assert torch.equal(model.conv.view(torch.int16), expected[own_rows])

    # A later complete seed writes actual NaN words through the very same native loader.
    expected[4, 0, 0], expected[6, 0, 0] = 0x7FC3, 0x7FC4
    publish(model, packed([row("conv", before.shape, expected.view(torch.bfloat16))]), "3")
    assert torch.equal(model.conv.view(torch.int16), expected[own_rows])


class AssignmentModel(torch.nn.Module):
    def __init__(self, operation, *, fail_sparse=False):
        super().__init__()
        self.operation = operation
        self.fail_sparse = fail_sparse
        self.table = torch.nn.Parameter(torch.full((4, 3), -7.0), requires_grad=False)

    def load_weights(self, weights):
        for name, value in weights:
            table = self.get_parameter(name).data
            if self.operation == "copy":
                table[1:3, :].copy_(value)
            elif self.operation == "slice":
                table[1:3, ...] = value
            else:
                table[[3, 1], :] = value
            if self.fail_sparse:
                raise RuntimeError("native assignment loader failed")


@pytest.mark.parametrize("stage_copy", [False, True])
def test_staged_native_loader_propagates_placeholders_to_resident_buffer(stage_copy):
    class StagedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.zeros(3))

        def load_weights(self, weights):
            for _, source in weights:
                staged = torch.zeros_like(source)
                if stage_copy:
                    staged.copy_(source)
                else:
                    staged[:] = source
                self.table[:].copy_(staged)

    model = StagedModel()
    seed = torch.tensor([4.0, 6.0, 8.0])
    install(model, packed([row("table", seed.shape, seed)]))
    install(model, packed([row("table", seed.shape, torch.tensor([9.0]), [1])]))
    assert torch.equal(model.table, torch.tensor([4.0, 9.0, 8.0]))


@pytest.mark.parametrize(("operation", "destination"), [("slice", [1, 2]), ("copy", [1, 2]), ("advanced", [3, 1])])
def test_native_weight_assignment_masks_broadcast_values(operation, destination):
    model = AssignmentModel(operation)
    dense = torch.tensor([2.0, -0.0]).reshape(2, 1)
    publish(model, packed([row("table", dense.shape, dense)]), "1")
    baseline = model.table.detach().view(torch.int32).clone()
    publish(model, packed([row("table", dense.shape, torch.tensor([7.0]), [0])]), "2", base="1")

    expected = baseline.clone()
    expected[destination[0], :].fill_(0x40E00000)
    assert torch.equal(model.table.view(torch.int32), expected)

    real_nan = torch.tensor([0x7FC00013, -(2**31)], dtype=torch.int32).view(torch.float32).reshape(2, 1)
    publish(model, packed([row("table", real_nan.shape, real_nan)]), "3")
    expected[destination[0], :].fill_(0x7FC00013)
    assert torch.equal(model.table.view(torch.int32), expected)


def test_failed_native_assignment_keeps_prior_ack_and_restores_normal_writes():
    model = AssignmentModel("slice")
    before = torch.tensor([2.0, -0.0]).reshape(2, 1)
    publish(model, packed([row("table", before.shape, before)]), "1")
    model.fail_sparse = True
    ((metadata, raw),) = packed([row("table", before.shape, torch.tensor([4.0]), [0])])
    command(
        model,
        dict(op="begin", version="2", base="1", seed=False, staging_budget_bytes=1024, receiver_gpu_budget_bytes=8192),
    )
    status = torch.full((1,), 255, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="native assignment loader failed"):
        command(model, dict(op="consume", version="2", frame=0, metadata=metadata), raw, status)
    assert status.item() == 255 and model._relax_delta_receiver.version == "1"
    assert model._relax_delta_receiver.failed
    assert model.table.view(torch.int32)[2].tolist() == [-(2**31)] * 3

    real_nan_word = 0x7FC00017
    real_nan = torch.tensor([real_nan_word], dtype=torch.int32).view(torch.float32)
    model.table.data[1:2, :] = real_nan
    assert model.table.view(torch.int32)[1].tolist() == [real_nan_word] * 3
    fresh = AssignmentModel("slice")
    full = torch.cat((real_nan, before.reshape(-1)[1:])).reshape(2, 1)
    publish(fresh, packed([row("table", full.shape, full)]), "1")
    assert fresh.table.view(torch.int32)[1].tolist() == [real_nan_word] * 3


@pytest.mark.parametrize("workspace_slack", [-1, 0])
def test_native_receiver_acknowledges_only_admitted_decoded_workspace(workspace_slack):
    original = torch.arange(16, dtype=torch.float32)
    model = NativeCopyModel({"weight": original})
    ((full, full_raw),) = packed([row("weight", (16,), original)])
    seed = dict(version="1", seed=True, staging_budget_bytes=64, receiver_gpu_budget_bytes=1024)
    command(model, dict(op="begin", **seed))
    seed_status = torch.full((1,), 7, dtype=torch.uint8)
    command(model, dict(op="consume", version="1", frame=0, metadata=full), full_raw, seed_status)
    assert seed_status.item() == 0 and model._relax_delta_receiver.version is None
    command(model, dict(op="finalize", version="1", frames=1), status=seed_status)
    assert model._relax_delta_receiver.version == "1"

    ((metadata, raw),) = packed([row("weight", (16,), torch.tensor([21.0]), [3])])
    staging_bytes = 16
    assert raw.nbytes <= staging_bytes
    budget = staging_bytes + delta_loader.workspace_bytes(metadata) + workspace_slack
    control = dict(
        version="2", base="1", seed=False, staging_budget_bytes=staging_bytes, receiver_gpu_budget_bytes=budget
    )
    command(model, dict(op="begin", **control))
    status = torch.full((1,), 91, dtype=torch.uint8)
    consume = dict(op="consume", version="2", frame=0, metadata=metadata)
    if workspace_slack < 0:
        with pytest.raises(ValueError, match="workspace"):
            command(model, consume, raw, status)
        assert model.calls == [["weight"]]
        assert torch.equal(model.weights["weight"], original)
        assert status.item() == 91 and model._relax_delta_receiver.version == "1"
        assert model._relax_delta_receiver.failed
    else:
        command(model, consume, raw, status)
        assert status.item() == 0 and model._relax_delta_receiver.version == "1"
        command(model, dict(op="finalize", version="2", frames=1), status=status)
        assert model._relax_delta_receiver.version == "2"
        expected = original.clone()
        expected[3] = 21.0
        assert model.calls == [["weight"], ["weight"]]
        assert torch.equal(model.weights["weight"], expected)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_oversized_slots_share_fenced_workspace_through_native_vocab_loader(monkeypatch, tp_rank):
    from types import SimpleNamespace

    from relax.backends.sglang.delta_weight_sync.weight_sync_proxy import _StagingArena

    vocab = pytest.importorskip("sglang.srt.layers.vocab_parallel_embedding", exc_type=ImportError)
    monkeypatch.setattr(nan_mask, "CHUNK_BYTES", 32)
    monkeypatch.setattr(codec, "NAN_CHUNK_BYTES", 32)
    native_shard = SimpleNamespace(
        org_vocab_size=8,
        tp_size=2,
        use_presharded_weights=False,
        shard_indices=SimpleNamespace(org_vocab_start_index=4 * tp_rank, org_vocab_end_index=4 * tp_rank + 4),
    )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Parameter(torch.zeros(5, 8, dtype=torch.bfloat16), requires_grad=False)
            self.head = self.embed
            self.embed.output_dim = 0
            self.input_ptrs = []

        def load_weights(self, weights):
            for name, tensor in weights:
                assert tensor.is_contiguous() and tensor.shape == (8, 8)
                self.input_ptrs.append(tensor.data_ptr())
                vocab.VocabParallelEmbedding.weight_loader(native_shard, getattr(self, name), tensor)

    model = Model()
    source = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    publish(model, packed([row("embed", source.shape, source), row("head", source.shape, source)]), "1")
    changes = torch.tensor([-0.0, -6.0], dtype=source.dtype)
    [(directory, raw)] = packed(
        [row("embed", source.shape, changes, [0, 32]), row("head", source.shape, changes, [1, 33])]
    )
    arena = _StagingArena(1024, "cpu")
    occupied = arena.reserve(0, 11).fill_(173)
    payload = arena.reserve(1, raw.numel())
    payload.copy_(raw)
    extended = arena.extend_for_decode(1, codec.arena_decode_bytes(directory["tensors"]))
    workspace_ptr = extended[codec._aligned(raw.numel()) :].data_ptr()
    command(
        model,
        dict(op="begin", version="2", base="1", seed=False, staging_budget_bytes=1024, receiver_gpu_budget_bytes=8192),
    )
    original_apply = delta_loader.apply_flush
    flushes = []

    def audit(target, spec, positions, values):
        flushes.append(spec["encoding"])
        return original_apply(target, spec, positions, values)

    monkeypatch.setattr(delta_loader, "apply_flush", audit)
    status = torch.full((2,), 255, dtype=torch.uint8)
    command(
        model,
        dict(op="consume", version="2", frame=0, metadata=directory, arena_decode=source.nbytes),
        extended,
        status,
    )
    assert status.tolist() == [0, 0] and flushes == ["indices"]
    assert model.input_ptrs[-2:] == [workspace_ptr] * 2
    assert occupied.tolist() == [173] * 11 and torch.equal(payload, raw)
    arena.release(1)
    arena.reserve(2, extended.numel()).zero_()
    final = torch.full((1,), 255, dtype=torch.uint8)
    command(model, dict(op="finalize", version="2", frames=1), status=final)
    assert final.item() == 0 and model._relax_delta_receiver.version == "2"
    publish(model, [], "3", base="2")
    source.reshape(-1)[[0, 32, 1, 33]] = changes.repeat(2)
    assert model.embed is model.head
    assert torch.equal(model.embed[:4].view(torch.int16), source[4 * tp_rank : 4 * tp_rank + 4].view(torch.int16))
    assert not model.embed[4].any()


def test_native_retained_decode_view_invalidates_publication_without_ack(monkeypatch):
    class RetainingModel(NativeCopyModel):
        def load_weights(self, weights):
            super().load_weights(weights)
            if getattr(self, "retain", False):
                self.cache = weights[0][1].narrow(0, 1, 2)

    monkeypatch.setattr(nan_mask, "CHUNK_BYTES", 16)
    monkeypatch.setattr(codec, "NAN_CHUNK_BYTES", 16)
    source = torch.ones(12)
    model = RetainingModel({"table": source})
    publish(model, packed([row("table", source.shape, source)]), "1")
    model.retain = True
    [(metadata, payload)] = packed([row("table", source.shape, torch.tensor([2.0]), [1])])
    envelope = torch.empty(codec._aligned(payload.numel()) + source.nbytes, dtype=torch.uint8)
    envelope[: payload.numel()].copy_(payload)
    command(
        model,
        dict(op="begin", seed=False, version="2", base="1", staging_budget_bytes=1024, receiver_gpu_budget_bytes=8192),
    )
    status = torch.full((1,), 255, dtype=torch.uint8)
    orig_copy = torch.Tensor.copy_
    with pytest.raises(RuntimeError, match="retained leased decode storage"):
        command(
            model,
            dict(op="consume", version="2", frame=0, metadata=metadata, arena_decode=source.nbytes),
            envelope,
            status,
        )
    assert model._relax_delta_receiver.failed and model._relax_delta_receiver.version == "1"
    assert status.item() == 255 and torch.Tensor.copy_ is orig_copy
    with pytest.raises(RuntimeError, match="failed publication"):
        command(model, dict(op="finalize", version="2", frames=1), status=status)


def test_wire_bucket_leaves_decode_space_for_oversized_sparse_slots(monkeypatch):
    monkeypatch.setattr(codec, "NAN_CHUNK_BYTES", 32)
    # The 128-byte table has an 8-byte sparse wire payload. Both 64-byte
    # neighbors fit the wire budget, but would crowd out the decoder together.
    source = torch.ones(16)
    neighbor = codec.encode([row("other", (16,), source)], max_bytes=256)
    table = codec.encode([row("table", (32,), source[:1], [4])], max_bytes=256)
    bucket = codec.WireBucket(256, arena_bytes=240)
    assert bucket.offer(*neighbor) is None and bucket.offer(*table) is None
    directory, raw = bucket.offer(*neighbor)
    assert [entry["name"] for entry in directory["tensors"]] == ["other", "table"]
    assert codec._aligned(raw.numel()) + codec.arena_decode_bytes(directory["tensors"]) <= 240
    assert bucket.finish()[0] == neighbor[0]


def test_unleasable_sparse_group_does_not_crowd_out_either_neighbor(monkeypatch):
    monkeypatch.setattr(codec, "NAN_CHUNK_BYTES", 32)
    value = torch.ones(1)
    small = codec.encode([row("small", (16,), value, [3])], max_bytes=256)
    huge = codec.encode([row("huge", (256,), value, [7])], max_bytes=256)
    bucket = codec.WireBucket(256, arena_bytes=256)
    assert bucket.offer(*small) is None
    assert bucket.offer(*huge)[0] == small[0]
    assert bucket.offer(*small)[0] == huge[0]
    assert bucket.finish()[0] == small[0]


@pytest.mark.parametrize("operation", ["copy", "strided", "advanced", "mask", "separated"])
def test_host_resident_sparse_native_writes_match_word_oracle(monkeypatch, operation):
    from relax.backends.sglang.delta_weight_sync import host_masked_copy as host

    # Drive the CUDA -> CPU branch with CPU-backed words. Only D2H itself is substituted.
    model = torch.nn.Module()
    initial = torch.arange(60, dtype=torch.int16).view(5, 3, 4)
    initial[::2, :, 1] = 0x7FC5
    model.register_buffer("weight", initial.clone().view(torch.bfloat16))
    index = {
        "copy": (slice(1, 4), slice(None), slice(None, None, 2)),
        "strided": (slice(None, None, 2), 1, slice(None)),
        "advanced": ([3, 1], slice(None), slice(1, 4)),
        "mask": (torch.tensor([True, False, True, False, True]), 0, slice(None)),
        "separated": ([4, 0], slice(None), [1, 3]),
    }[operation]
    shape = model.weight[index].shape
    source = torch.full((*shape[:-1], 2), float("nan"), dtype=torch.float32)[..., :1]
    source[(0,) * source.ndim] = -0.0
    source[(-1,) * source.ndim] = -float("inf")
    before = model.weight.detach().clone()
    expected = before.clone()
    expected[index] = torch.where(source.isnan(), before[index], source.to(before.dtype))
    transferred = []

    def download(indices, values):
        assert indices.dtype == torch.int32 and values.dtype == source.dtype
        transferred.append(indices.nbytes + values.nbytes)
        return indices, values

    monkeypatch.setattr(host, "_download", download)
    monkeypatch.setattr(host, "_TILE_ELEMENTS", 3)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t.untyped_storage() == source.untyped_storage()))
    with nan_mask._masked_copy(model):
        if operation == "copy":
            target = model.weight[index]
            assert target.copy_(source, non_blocking=True) is target
        else:
            model.weight[index] = source
    assert torch.equal(model.weight.view(torch.int16), expected.view(torch.int16))
    assert sum(transferred) == 2 * (4 + source.element_size())


def test_host_resident_empty_invalid_and_ambiguous_writes(monkeypatch):
    from relax.backends.sglang.delta_weight_sync import host_masked_copy as host

    monkeypatch.setattr(host, "_download", lambda *_: pytest.fail("unexpected transfer"))
    dst = torch.zeros(4, 3)
    host.copy_present_to_host(dst, torch.full((1, 3), float("nan")))
    host.copy_present_to_host(dst, torch.full((2, 3), float("nan")), index=[2, 0])
    with pytest.raises(RuntimeError, match="non-overlapping"):
        host.copy_present_to_host(dst[:1].expand(3, 3), torch.ones(3, 3))
    with pytest.raises(ValueError, match="unique"):
        host.copy_present_to_host(dst, torch.ones(2, 3), index=[2, -2])
    with pytest.raises(IndexError, match="out of range"):
        host.copy_present_to_host(dst, torch.ones(2, 3), index=[4, 0])
    with pytest.raises(RuntimeError, match="expand"):
        host.copy_present_to_host(dst, torch.ones(5, 3))
    assert torch.count_nonzero(dst) == 0


def test_host_sparse_interleaved_storage_and_float8(monkeypatch):
    from relax.backends.sglang.delta_weight_sync import host_masked_copy as host

    monkeypatch.setattr(host, "_download", lambda positions, values: (positions, values))
    base = torch.full((8,), 0x7D, dtype=torch.uint8).view(torch.float8_e4m3fn)
    interleaved = base.as_strided((2, 3), (3, 2))
    updates = torch.tensor([[float("nan"), -0.0, 1.0], [2.0, float("nan"), -2.0]]).to(base.dtype)
    host.copy_present_to_host(interleaved, updates)
    expected = torch.tensor([0x7D, 0x7D, 0x80, 0x40, 0x38, 0x7D, 0x7D, 0xC0], dtype=torch.uint8)
    assert torch.equal(base.view(torch.uint8), expected)
    with pytest.raises(RuntimeError, match="non-overlapping"):
        host.copy_present_to_host(base.as_strided((2, 3), (2, 1)), updates)


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize(
    ("dtype", "word", "bits"),
    [
        (torch.bfloat16, torch.int16, [0, -32768, 0x3F80, 0x4000, 0x7F81, 1]),
        (torch.float32, torch.int32, [0, -(1 << 31), 0x3F800000, 0x40000000, 0x7F800001, 1]),
    ],
)
def test_compact_positions_keep_native_groups_words_and_duplicate_order(
    dtype, word, bits, tp_rank, small_bitmap_slots
):
    storage = torch.zeros(2 * len(bits), dtype=word)
    storage[::2] = torch.tensor(bits, dtype=word)
    values = storage[::2].view(dtype)
    assert values.stride() == (2,)
    templates = {
        "bitmap": torch.zeros(64, dtype=dtype),
        "thin": torch.zeros(4096, dtype=dtype),
        "duplicate": torch.zeros(64, dtype=dtype),
        "empty": torch.zeros(4, dtype=dtype),
    }
    rows = [
        row("bitmap", (64,), values, [63, 0, 31, 7, 32, 15]),
        row("thin", (4096,), values[:1], [3]),
        row("duplicate", (64,), values[:4], [1, 4, 1, 5]),
        row("empty", (4,), values[:0], []),
    ]
    ordinary = codec.encode(rows, max_bytes=65536)
    compact = codec.encode(rows, max_bytes=65536, compact_positions=True, scratch_budget_bytes=1 << 20)
    assert ordinary[0]["format"] == 2 and compact[0]["format"] == 3
    assert [e["pos_width"] for e in compact[0]["tensors"]] == [0, 4, 4, 4]
    assert len(ordinary[0]["flushes"]) == len(compact[0]["flushes"]) == 1
    old, new = (NativeCopyModel(templates, tp_rank=tp_rank, tp_size=2) for _ in range(2))
    install(old, [ordinary], budget=65536)
    install(new, [compact], budget=65536)
    assert old.calls == new.calls == [list(templates)]
    assert all(
        torch.equal(value.view(torch.uint8), new.state_dict()[name].view(torch.uint8))
        for name, value in old.state_dict().items()
    )


def test_compact_positions_budget_and_default_keep_original_wire(monkeypatch, small_bitmap_slots):
    from relax.distributed.delta_weight_sync import bitmap_codec

    rows = [row("weight", (64,), torch.arange(16, dtype=torch.bfloat16), list(range(16)))]
    monkeypatch.setattr(bitmap_codec, "prepare", lambda *_: pytest.fail("unadmitted sort"))
    for options in (
        {"compact_positions": True, "scratch_budget_bytes": 0},
        {"compact_positions": False, "scratch_budget_bytes": 1 << 20},
    ):
        actual = codec.encode(rows, max_bytes=1024, **options)
        assert actual[0]["format"] == 2
        [(spec, positions, values)] = codec.frame_flushes(*actual)
        assert spec["encoding"] == "indices"
        assert torch.equal(positions.view(torch.int32), torch.arange(16, dtype=torch.int32))
        assert torch.equal(values, torch.arange(16, dtype=torch.bfloat16))


@pytest.mark.parametrize("tail", [False, True])
def test_bitmap_payload_rejected_before_native_store(tail, small_bitmap_slots):
    from relax.distributed.delta_weight_sync.codec import checksum

    metadata, raw = codec.encode(
        [row("weight", (33,), torch.ones(4), [0, 1, 31, 32])],
        max_bytes=1024,
        compact_positions=True,
        scratch_budget_bytes=1 << 20,
    )
    [(spec, positions, values)] = codec.frame_flushes(metadata, raw)
    if tail:
        positions[0] ^= 1
        positions[-1] |= 128  # Preserve popcount while introducing an out-of-shape bit.
    else:
        positions[0] ^= 4
    metadata["flushes"][0]["checksum"] = checksum(positions, values)
    model = NativeCopyModel({"weight": torch.zeros(33)})
    with pytest.raises(ValueError, match="bitmap position count or tail"):
        install(model, [(metadata, raw)])
    assert model.calls == [] and not bool(model.weights["weight"].any())


def test_compact_checksum_reads_each_complete_blob_once(monkeypatch, small_bitmap_slots):
    from relax.distributed.delta_weight_sync.codec import checksum, hash_with_flags

    high = torch.tensor([-1], dtype=torch.int64)
    digest, flags = hash_with_flags(high, torch.tensor([True, False]))
    assert digest == (1 << 64) - 1 and flags == [1, 0]
    empty = torch.empty(0, dtype=torch.uint8)
    assert checksum(empty, high, value_hash=digest) == digest << 1
    native = torch.hash_tensor
    calls = []

    def hashed(tensor):
        calls.append((tensor.dtype, tensor.numel()))
        return native(tensor)

    monkeypatch.setattr(torch, "hash_tensor", hashed)
    frame = codec.encode(
        [row("weight", (64,), torch.arange(8, dtype=torch.bfloat16), list(range(7, -1, -1)))],
        max_bytes=1024,
        compact_positions=True,
        scratch_budget_bytes=1 << 20,
    )
    assert calls == [(torch.bfloat16, 8), (torch.uint8, 8)]
    calls.clear()
    install(NativeCopyModel({"weight": torch.zeros(64, dtype=torch.bfloat16)}), [frame])
    assert calls == [(torch.uint8, 8), (torch.bfloat16, 8)]


def test_compact_and_legacy_frames_coalesce_without_splitting_native_groups(small_bitmap_slots):
    legacy = codec.encode([row("seed", (8,), torch.ones(8))], max_bytes=1024)
    compact = codec.encode(
        [row("weight", (64,), torch.ones(8), list(range(8)))],
        max_bytes=1024,
        compact_positions=True,
        scratch_budget_bytes=1 << 20,
    )
    bucket = codec.WireBucket(1024)
    assert bucket.offer(*legacy) is None and bucket.offer(*compact) is None
    frame = bucket.finish()
    assert frame[0]["format"] == 3 and [g["encoding"] for g in frame[0]["flushes"]] == ["dense", "sparse"]
    model = NativeCopyModel({"seed": torch.zeros(8), "weight": torch.zeros(64)})
    install(model, [frame])
    assert model.calls == [["seed"], ["weight"]]


@pytest.mark.parametrize(
    ("begin_request", "final_request", "expected"), [(False, False, 0), (True, False, 0), (True, True, 2)]
)
def test_bitmap_capability_requires_new_proxy_finalize_request(begin_request, final_request, expected):
    model = NativeCopyModel({"weight": torch.zeros(4, dtype=torch.bfloat16)})
    receiver = delta_loader.DeltaReceiver(model)
    receiver.begin(dict(seed=True, version="1", compact_positions=begin_request))
    receiver.active["schema"] = {"weight": ((4,), "bfloat16")}
    status = torch.full((1,), 255, dtype=torch.uint8)
    receiver.finalize(dict(version="1", frames=0, compact_positions_ack=final_request), status)
    assert status.tolist() == [expected]
    assert receiver.version == "1" and receiver.active is None


@pytest.mark.parametrize("failure", ["missing_slot", "preserve_unacknowledged", "failed_then_success"])
def test_native_full_rejects_uninstalled_or_unacknowledged_slots(failure):
    import hashlib

    model = NativeCopyModel({name: torch.zeros(2, dtype=torch.bfloat16) for name in ("weight", "frozen")})
    receiver = delta_loader.DeltaReceiver(model)
    receiver.begin(dict(seed=True, native_full=True, version="1", base=None))
    names = ["weight"] if failure != "failed_then_success" else ["weight", "frozen"]
    model.load_weights([(name, torch.ones(2, dtype=torch.bfloat16)) for name in names])
    if failure == "failed_then_success":
        receiver.record_native_full("1", names, [(2,)] * len(names), ["bfloat16"] * len(names), False)
    receiver.record_native_full("1", names, [(2,)] * len(names), ["bfloat16"] * len(names), True)
    schema = {name: ((2,), "bfloat16") for name in ("weight", "frozen")}
    sent = {"weight": schema["weight"]} if failure == "preserve_unacknowledged" else schema
    data = json.dumps(dict(version="1", schema=sent, preserve_names=["frozen"] if sent != schema else []))
    receiver.accept_document(
        dict(kind="frame", id=hashlib.sha256(data.encode()).hexdigest(), index=0, count=1, data=data)
    )
    status = torch.full((3,), 255, dtype=torch.uint8)
    with pytest.raises(ValueError, match="Native FULL"):
        receiver.finalize(
            dict(version="1", frames=0, full_required_count=2, full_required_schema=codec.schema_digest(schema)),
            status,
        )
    assert receiver.version is None and not receiver.schema
    assert status.tolist() == [255, 255, 255]


def test_bitmap_coalescing_respects_complete_receiver_workspace():
    volume, count = 1 << 21, 5 << 18
    staging, workspace = 24 << 20, 47 << 20
    seed = torch.ones(volume, dtype=torch.bfloat16)
    indices = torch.arange(count, dtype=torch.int32)
    values = torch.full((count,), -2, dtype=seed.dtype)
    models, frame_counts = [], []
    for compact in (False, True):
        model = NativeCopyModel({name: seed for name in ("a", "b")})
        receiver = delta_loader.DeltaReceiver(model)
        receiver.begin(
            dict(seed=True, version="1", staging_budget_bytes=staging, receiver_gpu_budget_bytes=staging + workspace)
        )
        metadata, raw = codec.encode([row(name, seed.shape, seed) for name in ("a", "b")], max_bytes=staging)
        receiver.consume(dict(version="1", frame=0, metadata=metadata), raw, torch.full((2,), 255, dtype=torch.uint8))
        receiver.finalize(dict(version="1", frames=1), torch.full((1,), 255, dtype=torch.uint8))
        receiver.begin(
            dict(
                seed=False,
                base="1",
                version="2",
                staging_budget_bytes=staging,
                receiver_gpu_budget_bytes=staging + workspace,
            )
        )
        bucket = codec.WireBucket(staging, arena_bytes=staging, workspace_budget_bytes=workspace)
        frames = []
        for name in ("a", "b"):
            frame = codec.encode(
                [(name, (volume,), values.dtype, indices, values)],
                max_bytes=staging,
                compact_positions=compact,
                scratch_budget_bytes=240 << 20,
            )
            assert delta_loader.workspace_bytes(frame[0]) <= workspace
            ready = bucket.offer(*frame)
            if ready is not None:
                frames.append(ready)
        if tail := bucket.finish():
            frames.append(tail)
        for i, (metadata, raw) in enumerate(frames):
            receiver.consume(
                dict(version="2", frame=i, metadata=metadata),
                raw,
                torch.full((len(metadata["tensors"]),), 255, dtype=torch.uint8),
            )
        receiver.finalize(dict(version="2", frames=len(frames)), torch.full((1,), 255, dtype=torch.uint8))
        assert receiver.version == "2"
        frame_counts.append(len(frames))
        models.append(model)
    assert frame_counts == [1, 2]
    assert models[0].calls == models[1].calls == [["a", "b"], ["a"], ["b"]]
    assert all(
        torch.equal(value.view(torch.uint8), models[1].state_dict()[name].view(torch.uint8))
        for name, value in models[0].state_dict().items()
    )


@pytest.fixture
def native_mla_model():
    from types import SimpleNamespace

    from sglang.srt.models.deepseek_common.deepseek_weight_loader import DeepseekV2WeightLoaderMixin

    class MinimalMLA(DeepseekV2WeightLoaderMixin, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(n_routed_experts=0, q_lora_rank=2, num_hidden_layers=1)
            self.num_fused_shared_experts = 0
            self.quant_config = None
            self.pp_group = SimpleNamespace(is_last_rank=True)
            self.model = torch.nn.Module()
            self.model.start_layer, self.model.end_layer = 0, 1
            self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            attn = self.model.layers[0].self_attn = torch.nn.Module()
            attn.fused_qkv_a_proj_with_mqa = torch.nn.Linear(2, 4, bias=False, dtype=torch.bfloat16)

        def load_weights(self, weights):
            self.do_load_weights(weights)

    return MinimalMLA()


def test_atomic_dense_preserves_native_mla_call_boundary(monkeypatch, native_mla_model):
    model = native_mla_model
    prefix = "model.layers.0.self_attn."
    q, kv = prefix + "q_a_proj.weight", prefix + "kv_a_proj_with_mqa.weight"
    old_q = torch.ones((2, 2), dtype=torch.bfloat16)
    unchanged_kv = torch.full_like(old_q, 2)
    model.load_weights([(q, old_q), (kv, unchanged_kv)])
    new_q = torch.tensor([[-0.0, 3], [4, 5]], dtype=torch.bfloat16)
    metadata, raw = codec.encode([row(q, new_q.shape, new_q), row(kv, unchanged_kv.shape, unchanged_kv)], max_bytes=64)
    ((spec, positions, values),) = codec.frame_flushes(metadata, raw)
    spec["atomic"] = True
    monkeypatch.setattr(nan_mask, "CHUNK_BYTES", old_q.nbytes)
    nan_mask.apply_flush(model, spec, positions, values)
    installed = model.model.layers[0].self_attn.fused_qkv_a_proj_with_mqa.weight
    expected = torch.tensor([[-32768, 16448], [16512, 16544], [16384, 16384], [16384, 16384]], dtype=torch.int16)
    assert torch.equal(installed.view(torch.int16), expected)


@pytest.mark.parametrize("workspace_slack", [-1, 0])
def test_atomic_native_mla_seed_and_delta_require_whole_group_workspace(
    monkeypatch, native_mla_model, workspace_slack
):
    model = native_mla_model
    monkeypatch.setattr(nan_mask, "CHUNK_BYTES", 8)
    monkeypatch.setattr(delta_loader, "CHUNK_BYTES", 8)
    prefix = "model.layers.0.self_attn."
    q, kv = prefix + "q_a_proj.weight", prefix + "kv_a_proj_with_mqa.weight"
    before = torch.ones((2, 2), dtype=torch.bfloat16)
    partner = torch.full_like(before, 2)
    seed = codec.encode([row(q, before.shape, before), row(kv, partner.shape, partner)], max_bytes=64, atomic=True)
    publish(model, [seed], "1")
    installed = model.model.layers[0].self_attn.fused_qkv_a_proj_with_mqa.weight
    assert torch.equal(
        installed.view(torch.int16), torch.tensor([[16256] * 2] * 2 + [[16384] * 2] * 2, dtype=torch.int16)
    )
    changed = torch.tensor([[-0.0, 3], [4, 5]], dtype=torch.bfloat16)
    metadata, raw = codec.encode(
        [row(q, changed.shape, changed), row(kv, partner.shape, partner)], max_bytes=64, atomic=True
    )
    # Two 8-byte members require scratch for their full 16-byte fusion, not one half.
    assert delta_loader.workspace_bytes(metadata) == 8 + 4 * 16
    command(
        model,
        dict(
            op="begin",
            version="2",
            base="1",
            seed=False,
            staging_budget_bytes=64,
            receiver_gpu_budget_bytes=64 + 72 + workspace_slack,
        ),
    )
    status = torch.full((2,), 91, dtype=torch.uint8)
    consume = dict(op="consume", version="2", frame=0, metadata=metadata)
    if workspace_slack < 0:
        with pytest.raises(ValueError, match="workspace"):
            command(model, consume, raw, status)
        assert status.tolist() == [91, 91]
        assert model._relax_delta_receiver.failed
        assert torch.equal(installed[:2], before)
        with pytest.raises(RuntimeError, match="failed publication"):
            command(model, dict(op="finalize", version="2", frames=1), status=torch.ones(1, dtype=torch.uint8))
        assert model._relax_delta_receiver.version == "1"
    else:
        command(model, consume, raw, status)
        assert status.tolist() == [0, 0]
        assert model._relax_delta_receiver.version == "1"
        command(model, dict(op="finalize", version="2", frames=1), status=torch.ones(1, dtype=torch.uint8))
        assert model._relax_delta_receiver.version == "2"
        expected = torch.tensor([[-32768, 16448], [16512, 16544], [16384, 16384], [16384, 16384]], dtype=torch.int16)
        assert torch.equal(installed.view(torch.int16), expected)


def test_atomic_flush_survives_coalescing_without_widening_ordinary_dense_calls(monkeypatch):
    values = torch.arange(4, dtype=torch.bfloat16)
    atomic = codec.encode([row(name, values.shape, values) for name in ("a", "b")], max_bytes=64, atomic=True)
    ordinary = codec.encode([row(name, values.shape, values) for name in ("c", "d")], max_bytes=64)
    # The combined frame needs 32 bytes of input allowance plus 64 bytes of native
    # scratch. Each input frame alone fits 80 bytes; the combination must not.
    bounded = codec.WireBucket(64, workspace_budget_bytes=80)
    assert bounded.offer(*ordinary) is None
    emitted = bounded.offer(*atomic)
    assert emitted[0] == ordinary[0]
    assert bounded.finish()[0] == atomic[0]
    with pytest.raises(ValueError, match="workspace"):
        codec.WireBucket(64, workspace_budget_bytes=79).offer(*atomic)

    bucket = codec.WireBucket(64, workspace_budget_bytes=96)
    assert bucket.offer(*ordinary) is None and bucket.offer(*atomic) is None
    frame = bucket.finish()
    assert delta_loader.workspace_bytes(frame[0]) == 96
    monkeypatch.setattr(nan_mask, "CHUNK_BYTES", values.nbytes)
    model = NativeCopyModel({name: values for name in ("a", "b", "c", "d")})
    install(model, [frame], budget=64)
    assert model.calls == [["c"], ["d"], ["a", "b"]]
    assert all(torch.equal(value.view(torch.int16), values.view(torch.int16)) for value in model.weights.values())


def test_atomic_codec_rejects_sparse_mixed_dtype_and_invalid_markers():
    dense = row("a", (2,), torch.ones(2, dtype=torch.bfloat16))
    for bad in (
        row("b", (2,), torch.ones(1, dtype=torch.bfloat16), [0]),
        row("b", (2,), torch.ones(2, dtype=torch.float32)),
        dense,
    ):
        with pytest.raises(ValueError, match="atomic loader group"):
            codec.encode([dense, bad], max_bytes=64, atomic=True)
    for marker in (False, 1, "true"):
        metadata, _ = codec.encode([dense], max_bytes=64)
        metadata["flushes"][0]["atomic"] = marker
        with pytest.raises(ValueError, match="flush metadata"):
            codec.validate_directory(metadata, max_bytes=64)
    metadata, _ = codec.encode([row("a", (2,), torch.ones(1, dtype=torch.bfloat16), [0])], max_bytes=64)
    metadata["flushes"][0]["atomic"] = True
    with pytest.raises(ValueError, match="flush metadata"):
        codec.validate_directory(metadata, max_bytes=64)
