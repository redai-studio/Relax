# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Test mapping collective isolation and state restoration."""

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import MethodType

import pytest
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping

from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter


class _Mapping(ReplicatedMapping):
    def __init__(self) -> None:
        super().__init__("m.weight", "h.weight")
        self.pp_group, self._tp_group, self._etp_group, self.ep_group = [object() for _ in range(4)]

    def gather_from_ep_ranks(self, weights: object, module: object, name: str) -> dict[str, tuple[str, object]]:
        return {name: ("original", weights)}


@pytest.fixture
def converter() -> BridgeConverter:
    return BridgeConverter(Namespace(), [], None)


@pytest.mark.parametrize("method_location", ["inherited", "class", "instance"])
@pytest.mark.parametrize("raise_inside", [False, True])
def test_mapping_collectives_restore_exact_state(
    converter: BridgeConverter, method_location: str, raise_inside: bool
) -> None:
    class Child(_Mapping):
        pass

    def custom(self, weights, module, name):
        return {name: ("custom", weights)}

    if method_location == "class":
        Child.gather_from_ep_ranks = custom
    mapping = Child()
    if method_location == "instance":
        mapping.gather_from_ep_ranks = MethodType(custom, mapping)
    mapping.inner = _Mapping()
    mapping.inner.parent = mapping  # Recursive collection must handle cycles.
    original = vars(mapping).copy()
    inner_original = vars(mapping.inner).copy()
    class_original = dict(vars(Child))
    expected = mapping.gather_from_ep_ranks("weights", None, "key")
    try:
        with converter._disable_mapping_collectives(mapping):
            for item in (mapping, mapping.inner):
                assert (item.pp_group, item._tp_group, item._etp_group, item.ep_group) == (None,) * 4
                assert item.gather_from_ep_ranks("weights", None, "key") == {"key": "weights"}
            if raise_inside:
                raise RuntimeError("conversion failed")
    except RuntimeError as error:
        assert raise_inside and str(error) == "conversion failed"
    assert vars(mapping) == original
    assert vars(mapping.inner) == inner_original
    assert dict(vars(Child)) == class_original
    assert mapping.gather_from_ep_ranks("weights", None, "key") == expected


def test_mapping_collectives_nested_context_preserves_outer_patch(converter: BridgeConverter) -> None:
    mapping = _Mapping()
    original = vars(mapping).copy()
    with converter._disable_mapping_collectives(mapping):
        outer = mapping.gather_from_ep_ranks
        with converter._disable_mapping_collectives(mapping):
            assert mapping.gather_from_ep_ranks(1, None, "key") == {"key": 1}
        assert mapping.gather_from_ep_ranks is outer
        assert mapping.ep_group is None
    assert vars(mapping) == original


def test_mapping_collectives_concurrent_instances_do_not_interfere(converter: BridgeConverter) -> None:
    first, second, untouched = _Mapping(), _Mapping(), _Mapping()
    original_method = _Mapping.gather_from_ep_ranks
    original_states = [vars(mapping).copy() for mapping in (first, second, untouched)]
    entered, release = Event(), Event()

    def convert_first() -> None:
        with converter._disable_mapping_collectives(first):
            entered.set()
            assert release.wait(timeout=5)
            assert first.gather_from_ep_ranks(1, None, "key") == {"key": 1}
            assert first.ep_group is None

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(convert_first)
        try:
            assert entered.wait(timeout=5)
            with converter._disable_mapping_collectives(second):
                assert second.gather_from_ep_ranks(2, None, "key") == {"key": 2}
                assert untouched.gather_from_ep_ranks(3, None, "key") == {"key": ("original", 3)}
            assert second.gather_from_ep_ranks(2, None, "key") == {"key": ("original", 2)}
        finally:
            release.set()
        future.result(timeout=5)
    assert _Mapping.gather_from_ep_ranks is original_method
    for mapping, state in zip((first, second, untouched), original_states):
        assert vars(mapping) == state
