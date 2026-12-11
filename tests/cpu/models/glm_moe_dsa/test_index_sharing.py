# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest


def test_glm52_indexer_ownership_and_virtual_stage_boundary(glm_modules):
    module = glm_modules("index_sharing")
    full_layers = (1, 2, *range(3, 79, 4))
    config = SimpleNamespace(
        num_hidden_layers=78,
        index_topk_freq=4,
        index_skip_topk_offset=3,
        indexer_types=["full" if i in full_layers else "shared" for i in range(1, 79)],
    )
    sources = module.index_sources(config)
    assert tuple(i for i, source in enumerate(sources, 1) if i == source) == full_layers
    assert sources[2:6] == (3, 3, 3, 3)
    # A virtual stage must obey the same ownership rule.
    with pytest.raises(ValueError, match="PP/VPP"):
        module.validate_stage(sources, 3, 3)


def test_glm5_legacy_and_explicit_pattern(glm_modules):
    module = glm_modules("index_sharing")
    assert module.index_sources(SimpleNamespace(num_hidden_layers=4)) == (1, 2, 3, 4)
    assert module.index_sources(SimpleNamespace(num_hidden_layers=5, index_topk_pattern="FSSF")) == (1, 1, 1, 4, 5)
    with pytest.raises(ValueError, match="first DSA layer"):
        module.index_sources(SimpleNamespace(num_hidden_layers=2, index_topk_pattern="SF"))
    with pytest.raises(ValueError, match="disagrees"):
        module.index_sources(SimpleNamespace(num_hidden_layers=2, indexer_types=["full", "shared"]))
