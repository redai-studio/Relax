# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Temporary SGLang v1.0.0 external model package for Muse-Glimmer 1.5.

REMOVAL NOTE (safe to delete upon SGLang upgrade):
    This entire ``relax/models/muse_glimmer/sglang/`` package and the
    ``--sglang-external-model-package relax.models.muse_glimmer.sglang`` flag
    exist solely to bridge Muse-Glimmer 1.5 gaps in SGLang v1.0.0 without
    patching ``docker/patch/sglang/v1.0.0.patch``. Delete this directory once
    the base image upgrades to an upstream SGLang release that natively ships:

    1. ``use_ij_pos_encoding`` (1.5 ``ij`` bilinear vision pos embeddings) and
       ``video_compression_ratio`` / ``get_video_feature`` video inference.
    2. 16,384-patch ViT temporal-group chunking and precomputed CPU ``max_seqlen``.
    3. Single-pass text ``embed_norm`` before vision scatter (no double RMSNorm
       on vision tokens).
    4. ``_restore_weightless_norms()`` on ``load_weights`` for ``has_weight=False``
       RMSNorm unit scales after ``torch_memory_saver`` resume.
    5. ``MuseGlimmerMultimodalProcessor._expand_input_ids`` wrapper preservation
       and multiprocess-safe video preprocessing.

Usage outside Relax's RL launcher (e.g., standalone ``sglang.launch_server``
or external rollout workers on SGLang v1.0.0):

    PYTHONPATH=/path/to/Relax \
    SGLANG_EXTERNAL_MODEL_PACKAGE=relax.models.muse_glimmer.sglang \
    SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=relax.models.muse_glimmer.sglang \
    python3 -m sglang.launch_server ...

``examples/opensearch_vl/tools/serve_sglang.py`` sets these automatically when
``--model-path`` has ``model_type == "muse_glimmer"``.
"""
