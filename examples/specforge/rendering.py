# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point; use examples.specforge.common.rendering."""

from examples.specforge.common.rendering import DeepSeekV4Encoder as DeepSeekV4Encoder
from examples.specforge.common.rendering import HFJinjaRenderer as HFJinjaRenderer
from examples.specforge.common.rendering import RenderedSample as RenderedSample
from examples.specforge.common.rendering import _check_supervision as _check_supervision
from examples.specforge.common.rendering import _prepare_capture_row as _prepare_capture_row
from examples.specforge.common.rendering import merge_spans as merge_spans
from examples.specforge.common.rendering import project_loss_spans as project_loss_spans
from examples.specforge.common.rendering import tokenize_rendered as tokenize_rendered
