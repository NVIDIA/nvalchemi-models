# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``delta`` travels with every ``fused_list_attention`` call: the kernel route refuses a taper width other than the process one
(``UnsupportedKnob``) instead of ignoring it."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode


def test_kernel_route_refuses_another_taper_width():
    cur = cutoff_mode.attn_cutoff_delta()
    lfa._check_call_knobs(None)  # the process value: fine
    lfa._check_call_knobs(cur)
    with pytest.raises(lfa.UnsupportedKnob, match="attn_cutoff_delta"):
        lfa._check_call_knobs(cur + 0.25)


def test_unsupported_knob_is_a_value_error():
    assert issubclass(lfa.UnsupportedKnob, ValueError)
