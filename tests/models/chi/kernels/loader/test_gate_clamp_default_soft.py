# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The radial-gate clamp is soft only: no config field selects it, every gate bundle compiles the soft knee."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT
from nvalchemi_models.models.chi._settings import ChiSettings, UnknownConfigKeys

ROOT = Path(__file__).resolve().parents[5]
SRC = ROOT / "nvalchemi_models" / "models" / "chi"


def test_the_clamp_mode_is_not_a_config_field():
    assert "attn_radial_gate_clamp_mode" not in ChiSettings(attn_radial_gate=4).to_dict()
    d = ChiSettings().to_dict()
    with pytest.raises(UnknownConfigKeys, match="attn_radial_gate_clamp_mode"):
        ChiSettings.from_dict({**d, "attn_radial_gate_clamp_mode": "soft"})


def test_bundle_knee_is_soft():
    """Every gate bundle file compiles the soft knee (``RAD_CLAMP_SOFT_KNEE = 9.0``): no environment read selects the variant."""
    pat = re.compile(r"^RAD_CLAMP_SOFT_KNEE = \(?\s*([^\s#)]+)", re.MULTILINE)
    seen = 0
    for f in sorted(KERNELS_ROOT.glob("*/list_attention_*/**/*.py")):
        if "double_backward" in f.relative_to(KERNELS_ROOT).parts[1]:
            continue  # the training kernels are not policed here
        text = f.read_text()
        assert "environ" not in text, f
        for m in pat.finditer(text):
            seen += 1
            assert m.group(1) == "9.0", f
    assert seen >= 6  # a floor against a glob that finds nothing
