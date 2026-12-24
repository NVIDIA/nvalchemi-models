# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The registry finds the ``chi`` native model type in a fresh process (it imports the family package to load a checkpoint)."""

from __future__ import annotations

import subprocess
import sys


def test_registry_resolves_chi_in_a_fresh_process():
    code = (
        "from nvalchemi_models.registry import _model_type_registration\n"
        "r = _model_type_registration('chi')\n"
        "print(r.model_class.__module__, r.model_class.__name__)\n"
    )
    out = subprocess.run(  # noqa: S603 -- the test's own interpreter and code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["nvalchemi_models.models.chi.model", "ChiModel"], out.stderr
