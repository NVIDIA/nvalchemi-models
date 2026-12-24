# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense step's gradient save policy (``grad_save``, default ``auto`` on ``PeriodicDenseStep``): the values it takes. The policy's
numerics (``auto`` = ``full`` where it fits, ``recompute`` = ``full`` to the fp32 floor, the typed refusal below the recompute budget) are checked
on CPU by ``test_periodic_dense_step.py::test_recompute_gradient_step_matches_the_full_saved_sets`` and the save-mode tests there, and on the
periodic tiles step by the GPU legs."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd
from tests.models.chi.backends.cute.planning.test_pipeline import SPEC
from tests.models.chi.kernels.periodic_dense.test_periodic_dense_release import (  # noqa: F401 (_exact: autouse fixture)
    _exact,
    _pipeline,
)


def test_grad_save_values():
    pipe = _pipeline(SPEC)
    with pytest.raises(ValueError, match="grad_save"):
        pd.PeriodicDenseStep(pipe, slots=128, route="tiles", grad_save="lean")
    assert pd.PeriodicDenseStep(pipe, slots=128, route="tiles").grad_save == "auto"
