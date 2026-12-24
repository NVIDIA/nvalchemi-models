# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A structure above the release scope (131,072 rows per call) is a typed refusal naming the limit, for direct and gradient heads:
this release serves no larger single-GPU system (the row-chunked large-system steps are a later addition)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning import contracts
from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

LIMIT = 131_072


def test_release_scope_is_131072_rows():
    assert contracts.MAX_ROWS == LIMIT
    contracts.check_release_envelope(LIMIT)  # the limit itself is served


@pytest.mark.parametrize("rows", [LIMIT + 128, 2 * LIMIT])
def test_rows_above_the_scope_are_a_typed_refusal(rows):
    with pytest.raises(
        BundleUnsupported, match=f"above the release envelope maximum of {LIMIT} rows"
    ) as ei:
        contracts.check_release_envelope(rows)
    assert ei.value.code == "rows_above_max"


def _model(gradient: bool):
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import base_cfg, heads_spec, v3_cfg

    args = builder_args(hidden=256, intermediate=512, layers=1, n_padded=LIMIT + 256)
    settings = ChiSettings(
        **{**base_cfg(), **v3_cfg(args), "heads": heads_spec(grad_force=gradient)}
    )
    return ChiModel(settings.construction, serving=ChiServing(high_precision=True), device="cuda")


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("gradient", [False, True], ids=["direct", "gradient"])
def test_chi_model_refuses_a_structure_above_the_scope(gradient):
    from tests.models.chi._optimized import optimized

    execution, _ = optimized(_model(gradient))  # the kernel path: the optimized execution
    n = LIMIT + 1
    side = 64.0
    g = torch.Generator().manual_seed(0)
    inputs = {
        "atomic_numbers": torch.full((n,), 8, dtype=torch.int32),
        "positions": torch.rand(n, 3, generator=g) * side,
        "batch_idx": torch.zeros(n, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, n], dtype=torch.int32),
        "cell": torch.eye(3).unsqueeze(0) * side,
        "pbc": torch.ones(1, 3, dtype=torch.bool),
    }
    inputs = {k: v.cuda() for k, v in inputs.items()}
    with pytest.raises(Exception) as ei:  # noqa: PT011 -- the typed class is checked below
        execution(inputs)
    assert getattr(ei.value, "code", None) == "rows_above_max", repr(ei.value)
    assert str(LIMIT) in str(ei.value)
