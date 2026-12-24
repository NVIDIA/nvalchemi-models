# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The release runtime refuses a periodic sample whose dataset has the dense head group on (the HF path does the same in ``data_preprocess``): the dense group is molecular-only, so the model is not a periodic function there."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime


def _rt(hgd, dense_dead):
    return SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(head_group_datasets=hgd)),
        facts=SimpleNamespace(dense_dead=dense_dead),
        _host_datasets=OptimizedRuntime._host_datasets,
    )


def _batch(pbc, ds):
    n = len(ds)
    return SimpleNamespace(
        pbc=torch.tensor(pbc, dtype=torch.bool).reshape(n, 3),
        dataset_id=torch.tensor(ds),
        sample_mask=torch.ones(n, dtype=torch.bool),
        meta=None,
    )


def test_periodic_sample_in_a_dense_dataset_raises():
    rt = _rt(
        {"mol": [0, 1], "xtal": [0]}, dense_dead=(False, True)
    )  # dataset 0 = mol (dense on), 1 = xtal (dense off)
    with pytest.raises(ValueError, match="periodic"):
        OptimizedRuntime._check_dense_not_periodic(rt, _batch([True, True, True], [0]))


def test_molecule_in_a_dense_dataset_and_crystal_in_a_masked_one_pass():
    rt = _rt({"mol": [0, 1], "xtal": [0]}, dense_dead=(False, True))
    OptimizedRuntime._check_dense_not_periodic(
        rt, _batch([False, False, False, True, True, True], [0, 1])
    )


def test_models_without_a_head_group_table_are_not_checked():
    rt = _rt(None, dense_dead=(False,))
    OptimizedRuntime._check_dense_not_periodic(rt, _batch([True, True, True], [0]))


# ---- the exact periodic dense route (``dense_periodic: image_sum``): OptimizedRuntime._periodic_dense_ok
def _rt_pd(mode, dense_dead, arch=(10, 3)):
    rt = SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(head_group_datasets={"mol": [0, 1]}, dense_periodic=mode)
        ),
        facts=SimpleNamespace(dense_dead=dense_dead),
        options=SimpleNamespace(dense_periodic=None),
        pipeline=SimpleNamespace(arch=arch),
        _host_datasets=OptimizedRuntime._host_datasets,
    )
    rt._dense_periodic_mode = lambda: OptimizedRuntime._dense_periodic_mode(rt)
    return rt


def _batch_pd(pbc, ds, packs=1):
    b = _batch(pbc, ds)
    b.pos = torch.zeros(packs, 8, 3)
    b.cell = torch.zeros(len(ds), 3, 3)
    return b


def test_periodic_dense_route_takes_a_periodic_dense_system_under_image_sum():
    from nvalchemi_models.models.chi._backends.cute.runtime import _Refused

    assert OptimizedRuntime._periodic_dense_ok(
        _rt_pd("image_sum", (False,)), _batch_pd([True, True, True], [0])
    )
    # plain: the release refusal stays (the route is never taken)
    assert not OptimizedRuntime._periodic_dense_ok(
        _rt_pd("plain", (False,)), _batch_pd([True, True, True], [0])
    )
    # a crystal dataset (dense dead) or a molecule: the plain release path
    assert not OptimizedRuntime._periodic_dense_ok(
        _rt_pd("image_sum", (True,)), _batch_pd([True, True, True], [0])
    )
    assert not OptimizedRuntime._periodic_dense_ok(
        _rt_pd("image_sum", (False,)), _batch_pd([False, False, False], [0])
    )
    # refused (canonical execution serves): an ungated arch (12.0: no Chi backend), more than one system per call
    with pytest.raises(_Refused, match="not gated"):
        OptimizedRuntime._periodic_dense_ok(
            _rt_pd("image_sum", (False,), arch=(12, 0)), _batch_pd([True, True, True], [0])
        )
    with pytest.raises(_Refused, match="one periodic system per call"):
        OptimizedRuntime._periodic_dense_ok(
            _rt_pd("image_sum", (False,)), _batch_pd([True] * 6, [0, 0])
        )
