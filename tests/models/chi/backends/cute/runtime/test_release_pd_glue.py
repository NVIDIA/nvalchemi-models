# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense route's runtime glue without per-step torch ops: ``OptimizedRuntime._pd_check_inputs`` refuses (typed, ``periodic_dense_inputs``) packed inputs outside the route's dtype / layout contract instead of casting them every step, and ``OptimizedRuntime._pd_sid`` builds the (N) sample id once per structure, never reusing it for a changed atom mask."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute import runtime as rt_mod
from nvalchemi_models.models.chi._serving.runtime import OptimizedOptions


def _rt():
    return rt_mod.OptimizedRuntime.__new__(
        rt_mod.OptimizedRuntime
    )  # the two helpers read no runtime state


def _args(n=8, **over):
    a = {
        "pos": torch.zeros(n, 3), "cell": torch.eye(3), "pbc": torch.ones(3, dtype=torch.bool),
        "atomic_numbers": torch.ones(n, dtype=torch.int64), "dataset_id": torch.zeros(1, dtype=torch.int64),
    }  # fmt: skip
    a.update(over)
    return tuple(a[k] for k, _ in rt_mod.OptimizedRuntime._PD_INPUTS)


def test_pd_inputs_in_contract_pass():
    _rt()._pd_check_inputs(_args(), {"charge": torch.zeros(1), "spin": torch.ones(1)})
    _rt()._pd_check_inputs(_args(), {"charge": None, "spin": None})


@pytest.mark.parametrize(
    ("over", "kw", "what"),
    [
        ({"pos": torch.zeros(8, 3, dtype=torch.float64)}, {}, "pos torch.float64"),
        ({"pos": torch.zeros(3, 8).t()}, {}, "pos torch.float32 non-contiguous"),
        ({"atomic_numbers": torch.ones(8, dtype=torch.int32)}, {}, "atomic_numbers torch.int32"),
        ({"pbc": torch.ones(3, dtype=torch.uint8)}, {}, "pbc torch.uint8"),
        ({}, {"charge": torch.zeros(1, dtype=torch.float64)}, "charge torch.float64"),
    ],
)
def test_pd_inputs_outside_the_contract_are_the_typed_refusal(over, kw, what):
    with pytest.raises(rt_mod._Refused) as e:
        _rt()._pd_check_inputs(_args(**over), {"charge": None, "spin": None, **kw})
    assert e.value.code == rt_mod.PERIODIC_DENSE_INPUTS and what in str(e.value)


def test_pd_sid_is_cached_per_structure_and_rebuilt_for_a_changed_mask():
    # under one structure key (the wrapper's pack counter); without a key the sid is built per call (test_release_pd_front.py)
    rt = _rt()
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.float32)
    batch = SimpleNamespace(atom_mask=mask)
    s1 = rt._pd_sid(batch, 1)
    assert s1.dtype == torch.int32 and s1.tolist() == [0, 0, 0, -1]
    assert rt._pd_sid(batch, 1) is s1  # same structure: the cached tensor, no new op
    mask[0, 3] = 1.0  # rewritten in place (version counter moves): a new structure
    s2 = rt._pd_sid(batch, 1)
    assert s2 is not s1 and s2.tolist() == [0, 0, 0, 0]
    other = SimpleNamespace(
        atom_mask=torch.tensor([[1, 0, 0, 0]], dtype=torch.float32)
    )  # another storage
    assert rt._pd_sid(other, 1).tolist() == [0, -1, -1, -1]
    assert rt._pd_sid(batch, 1).tolist() == [0, 0, 0, 0]  # back to the first: rebuilt, still right


def _md_rt(**opts):
    rt = _rt()
    rt.options = OptimizedOptions(**opts)
    rt.md_unfused = {}
    return rt


_REF_PLAN = SimpleNamespace(
    embedding_fwd=SimpleNamespace(options={"impl": {"geom_prep": "reference"}})
)
_MD_IO = {
    "src_pos": torch.zeros(4, 3),
    "src_map": torch.zeros(4, dtype=torch.int32),
    "f2p": torch.arange(4),
}


def test_an_unbound_md_io_bucket_is_the_typed_refusal():
    """No per-step torch scatter of the caller's positions: an md_io call whose plan cannot bind them (geometry not
    on the native geom_prep route, or the compile route) is refused at plan time, code ``md_unbound``."""
    inputs = object()
    with pytest.raises(rt_mod._Refused) as e:
        _md_rt()._bind(inputs, _REF_PLAN, SimpleNamespace(), _MD_IO)
    assert e.value.code == rt_mod.MD_UNBOUND == "md_unbound"
    native = SimpleNamespace(
        embedding_fwd=SimpleNamespace(options={"impl": {"geom_prep": "native"}})
    )
    with pytest.raises(rt_mod._Refused) as e:
        _md_rt(compile="default")._bind(inputs, native, SimpleNamespace(), _MD_IO)
    assert e.value.code == rt_mod.MD_UNBOUND
    assert (
        _md_rt()._bind(inputs, _REF_PLAN, SimpleNamespace(), None) is inputs
    )  # a plain call binds nothing, refuses nothing


def test_the_explicit_reference_opt_in_keeps_the_counted_scatter_route():
    rt = _md_rt(allow_reference_stages=True)
    inputs = object()
    assert rt._bind(inputs, _REF_PLAN, SimpleNamespace(), _MD_IO) is inputs
    assert sum(rt.md_unfused.values()) == 1
