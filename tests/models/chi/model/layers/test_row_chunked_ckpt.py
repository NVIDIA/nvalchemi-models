# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row-chunked layer checkpointing (``row_chunked_ckpt``, lever B of the gradient-force memory work) on CPU, one rank, with the torch reference of the list attention."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention import state as las
from tests.models.chi._kernel_fixtures import chunked_batch as _batch
from tests.models.chi._kernel_fixtures import chunked_model as _model
from tests.models.chi._kernel_fixtures import run_chunked as _run
from tests.models.chi._kernel_fixtures import setup_list_reference as _setup

# chunked-vs-unchunked force tolerances (max |dF| / max |F|) per arithmetic (``_setup``):
# * fp64 (no operand rounding, fp64 key side): exact algorithm, summation order only -- measured <= 1.1e-15;
# * fp32 (no operand rounding, fp32 key side): summation order of the chunk partials -- measured 3.6e-7;
# * prod (fp32 with the kernels' bf16 operand rounding and the bf16 key side, the GPU arithmetic): each chunk's column
# partials of dk / dv come back rounded to bf16 (the kernels WRITE bf16 dk / dv; the contract's window-sum
# tolerance ``0.5 (sum_w ulp(a_w) + ulp(b))``) and an fp32 difference in front of a bf16 operand rounding flips that
# operand by a bf16 ulp now and then; through the random-weight layers that is 0.9-1.2e-3 of max |F| (2 / 3 chunks,
# 1024-1100 atoms, 2-3 ranks), below the bf16 key side's own effect (0.9-2.5e-3 vs an fp32 key side, same systems)
# * fp64_dks: the same exact arithmetic WITHOUT the test override of the key-side dtype (las.keyside_dtype("bf16") stays bf16): the recompute must still
# build an fp64 layer's key side in fp64 (the forward's), else k > 1 differs from the plain checkpoint by ~5e-3
# * high_precision: the high-precision line (kernel_precision six_term: fp32 operands, the class-default operand rounding OFF, key side from las.keyside_dtype("six_term") = fp32)
# on an fp32 model: summation order of the chunk partials only (the same floor as fp32)
TOL = {"fp64": 1e-12, "fp64_dks": 1e-12, "fp32": 1e-5, "hp": 1e-5, "prod": 2e-3}


def _setup_arith(arith: str) -> None:
    """``_setup`` plus ``high_precision`` (six_term class defaults: operand rounding and the key-side dtype follow the model's precision
    class, set on the model by :func:`_model_for`)."""
    if arith != "hp":
        _setup(arith)
        return
    from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

    ref_mod.set_operand_rounding(None)
    las.set_keyside_dtype(None)


def _model_for(n_pad: int, dense_on: bool, arith: str):
    """The chunked model of ``arith``: fp64 for the fp64 arithmetics, on the six_term line for ``hp``."""
    from nvalchemi_models.models.chi._layers.attention.state import set_model_kernel_precision

    model = _model(n_pad, dense_on, arith.startswith("fp64"))
    if arith == "hp":
        set_model_kernel_precision(model, "six_term")
    return model


def test_chunk_ranges():
    from nvalchemi_models.models.chi._layers.row_chunked_ckpt import (
        chunk_ranges,
    )

    for n, k in ((640, 1), (640, 2), (640, 3), (700, 3), (128, 4), (1000, 7), (5, 3)):
        ch = chunk_ranges(n, k)
        assert ch[0][0] == 0 and ch[-1][1] == n and len(ch) <= k
        assert all(a % 128 == 0 for a, _ in ch)
        assert all(b == c for (_, b), (c, _) in zip(ch, ch[1:], strict=False))


# ------------------------------------------------------------------------------------------------- the model
def _layer_check(model, batch) -> None:
    """One decoder layer: the row-chunked backward == plain autograd for (input, list displacements, positions)."""
    import nvalchemi_models.models.chi._network as mm
    from nvalchemi_models.models.chi._layers import row_chunked_ckpt as rc

    cap = {}
    orig = mm.row_chunked_layer

    def spy(layer, h, k, kw):
        cap.setdefault("args", (layer, h, kw))
        return orig(layer, h, k, kw)

    mm.row_chunked_layer = spy
    try:
        _run(model, batch, 2)
    finally:
        mm.row_chunked_layer = orig
    layer, h, kw = cap["args"]
    lf = dict(kw["list_feats"])
    lat = rc._layer_lattice(lf, kw)
    h = h.detach().requires_grad_(True)
    disp = lf["kernel_list"][0].detach().requires_grad_(True)
    pos = lat.pos.detach().requires_grad_(True)
    lf["kernel_list"] = (disp, lf["kernel_list"][1].detach(), lf["kernel_list"][2])
    lat_l = dataclasses.replace(lat, pos=pos)
    kw = dict(kw, list_feats=lf)
    if lf.get("lattice_local") is not None:
        lf["lattice_local"] = lat_l
    else:
        kw["lattice"] = lat_l
    g = torch.randn(h.shape, dtype=h.dtype, generator=torch.Generator().manual_seed(11))
    with torch.enable_grad():
        ref = torch.autograd.grad(layer(h, **kw), [h, disp, pos], g, allow_unused=True)
        for k in (3,):
            got = torch.autograd.grad(
                rc.row_chunked_layer(layer, h, k, kw), [h, disp, pos], g, allow_unused=True
            )
            for name, a, b in zip(("h", "disp", "pos"), ref, got, strict=True):
                if a is None:
                    assert b is None or float(b.abs().max()) == 0.0, (k, name)
                    continue
                err = float((a - b).abs().max()) / max(1e-300, float(a.abs().max()))
                assert err < 1e-12, (k, name, err)


# The smallest systems that still give k = 3 REAL chunks of 128 rows (384 rows); k = (1, 3), and the layer-level check on the fp64 cases.
_MODEL_CASES = [
    (384, "crystal", "fp64"),
    (384, "molecule", "fp64"),
    (384, "crystal", "fp64_dks"),
    (384, "molecule", "fp64_dks"),
]


@pytest.mark.parametrize("n,mode,arith", _MODEL_CASES)
def test_row_chunked_model(n, mode, arith):
    _setup_arith(arith)
    fp64 = arith.startswith("fp64")
    n_pad = -(-n // 128) * 128
    model = _model_for(n_pad, mode == "molecule", arith)
    batch = _batch(n, n_pad, mode, fp64)
    got = {
        k: _run(model, batch, k) for k in (1, 3)
    }  # k = 3: a real multi-chunk split (3 real 128-row chunks)
    e1, f1 = got[1]
    scale = float(f1.abs().max())
    assert scale > 0 and torch.isfinite(f1).all()
    tol = TOL[arith]
    for k in (3,):
        e, f = got[k]
        assert torch.equal(e, e1), (n, mode, k, "energy must be bitwise: the forward is unchunked")
        err = float((f - f1).abs().max()) / scale
        assert err <= tol, (n, mode, arith, k, err)
    # the plain (no checkpoint) forward: the same energy, forces to summation order
    e0, f0 = _run(model, batch, 1, ckpt=False)
    assert torch.equal(e0, e1)
    assert float((f0 - f1).abs().max()) <= tol * scale
    if fp64:
        _layer_check(model, batch)
