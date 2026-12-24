# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dm_fwd bundle's box pre-pass WORKSPACE: ``run`` never allocates, the caller passes ``gbox`` (release: the session arena; training / HF: the cached per-device buffer)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import stage as emb
from tests.models.chi.backends.cute.embedding.test_disp_moments import _system, needs_kernels


@pytest.mark.parametrize(
    ("p", "n", "want"),
    [
        (1, 1023, 0),
        (1, 1024, 8 * (32 + 8) + 4 * 1024),
        (2, 4096, 2 * (8 * (128 + 32) + 4 * 4096)),
        (3, 130, 0),
    ],
)
def test_workspace_formula(p, n, want):
    assert emb.dm_fwd_workspace_floats(p, n) == want


def test_moments_layout_reserves_the_workspace_from_1024_columns_on():
    f = {"rows": 2048, "packs": 1, "n": 2048, "embed_groups": 2, "rbf_count": 128}
    assert emb._moments_layout(True)(f)["mo_gbox"] == emb.dm_fwd_workspace_floats(1, 2048) * 4
    assert "mo_gbox" not in emb._moments_layout(True)({**f, "rows": 512, "n": 512})
    assert "mo_gbox" not in emb._moments_layout(False)(f)  # the reference route has none


def _kernel_call_args(x):
    from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr

    gm = (x["group_mask"] * x["amask"].unsqueeze(-1)).float().contiguous()
    rowptr, cols = build_tile_csr(
        x["pos"], x["amask"], x["sid"], (gm[..., 1] > 0).to(torch.int32), 9.0
    )
    return (x["nbr_disp"].contiguous(), x["nbr_dist"].contiguous(), x["nbr_col"].contiguous(), x["pos"].contiguous(), x["amask"].contiguous(), x["sid"].contiguous(),
            x["centers"].contiguous(), x["width"].contiguous(), x["eparams"], gm, 6.0, 0, 0, rowptr.contiguous(), cols.contiguous())  # fmt: skip


@needs_kernels
def test_bundle_workspace_contract_and_graph_capture_without_allocation():
    from nvalchemi_models.models.chi._kernels._operations import kernel

    x = _system(
        "molecule",
        seed=3,
        packs=[[1024], [1024]],
        n_pad=1024,
        cap=96,
        dtype=torch.float32,
        device="cuda",
    )
    p, n = x["pos"].shape[:2]
    k = kernel("displacement_moments_forward", torch.device("cuda"))
    need = int(k.module.workspace_floats(p, n))
    assert need == emb.dm_fwd_workspace_floats(p, n) > 0
    args = _kernel_call_args(x)
    occ = torch.empty(p, n, 2, 128, device="cuda")
    mom = torch.empty(p, n, 2, 128, 3, device="cuda")
    with pytest.raises(ValueError, match="does not allocate"):
        k.run(
            *args, occ, mom
        )  # box pre-pass needed (P x NR = 2048 > the latency path's 1536 rows), no workspace passed
    gbox = torch.empty(need, device="cuda")
    k.run(*args, occ, mom, gbox)  # eager: compiles
    torch.cuda.synchronize()
    ref = (occ.clone(), mom.clone())
    occ2, mom2 = torch.empty_like(occ), torch.empty_like(mom)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        k.run(*args, occ2, mom2, gbox)  # warm-up on the side stream
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        a0 = torch.cuda.memory_stats()["allocation.all.allocated"]
        k.run(*args, occ2, mom2, gbox)
        a1 = torch.cuda.memory_stats()["allocation.all.allocated"]
    assert a1 == a0, (
        f"displacement_moments_forward allocated {a1 - a0} blocks inside the captured region"
    )
    occ2.zero_()
    mom2.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(occ2, ref[0]) and torch.equal(mom2, ref[1])


@needs_kernels
def test_hf_forward_reuses_one_cached_workspace():
    from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm
    from nvalchemi_models.models.chi._kernels._operations import kernel

    x = _system(
        "molecule", seed=5, packs=[[1024]], n_pad=1024, cap=96, dtype=torch.float32, device="cuda"
    )
    p, n = x["pos"].shape[:2]
    dm._DM_FWD_WS.clear()
    b1 = dm._dm_fwd_gbox(
        kernel("displacement_moments_forward", torch.device("cuda")), torch.device("cuda"), p, n
    )
    b2 = dm._dm_fwd_gbox(
        kernel("displacement_moments_forward", torch.device("cuda")), torch.device("cuda"), p, n
    )
    assert b1 is b2 and b1.numel() == emb.dm_fwd_workspace_floats(p, n)
    assert (
        dm._dm_fwd_gbox(
            kernel("displacement_moments_forward", torch.device("cuda")),
            torch.device("cuda"),
            1,
            512,
        )
        is None
    )  # below the pre-pass threshold: no workspace


def test_route_witness_counts_and_logs_once(caplog):
    """The host-side witness: ``DM_FWD_ROUTE_CALLS[(route, bundle)]`` counts calls, one INFO line per first use of a (route, bundle)."""
    import logging

    from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm

    dm.DM_FWD_ROUTE_CALLS.clear()
    with caplog.at_level(logging.INFO, logger=dm.__name__):
        dm._note_route("kernel", "displacement_moments_forward")
        dm._note_route("kernel", "displacement_moments_forward")
    assert dm.DM_FWD_ROUTE_CALLS == {("kernel", "displacement_moments_forward"): 2}
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("displacement_moments_forward: route=")
    ]
    assert len(lines) == 1 and "route=kernel bundle=displacement_moments_forward" in lines[0]
    dm.DM_FWD_ROUTE_CALLS.clear()
