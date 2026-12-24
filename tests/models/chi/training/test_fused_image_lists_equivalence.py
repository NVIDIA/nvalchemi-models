# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FusedImageLists``: the CuTe ``list_images`` builder against the torch reference builder (``lattice_neighbors_dense``), on the reference's layout.

The torch reference is a Python loop over the rows; the route replaces it with the kernel, one launch per pack. The consumers (the list attention,
the displacement moments) read the list's slots in order, so the route must hand them the reference's layout, not only the same set of images:

* ``slot order``: the same image in every slot (column and displacement), image enumeration order (column ascending, then the shift);
* ``padding``: unused slots hold distance ``2 r_c``, column 0 and displacement 0; padding atoms have count 0;
* ``counts``: the TRUE count per row, also past the capacity, where the kept images are the first ``C`` in enumeration order;
* ``values``: the displacement bit for bit; the distance within one fp32 ulp (the kernel's square root is the approximate one), ``DIST_TOL``;
* ``width``: exactly the torch builder's: the requested capacity (not a multiple of 32 either), holding the first ``capacity`` slots, with the true counts past it.

Cases: a molecule, a 3 A cell (266 images per row), a cell narrower than the cutoff, a slab, a triclinic cell, a padded pack of six
different samples, 300 atoms (the small-pack route), 1,000 (the large-row route), a batch of two packs, an overflowing capacity and one that is
not a multiple of 32. The refusals (a row window, CPU, fp64, the kernel's shape limits) and a training step on both builders follow.
Nothing is read from the environment.
"""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    Internal,
    device_arch,
    internal_spec,
)
from nvalchemi_models.models.chi._backends.cute.training import fused_image_lists as fil
from nvalchemi_models.models.chi._backends.cute.training.fused_image_lists import (
    FusedImageLists,
    FusedImageListsRefused,
)
from nvalchemi_models.models.chi._backends.cute.training.fused_list_attention import (
    FusedListAttention,
)
from nvalchemi_models.models.chi._geometry import list_images as li
from nvalchemi_models.models.chi._training.routes import prepare_for_training
from tests.models.chi.training.test_fused_list_attention_route import (
    _batch,
    _model,
    _rel,
    _step,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
CUT = 6.0
DIST_TOL = 2e-6  # eV-free: Angstrom; measured <= 4.8e-7 (one fp32 ulp at 6 A) on every case


@pytest.fixture(autouse=True)
def _restore_hook():
    yield
    FusedImageLists.clear()


def _sample(kind: str, n: int, g: torch.Generator):
    """``(pos (n, 3), cell (3, 3), pbc (3,))``, fp32."""
    if kind == "molecule":
        side = (n / 0.05) ** (1 / 3)
        return (
            torch.rand(n, 3, generator=g) * side,
            torch.eye(3) * 100.0,
            torch.zeros(3, dtype=torch.bool),
        )
    if kind == "small":  # a 3 A cell: many images per pair
        return (
            torch.rand(n, 3, generator=g) * 3.0,
            torch.eye(3) * 3.0,
            torch.ones(3, dtype=torch.bool),
        )
    if kind == "narrow":  # one axis narrower than the cutoff
        cell = torch.diag(torch.tensor([5.0, 14.0, 17.0]))
        return torch.rand(n, 3, generator=g) @ cell, cell, torch.ones(3, dtype=torch.bool)
    if kind == "bulk":
        side = (n / 0.08) ** (1 / 3)
        return (
            torch.rand(n, 3, generator=g) * side,
            torch.eye(3) * side,
            torch.ones(3, dtype=torch.bool),
        )
    if kind == "slab":
        cell = torch.diag(torch.tensor([11.0, 11.0, 40.0]))
        pos = torch.rand(n, 3, generator=g) * torch.tensor([11.0, 11.0, 6.0]) + torch.tensor(
            [0.0, 0.0, 17.0]
        )
        return pos, cell, torch.tensor([True, True, False])
    if kind == "triclinic":
        cell = torch.tensor([[9.0, 0, 0], [3.0, 8.5, 0], [-2.0, 2.5, 10.0]])
        return torch.rand(n, 3, generator=g) @ cell, cell, torch.ones(3, dtype=torch.bool)
    raise ValueError(kind)


def _batch_inputs(packs: list[list[tuple[str, int]]], rows: int, seed: int = 1, dev: str = "cuda"):
    """``(pos, cell, inv, pbc, amask, sid)`` with the pack axis first (P, N, ...), per-atom cell / inv / pbc as the model hands them
    (``inv`` from ``linalg.inv``: the transposed strides the route must copy), padding rows with the identity cell and ``sid`` -1."""
    g = torch.Generator().manual_seed(seed)
    P = len(packs)
    pos = torch.zeros(P, rows, 3)
    cell = torch.eye(3).repeat(P, rows, 1, 1)
    pbc = torch.zeros(P, rows, 3)
    amask = torch.zeros(P, rows)
    sid = torch.full((P, rows), -1, dtype=torch.int32)
    for p, spec in enumerate(packs):
        a = 0
        for s, (kind, n) in enumerate(spec):
            ps, cs, bs = _sample(kind, n, g)
            pos[p, a : a + n], cell[p, a : a + n], pbc[p, a : a + n] = ps, cs, bs.float()
            amask[p, a : a + n], sid[p, a : a + n] = 1.0, s
            a += n
    inv = torch.linalg.inv(cell.double()).float()
    return tuple(t.to(dev) for t in (pos, cell, inv, pbc, amask, sid))


MIXED = [
    ("molecule", 20),
    ("small", 8),
    ("slab", 30),
    ("bulk", 40),
    ("narrow", 16),
    ("triclinic", 24),
]
CASES = {
    "molecule": ([[("molecule", 24)]], 128, 128),
    "small_cell": ([[("small", 8)]], 128, 512),
    "narrow": ([[("narrow", 16)]], 128, 512),
    "slab": ([[("slab", 60)]], 128, 256),
    "triclinic": ([[("triclinic", 60)]], 128, 256),
    "mixed_padded": ([MIXED], 160, 512),
    "bulk_300": ([[("bulk", 300)]], 300, 256),
    "bulk_1000": ([[("bulk", 1000)]], 1000, 256),
    "two_packs": ([MIXED, [("small", 8), ("slab", 50), ("bulk", 60)]], 160, 512),
    "overflow_c64": ([[("small", 8)]], 128, 64),
    "capacity_100": ([[("small", 8)]], 128, 100),
}


def _compare(tag: str, inputs, capacity: int):
    """Builds with the reference and the kernel route; asserts the layout and returns the largest distance difference."""
    pos, cell, inv, pbc, amask, sid = inputs
    ref = li.lattice_neighbors_dense(pos, cell, inv, pbc, amask, sid, capacity, CUT)
    got = fil._build("kernel", pos, cell, inv, pbc, amask, sid, capacity, CUT)
    assert got is not None, f"{tag}: the kernel route declined a covered call"
    r_disp, r_dist, r_col, r_cnt = ref
    k_disp, k_dist, k_col, k_cnt = got
    assert (
        k_disp.shape == r_disp.shape and k_dist.shape == r_dist.shape and k_col.shape == r_col.shape
    ), (
        tag,
        tuple(k_disp.shape),
        tuple(r_disp.shape),
    )
    assert (
        k_disp.dtype == r_disp.dtype
        and k_dist.dtype == r_dist.dtype
        and k_col.dtype == r_col.dtype == torch.int32
    )
    assert k_cnt.dtype == r_cnt.dtype and torch.equal(k_cnt, r_cnt), f"{tag}: counts differ"
    live = (amask > 0) & (sid >= 0)
    assert (k_cnt[~live] == 0).all(), f"{tag}: a padding atom has a count"
    n_keep = torch.minimum(r_cnt, torch.full_like(r_cnt, capacity))
    keep = torch.arange(capacity, device=pos.device)[None, None] < n_keep[..., None]
    assert torch.equal(k_col[keep], r_col[keep]), f"{tag}: slot order (columns) differs"
    assert torch.equal(k_disp[keep], r_disp[keep]), f"{tag}: displacements differ"
    d_dist = (k_dist[keep] - r_dist[keep]).abs()
    worst = float(d_dist.max()) if d_dist.numel() else 0.0
    assert worst <= DIST_TOL, f"{tag}: distance differs by {worst:.2e}"
    # every unused slot of both builders: distance 2 r_c, column 0, displacement 0
    unused = ~keep
    for name, (disp, dist, col) in {
        "kernel": (k_disp, k_dist, k_col),
        "reference": (r_disp, r_dist, r_col),
    }.items():
        assert (dist[unused] == 2 * CUT).all(), f"{tag}: {name} unused distance is not 2 r_c"
        assert (col[unused] == 0).all(), f"{tag}: {name} unused column is not 0"
        assert (disp[unused] == 0).all(), f"{tag}: {name} unused displacement is not 0"
    return worst, int(r_cnt.max()), int(n_keep.sum())


@needs_gpu
@pytest.mark.parametrize("name", list(CASES))
def test_kernel_builder_has_the_reference_layout(name):
    packs, rows, capacity = CASES[name]
    worst, max_cnt, kept = _compare(name, _batch_inputs(packs, rows), capacity)
    sm = "".join(map(str, torch.cuda.get_device_capability()))
    print(
        f"IMAGELIST_LAYOUT sm_{sm} {name} rows={rows} C={capacity} max_count={max_cnt} slots_compared={kept} dist_maxabs={worst:.2e}",
        flush=True,
    )


@needs_gpu
def test_the_hook_serves_lattice_neighbors_with_the_same_lists():
    """Through the public entry (the hook ``FusedImageLists.apply`` sets), on the model's own call shape (``lattice_neighbors``)."""
    inputs = _batch_inputs([MIXED], 160)
    pos, cell, inv, pbc, amask, sid = inputs
    want = li.lattice_neighbors(pos, cell, inv, pbc, amask, sid, capacity=512, cutoff=CUT)
    model = _model("H8_HL4", "default", "direct")
    line = FusedImageLists(mode="kernel").apply(model)
    assert "fused image lists: kernel" in line, line
    got = li.lattice_neighbors(pos, cell, inv, pbc, amask, sid, capacity=512, cutoff=CUT)
    assert FusedImageLists.fallbacks() == {}
    assert [t.dtype for t in got] == [t.dtype for t in want]
    assert torch.equal(got[2], want[2]) and torch.equal(got[0], want[0])
    assert float((got[1] - want[1]).abs().max()) <= DIST_TOL
    FusedImageLists.clear()
    assert li.image_list_builder_fn is None


# ------------------------------------------------------------------------------------------------- refusals and fallbacks
@needs_gpu
def test_a_row_window_cpu_and_fp64_calls_keep_the_reference_and_are_counted():
    inputs = _batch_inputs([[("bulk", 60)]], 128)
    pos, cell, inv, pbc, amask, sid = inputs
    model = _model("H8_HL4", "default", "direct")
    FusedImageLists(mode="auto").apply(model)
    li.lattice_neighbors(
        pos, cell, inv, pbc, amask, sid, capacity=128, cutoff=CUT, row_range=(0, 64)
    )
    li.lattice_neighbors(
        *(t.double() if t.is_floating_point() else t for t in inputs), capacity=128, cutoff=CUT
    )
    li.lattice_neighbors(*(t.cpu() for t in inputs), capacity=128, cutoff=CUT)
    reasons = FusedImageLists.fallbacks()
    assert len(reasons) == 3 and all(v == 1 for v in reasons.values()), reasons
    joined = " | ".join(reasons)
    assert "row window" in joined and "float64" in joined and "cpu" in joined, joined
    li.lattice_neighbors(pos, cell, inv, pbc, amask, sid, capacity=128, cutoff=CUT)
    assert sum(FusedImageLists.fallbacks().values()) == 3, (
        "a covered call was counted as a fallback"
    )


@needs_gpu
def test_kernel_mode_refuses_what_it_does_not_serve():
    pos, cell, inv, pbc, amask, sid = _batch_inputs([[("bulk", 60)]], 128)
    with pytest.raises(FusedImageListsRefused, match="row window"):
        fil._build("kernel", pos, cell, inv, pbc, amask, sid, 128, CUT, row_range=(0, 64))
    with pytest.raises(FusedImageListsRefused, match="float64"):
        fil._build(
            "kernel", pos.double(), cell.double(), inv.double(), pbc.double(), amask, sid, 128, CUT
        )
    with pytest.raises(FusedImageListsRefused, match="cpu"):
        fil._build(
            "kernel", pos.cpu(), cell.cpu(), inv.cpu(), pbc.cpu(), amask.cpu(), sid.cpu(), 128, CUT
        )
    cpu_model = _model("H8_HL4", "default", "direct", device="cpu")
    with pytest.raises(FusedImageListsRefused, match="cpu"):
        FusedImageLists(mode="kernel").apply(cpu_model)
    assert "torch reference" in FusedImageLists(mode="auto").apply(cpu_model)
    assert li.image_list_builder_fn is None, "a refused apply set the hook"
    with pytest.raises(ValueError, match="mode"):
        FusedImageLists(mode="always")
    assert issubclass(FusedImageListsRefused, ValueError)


@needs_gpu
def test_the_kernels_shape_limits_are_refused_at_plan_time():
    """``geom_prep``'s native-route test (the planner's gate for the same builder): every limit of the arch's registry row, the sample cap,
    the per-pack row alignment and the tile cap, each with a reason that names it. A shape inside every limit has none."""
    from nvalchemi_models.models.chi._backends.cute.geometry.prep import _S_MAX, native_reason

    dev = torch.device("cuda")
    assert native_reason(dev, 128, 1, 1, 256) is None
    assert "samples" in native_reason(dev, 128, 1, _S_MAX + 1, 256)
    assert "% 4" in native_reason(dev, 2 * 130, 2, 1, 256)
    assert native_reason(dev, 2 * 128, 2, 1, 256) is None
    spec = internal_spec(Internal.GEOM_PREP, device_arch(dev))
    assert spec is not None
    if spec.max_slots is not None:
        assert "slots" in native_reason(dev, 128, 1, 1, spec.max_slots + 32)
        assert native_reason(dev, 128, 1, 1, spec.max_slots) is None
    if spec.max_pack_rows is not None:
        assert "rows per pack" in native_reason(dev, spec.max_pack_rows + 4, 1, 1, 256)
    assert (
        native_reason(dev, 4096 * 128 + 128, 1, 1, 256) is not None
    )  # tiles (or the row limit, whichever the arch states first)


# ------------------------------------------------------------------------------------------------- a training step
BOUND = {
    "loss": 1e-4,
    "forces": 1e-4,
    "grads": 1e-3,
}  # measured on GB300, see the IMAGELIST_STEP lines


@needs_gpu
@pytest.mark.parametrize("head", ["gradient", "direct"])
def test_a_periodic_training_step_is_the_same_on_either_builder(head):
    """The same model and weights, a periodic batch, once with the torch reference builder and once with the route: loss, forces and every parameter's
    gradient agree to the distance rounding (the lists differ by one ulp of ``nbr_dist`` and nothing else), and the kernel's launches are counted."""
    model = _model("H8_HL4", "high_precision", head, crystal=True)
    batch = _batch(pbc=True)
    prepare_for_training(model, [FusedListAttention(mode="kernel")])
    loss0, f0, g0 = _step(model, batch)
    FusedImageLists(mode="kernel").apply(model)
    launches = {"n": 0}
    from nvalchemi_models.models.chi._kernels import _operations as ops

    orig = fil._build_pack

    def counted(*a, **k):
        launches["n"] += 1
        return orig(*a, **k)

    fil._build_pack = counted
    try:
        loss1, f1, g1 = _step(model, batch)
    finally:
        fil._build_pack = orig
    assert ops is not None and launches["n"] > 0, "the image-list kernel did not run"
    assert FusedImageLists.fallbacks() == {}
    gmax = max(float(g.double().norm()) for g in g0.values())
    rels = {n: _rel(g1[n], g0[n], 1e-6 * gmax) for n in g0}
    worst = max(rels, key=rels.get)
    l_rel = abs(loss1 - loss0) / loss0
    f_rel = _rel(f1, f0, 1e-12)
    sm = "".join(map(str, torch.cuda.get_device_capability()))
    print(
        f"IMAGELIST_STEP sm_{sm} {head} loss={l_rel:.2e} forces={f_rel:.2e} grad_max={rels[worst]:.2e} ({worst}) launches={launches['n']}",
        flush=True,
    )
    assert l_rel < BOUND["loss"] and f_rel < BOUND["forces"] and rels[worst] < BOUND["grads"], (
        l_rel,
        f_rel,
        rels[worst],
        worst,
    )
