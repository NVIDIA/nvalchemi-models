# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated-atom table on the release path (optimized execution) and canonical execution agree."""

from __future__ import annotations

import pytest
import torch

E_TAB = {1: -1.25, 8: -7.5}  # synthetic table values (no third-party data in the repo)


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    if torch.cuda.get_device_capability()[0] not in (8, 9, 10):
        return "a release GPU (sm_80 / sm_90 / sm_100) needed"
    return None


@pytest.fixture
def model():  # per test: the kernel switches are process-wide and a load re-stamps them
    why = _skip_reason()
    if why:
        pytest.skip(why)
    import tests.models.chi._v3_builders as vb
    from tests.models.chi._systems import builder_args

    # the small student's widths (sm90 / sm80 optimized execution validates 768 / 1024 / 1280 / 2048 only), two layers
    args = builder_args(
        n_atoms=24,
        mode="molecule",
        grad_force=True,
        dense_heads="auto",
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    args.init_params = True  # random weights, correctness only (the tests' opt-in)
    torch.manual_seed(0)
    m = vb.build_shipped_model(args).to("cuda").eval()
    m.requires_grad_(False)
    refs = {
        "tables": {
            "t": {"source": "test", "energies": {str(z): {"0": e} for z, e in E_TAB.items()}}
        },
        "datasets": {args.dataset_name: "t"},
    }
    # the no-table run and the table run differ only by the config's iso_atom_refs field (one ChiModel per run on these weights)
    return m, refs, args


def _batch(args, sizes_and_z):
    from tests.models.chi._batches import stack_systems
    from tests.models.chi._systems import builder_args, make_system

    items = []
    for i, (n, z) in enumerate(sizes_and_z):
        if z is None:
            items.append(
                make_system(
                    builder_args(
                        **{**vars(args), "n_atoms": n, "seed": i, "n_padded": args.n_padded}
                    ),
                    "cuda",
                )
            )
        else:  # a lone atom: the same builder (every field the batch needs), its element set
            d = make_system(
                builder_args(**{**vars(args), "n_atoms": 1, "seed": i, "n_padded": args.n_padded}),
                "cuda",
            )
            d.atomic_numbers.fill_(int(z))
            items.append(d)
    return stack_systems(items)


def _run(model, batch, bundles, refs):
    """One fresh native model on ``model``'s weights with the isolated-atom table ``refs`` (``None``: no table) on its config (a
    frozen construction field: a replaced config)."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from tests.models.chi._optimized import optimized
    from tests.models.chi._release_fakes import chi_inputs

    native = ChiModel(
        model.config.replace(iso_atom_refs=refs).construction,
        serving=ChiServing(high_precision=True),
        device="cuda",
    )
    native.potential.load_state_dict(model.state_dict(), strict=True)
    native.eval()
    if bundles == "auto":  # the kernel path: the optimized execution of a snapshot
        execution, snap = optimized(native)
        out = execution(chi_inputs(batch))
    else:  # the canonical torch reference run
        out = native(chi_inputs(batch))
    torch.cuda.synchronize()
    e = out["energy"].detach().double().reshape(-1).clone()
    f = out["forces"].detach().double().reshape(-1, 3).clone()
    return e, f, (snap.runtime if bundles == "auto" else native._reference.runtime)


@pytest.mark.parametrize("bundles", ["auto", "reference"])
def test_mixed_batch_lone_atoms_are_the_tables_on_both_paths(model, bundles):
    m, refs, args = model
    spec = [(12, None), (1, 1), (20, None), (1, 8)]
    batch = _batch(args, spec)
    e0, f0, rt0 = _run(m, _batch(args, spec), bundles, None)
    assert rt0.last_iso_atom_hits == ()
    e, f, rt = _run(m, batch, bundles, refs)
    assert rt.last_iso_atom_hits == (1, 3)
    if bundles == "auto":
        assert rt.last_path == "release", (
            rt.last_path
        )  # the model ran on optimized execution (no silent fallback)
    rows = [0, 12, 13, 33, 34]
    for s, (_n, z) in enumerate(spec):
        if z is None:
            # untouched by the table: the no-table run's values to the run-to-run floor (gradient forces accumulate with atomics)
            assert e[s].item() == pytest.approx(e0[s].item(), abs=1e-5), (bundles, s)
            torch.testing.assert_close(
                f[rows[s] : rows[s + 1]], f0[rows[s] : rows[s + 1]], rtol=1e-4, atol=1e-3
            )
        else:
            assert e[s].item() == pytest.approx(E_TAB[z], abs=1e-3)
            assert torch.equal(
                f[rows[s] : rows[s + 1]], torch.zeros(1, 3, dtype=f.dtype, device=f.device)
            )


def test_paths_agree_on_the_lone_atoms_and_an_all_table_batch_runs_no_model(model):
    m, refs, args = model
    spec = [(1, 1), (1, 8)]
    e2, f2, rt2 = _run(m, _batch(args, spec), "auto", refs)
    e1, f1, rt1 = _run(m, _batch(args, spec), "reference", refs)
    assert torch.equal(e2, e1) and torch.equal(f2, f1) and not f2.any()
    assert rt2.last_path == rt1.last_path == "iso_atom_table"
