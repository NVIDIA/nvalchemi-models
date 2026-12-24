# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MD glue folded into ``geom_glue`` (GPU; skipped without CUDA + the CuTe DSL): the torch ops it replaces are the reference, BITWISE."""

from __future__ import annotations

import os

import pytest
import torch

from tests.models.chi._optimized import class_id, optimized


def _glue():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import file_module

    return file_module("geometry_prep/geom_glue.py")


def _bits(t):
    return t.contiguous().view(torch.int32 if t.element_size() == 4 else torch.int64)


def _atoms_inputs(a=200, s=3, h=8, g=3, d=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    dev = torch.device("cuda")
    sid = torch.randint(0, s, (a,), generator=gen, dtype=torch.int32)
    sid[-17:] = -1  # padding rows
    t = int((sid >= 0).sum())
    live = torch.nonzero(sid >= 0).reshape(-1)
    perm = torch.randperm(t, generator=gen)
    f2p = live[perm].to(torch.int64)  # caller row i -> packed row
    p2f = torch.full((a,), -1, dtype=torch.int32)
    p2f[f2p] = torch.arange(t, dtype=torch.int32)
    src = torch.randn(t, 3, generator=gen)
    pos0 = torch.randn(a, 3, generator=gen)  # stale static input (padding rows keep theirs)
    kw = {
        "sid": sid, "dataset_id": torch.randint(0, d, (s,), generator=gen, dtype=torch.int32), "head_tab": torch.rand(d, h, generator=gen),
        "group_tab": torch.rand(d, g, generator=gen),
    }  # fmt: skip
    kw = {k: v.to(dev) for k, v in kw.items()}
    return kw, src.to(dev), f2p.to(dev), p2f.to(dev), pos0.to(dev), a, h, g


def _run_atoms(G, kw, pos, a, h, g, **extra):
    dev = torch.device("cuda")
    outs = {
        "amask": torch.empty(a, dtype=torch.bool, device=dev), "am32": torch.empty(a, dtype=torch.int32, device=dev),
        "sid32": torch.empty(a, dtype=torch.int32, device=dev), "sid64": torch.empty(a, dtype=torch.int64, device=dev),
        "pos_out": torch.empty(a, 3, device=dev), "hm": torch.empty(a, h, device=dev), "hm_masked": torch.empty(a, h, device=dev),
        "gm": torch.empty(a, g, device=dev), "dl32": torch.empty(a, dtype=torch.int32, device=dev),
        "flag": torch.ones(4, dtype=torch.int32, device=dev),
    }  # fmt: skip
    G.atoms(kw["sid"], kw["dataset_id"], pos, kw["head_tab"], kw["group_tab"], outs["amask"], outs["am32"], outs["sid32"], outs["sid64"],
            outs["pos_out"], outs["hm"], outs["hm_masked"], outs["gm"], outs["dl32"], outs["flag"], h, **extra)  # fmt: skip
    torch.cuda.synchronize()
    return outs


def test_atoms_src_gather_is_bitwise_the_torch_scatter():
    G = _glue()
    kw, src, f2p, p2f, pos0, a, h, g = _atoms_inputs()
    ref_pos = pos0.clone()
    ref_pos[f2p] = (
        src  # the wrapper's scatter into the packed batch, then the runtime's copy into the static input
    )
    ref = _run_atoms(G, kw, ref_pos.clone(), a, h, g)
    pos = pos0.clone()
    got = _run_atoms(G, kw, pos, a, h, g, src_pos=src, src_map=p2f)
    assert torch.equal(_bits(pos), _bits(ref_pos)), "the static input"
    for k in ref:
        assert torch.equal(ref[k].view(torch.uint8), got[k].view(torch.uint8)), k


def test_overflow_ors_into_the_accumulator():
    G = _glue()
    dev = torch.device("cuda")
    a, s, cap = 300, 70, 40
    sid = torch.randint(0, s, (a,), device=dev, dtype=torch.int32)
    cnt = torch.randint(0, 60, (a,), device=dev, dtype=torch.int32)
    words = torch.zeros(3, dtype=torch.int32, device=dev)
    acc = torch.tensor(
        [1 << 7, 0, 0, 5], dtype=torch.int32, device=dev
    )  # earlier bits + a spare word
    ref = torch.zeros(3, dtype=torch.int32, device=dev)
    G.overflow(cnt, sid, ref, cap, s)
    G.overflow(cnt, sid, words, cap, s, acc=acc)
    torch.cuda.synchronize()
    assert torch.equal(words, ref)
    exp = torch.tensor([1 << 7, 0, 0, 5], dtype=torch.int32, device=dev)
    exp[:3] |= ref
    assert torch.equal(acc, exp)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_finish_is_bitwise_the_torch_gathers(slot_dtype):
    G = _glue()
    dev = torch.device("cuda")
    p, n, t, s, k = 2, 128, 190, 5, 3
    forces = torch.randn(p, n, 3, device=dev)
    forces.view(-1)[7] = -0.0
    f2p = torch.randperm(p * n, device=dev)[:t]
    energy = torch.randn(s, k, dtype=torch.float64, device=dev) * 1e4
    slot = torch.randint(0, k, (s,), device=dev, dtype=slot_dtype)
    f_out = torch.empty(t, 3, device=dev)
    e_out = torch.empty(s - 1, dtype=torch.float64, device=dev)  # B < S: the leading samples only
    G.finish(forces, f2p, f_out, energy, slot, e_out)
    torch.cuda.synchronize()
    assert torch.equal(_bits(f_out), _bits(forces.reshape(-1, 3)[f2p]))
    assert torch.equal(
        _bits(e_out), _bits(energy[torch.arange(s, device=dev), slot.long()][: s - 1])
    )


@pytest.mark.parametrize("sid_dtype", [torch.int32, torch.int64])
def test_finish_overflow_guard_poisons_only_the_flagged_samples(sid_dtype):
    """A sample whose bit is set in the overflow words: NaN energy and NaN forces on its rows; everything else bitwise the plain gathers
    (word 0 bit 31, word 1 bit 0 and a sample past the last word are the edges)."""
    G = _glue()
    dev = torch.device("cuda")
    p, n, s, k = 2, 128, 40, 3  # 40 samples -> 2 overflow words
    t = p * n - 20
    sid = torch.arange(p * n, device=dev).remainder(s).to(sid_dtype)  # packed row -> sample
    forces = torch.randn(p, n, 3, device=dev)
    f2p = torch.randperm(p * n, device=dev)[:t]
    energy = torch.randn(s, k, dtype=torch.float64, device=dev) * 1e4
    slot = torch.randint(0, k, (s,), device=dev, dtype=torch.int32)
    bad = {3, 31, 32, 39}
    words = torch.zeros(2, dtype=torch.int32, device=dev)
    for b in bad:
        words[b >> 5] |= torch.tensor(
            1 << (b & 31) if (b & 31) < 31 else -(2**31), dtype=torch.int32, device=dev
        )
    f_out, e_out = torch.empty(t, 3, device=dev), torch.empty(s, dtype=torch.float64, device=dev)
    G.finish(forces, f2p, f_out, energy, slot, e_out, words, sid)
    torch.cuda.synchronize()
    f_ref, e_ref = forces.reshape(-1, 3)[f2p], energy[torch.arange(s, device=dev), slot.long()]
    row_bad = torch.tensor([int(sid[g]) in bad for g in f2p.tolist()], device=dev)
    smp_bad = torch.tensor([i in bad for i in range(s)], device=dev)
    assert row_bad.any() and (~row_bad).any()
    assert torch.isnan(f_out[row_bad]).all() and torch.isnan(e_out[smp_bad]).all()
    assert torch.equal(_bits(f_out[~row_bad]), _bits(f_ref[~row_bad]))
    assert torch.equal(_bits(e_out[~smp_bad]), _bits(e_ref[~smp_bad]))
    # no flagged bit: bitwise the unguarded launch
    G.finish(forces, f2p, f_out, energy, slot, e_out, torch.zeros_like(words), sid)
    torch.cuda.synchronize()
    assert torch.equal(_bits(f_out), _bits(f_ref)) and torch.equal(_bits(e_out), _bits(e_ref))


@pytest.mark.parametrize("sa_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("guard", [False, True])
def test_finish_per_slot_is_bitwise_the_direct_torch_chain(sa_dtype, guard):
    """Direct heads: ``finish`` with ``slot_a`` reads the stacked ``(P, N, K, 3)`` forces at each caller row's owning slot, bitwise the
    torch chain (owning-slot pick of the packed row, then the caller-order gather); the overflow guard as on the gradient path; K = 1 with
    ``slot_a`` = 0 equals the gradient launch on the same forces."""
    G = _glue()
    dev = torch.device("cuda")
    p, n, s, k = 2, 128, 40, 4
    t = p * n - 20
    sid = torch.arange(p * n, device=dev).remainder(s)
    forces = torch.randn(p, n, k, 3, device=dev)
    forces.view(-1)[11] = -0.0
    f2p = torch.randperm(p * n, device=dev)[:t]
    energy = torch.randn(s, k, dtype=torch.float64, device=dev) * 1e4
    slot = torch.randint(0, k, (s,), device=dev, dtype=torch.int32)
    slot_a = slot[sid].to(sa_dtype)
    words, sid_arg, bad = None, None, set()
    if guard:
        bad = {5, 33}
        words = torch.zeros(2, dtype=torch.int32, device=dev)
        for b in bad:
            words[b >> 5] |= torch.tensor(1 << (b & 31), dtype=torch.int32, device=dev)
        sid_arg = sid.to(torch.int32)
    f_out, e_out = torch.empty(t, 3, device=dev), torch.empty(s, dtype=torch.float64, device=dev)
    G.finish(forces, f2p, f_out, energy, slot, e_out, words, sid_arg, slot_a)
    torch.cuda.synchronize()
    rows = torch.arange(p * n, device=dev)
    f_ref = forces.reshape(p * n, k, 3)[rows, slot_a.long()][f2p]
    e_ref = energy[torch.arange(s, device=dev), slot.long()]
    row_bad = torch.tensor([int(sid[g]) in bad for g in f2p.tolist()], device=dev)
    smp_bad = torch.tensor([i in bad for i in range(s)], device=dev)
    if guard:
        assert torch.isnan(f_out[row_bad]).all() and torch.isnan(e_out[smp_bad]).all()
    assert torch.equal(_bits(f_out[~row_bad]), _bits(f_ref[~row_bad]))
    assert torch.equal(_bits(e_out[~smp_bad]), _bits(e_ref[~smp_bad]))
    # K = 1, slot_a = 0: the gradient launch, bitwise
    f1 = forces[:, :, :1].contiguous()
    g_out, g_ref = torch.empty(t, 3, device=dev), torch.empty(t, 3, device=dev)
    e1, e1r = (
        torch.empty(s, dtype=torch.float64, device=dev),
        torch.empty(s, dtype=torch.float64, device=dev),
    )
    G.finish(
        f1, f2p, g_out, energy, slot, e1, slot_a=torch.zeros(p * n, dtype=sa_dtype, device=dev)
    )
    G.finish(f1.reshape(p, n, 3), f2p, g_ref, energy, slot, e1r)
    torch.cuda.synchronize()
    assert torch.equal(_bits(g_out), _bits(g_ref)) and torch.equal(_bits(e1), _bits(e1r))


def _owned_ref(forces, slot_a, mask, energy, slot_s, stress, per_slot):
    """The torch chain of ``OptimizedRuntime._owned`` (the reference)."""
    s = energy.shape[0]
    e = energy[torch.arange(s, device=energy.device), slot_s].double()
    if per_slot:
        p, n = mask.shape[:2]
        pi = torch.arange(p, device=mask.device)[:, None].expand(p, n)
        ni = torch.arange(n, device=mask.device)[None, :].expand(p, n)
        f = forces[pi, ni, slot_a]
    else:
        f = forces
    f = f * mask.unsqueeze(-1) if mask.dim() == 2 else f * mask
    st = (
        None
        if stress is None
        else (
            stress[slot_s, torch.arange(s, device=energy.device)]
            if stress.dim() == 3
            else stress.clone()
        )
    )
    return e, f, st


@pytest.mark.parametrize("per_slot", [True, False])
@pytest.mark.parametrize("with_stress", [True, False])
@pytest.mark.parametrize("sid_dtype", [torch.int32, torch.int64])
def test_owned_is_bitwise_the_torch_chain_and_poisons_the_flagged_samples(
    per_slot, with_stress, sid_dtype
):
    G = _glue()
    dev = torch.device("cuda")
    p, n, s, k = 2, 64, 40, 3
    sid = torch.arange(p * n, device=dev).remainder(s).reshape(p, n)
    live = (
        torch.rand(p, n, device=dev) > 0.2
    )  # padding rows: mask 0.0 (forces * 0.0 -> +-0.0 as in torch)
    sid = torch.where(live, sid, torch.full_like(sid, -1)).to(sid_dtype)
    mask = live.float().unsqueeze(-1)
    forces = torch.randn(p, n, k, 3, device=dev) if per_slot else torch.randn(p, n, 3, device=dev)
    forces.view(-1)[5] = -0.0
    energy = torch.randn(s, k, dtype=torch.float64, device=dev) * 1e4
    slot_s = torch.randint(0, k, (s,), device=dev)
    slot_a = slot_s[sid.long().clamp(min=0)]
    stress = None
    if with_stress:
        stress = torch.randn(k, s, 6, device=dev) if per_slot else torch.randn(s, 6, device=dev)
    e_ref, f_ref, st_ref = _owned_ref(forces, slot_a, mask, energy, slot_s, stress, per_slot)
    e, f, st = G.owned(forces, slot_a, mask, energy, slot_s, stress, None, None, per_slot)
    torch.cuda.synchronize()
    assert torch.equal(_bits(e), _bits(e_ref)) and torch.equal(_bits(f), _bits(f_ref))
    assert (st is None) == (st_ref is None) and (
        st is None or torch.equal(_bits(st), _bits(st_ref))
    )
    # the overflow guard: flagged samples are NaN (energy, stress, their rows' forces), the rest unchanged
    bad = {3, 31, 32, 39}
    words = torch.zeros(2, dtype=torch.int32, device=dev)
    for b in bad:
        words[b >> 5] |= torch.tensor(
            1 << (b & 31) if (b & 31) < 31 else -(2**31), dtype=torch.int32, device=dev
        )
    e, f, st = G.owned(forces, slot_a, mask, energy, slot_s, stress, words, sid, per_slot)
    torch.cuda.synchronize()
    smp = torch.tensor([i in bad for i in range(s)], device=dev)
    row = torch.isin(sid.long(), torch.tensor(sorted(bad), device=dev))
    assert smp.any() and row.any() and (~row).any()
    assert torch.isnan(e[smp]).all() and torch.isnan(f[row]).all()
    assert torch.equal(_bits(e[~smp]), _bits(e_ref[~smp])) and torch.equal(
        _bits(f[~row]), _bits(f_ref[~row])
    )
    if with_stress:
        assert torch.isnan(st[smp]).all() and torch.equal(_bits(st[~smp]), _bits(st_ref[~smp]))


def _voigt_ref(st6):
    from nvalchemi_models.models.chi._serving.packer import voigt_to_matrix

    return voigt_to_matrix(st6)


@pytest.mark.parametrize("per_slot", [True, False])
def test_owned_writes_the_3x3_stress_bitwise_and_poisons_it(per_slot):
    """``owned(..., stress_3x3=True)``: the symmetric (S, 3, 3) the model returns, from the same launch:
    bitwise ``voigt_to_matrix`` of the (S, 6) path, the overflow guard's NaN on the flagged samples' 9 entries."""
    G = _glue()
    dev = torch.device("cuda")
    p, n, s, k = 2, 64, 40, 3
    sid = torch.arange(p * n, device=dev).remainder(s).reshape(p, n)
    mask = torch.ones(p, n, 1, device=dev)
    forces = torch.randn(p, n, k, 3, device=dev) if per_slot else torch.randn(p, n, 3, device=dev)
    energy = torch.randn(s, k, dtype=torch.float64, device=dev)
    slot_s = torch.randint(0, k, (s,), device=dev)
    slot_a = slot_s[sid]
    stress = torch.randn(k, s, 6, device=dev) if per_slot else torch.randn(s, 6, device=dev)
    stress.view(-1)[7] = -0.0
    _, _, st6 = G.owned(forces, slot_a, mask, energy, slot_s, stress, None, None, per_slot)
    _, _, st9 = G.owned(
        forces, slot_a, mask, energy, slot_s, stress, None, None, per_slot, stress_3x3=True
    )
    torch.cuda.synchronize()
    assert st9.shape == (s, 3, 3) and torch.equal(_bits(st9), _bits(_voigt_ref(st6)))
    words = torch.zeros(2, dtype=torch.int32, device=dev)
    words[0] = 1 << 3
    _, _, st9 = G.owned(
        forces, slot_a, mask, energy, slot_s, stress, words, sid, per_slot, stress_3x3=True
    )
    torch.cuda.synchronize()
    assert torch.isnan(st9[3]).all() and torch.equal(_bits(st9[4:]), _bits(_voigt_ref(st6)[4:]))


@pytest.mark.parametrize("s", [1, 3, 300])
def test_stress_3x3_is_bitwise_voigt_to_matrix(s):
    G = _glue()
    st6 = torch.randn(s, 6, device="cuda")
    st6.view(-1)[0] = -0.0
    out = G.stress_3x3(st6)
    torch.cuda.synchronize()
    assert out.shape == (s, 3, 3) and torch.equal(_bits(out), _bits(_voigt_ref(st6)))


EXPORTS = {
    "gradient": os.environ.get("CHI_TEST_CHECKPOINT"),
    "direct": os.environ.get("CHI_TEST_DIRECT_EXPORT"),
}
_CLASSES = {"high_precision": True, "default": False}  # the route key -> high_precision


def _chi_model(path: str, cls: str, preset: str | None = None):
    """The native checkpoint at ``path`` as a CUDA ``ChiModel`` on precision class ``cls`` (``high_precision`` / ``default``), serving ``preset``."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi.checkpoint import ChiServing

    src = ChiModel.from_checkpoint(path, device="cuda")
    model = ChiModel(src.config, serving=ChiServing(high_precision=_CLASSES[cls]), device="cuda")
    model.load_state_dict(src.state_dict())
    del src
    if preset is not None:
        model.select_preset(preset)
    return model


def _inputs(positions, atomic_numbers, cell, pbc):
    """One system as the prepared ``ChiModel`` mapping on CUDA (neutral, closed shell)."""
    n = int(positions.shape[0])
    inputs = {
        "atomic_numbers": atomic_numbers.to(torch.int32), "positions": positions.float(),
        "batch_idx": torch.zeros(n, dtype=torch.int32), "batch_ptr": torch.tensor([0, n], dtype=torch.int32),
        "cell": cell.float().reshape(1, 3, 3), "pbc": pbc.reshape(1, 3), "charge": torch.zeros(1, dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
    }  # fmt: skip
    return {k: v.cuda() for k, v in inputs.items()}


@pytest.mark.parametrize("kind", ["gradient", "direct"])
@pytest.mark.parametrize("cls", ["high_precision", "default"], ids=class_id)
def test_wrapper_fold_is_bitwise_the_torch_glue(cls, kind, monkeypatch):
    _glue()
    EXPORT = EXPORTS[kind]
    if not EXPORT or not os.path.exists(EXPORT):
        pytest.skip(
            f"{'CHI_TEST_CHECKPOINT' if kind == 'gradient' else 'CHI_TEST_DIRECT_EXPORT'} (a {kind} native checkpoint) needed"
        )

    def batch():
        g = torch.Generator().manual_seed(3)
        n = 48
        return _inputs(
            torch.rand(n, 3, generator=g) * 9.0, torch.tensor([8, 1, 1] * (n // 3)), torch.zeros(3, 3),
            torch.zeros(3, dtype=torch.bool),
        )  # fmt: skip

    from nvalchemi_models.models.chi._backends.cute import packer as packer_mod

    res = {}
    for fold in ("1", "0", "0b"):
        monkeypatch.setattr(packer_mod, "MD_FOLD", fold[0] == "1")
        w, snap = optimized(_chi_model(EXPORT, cls, "omol_main_group"))
        b = batch()
        outs = []
        for step in range(3):  # plan, capture, replay
            b["positions"].add_(0.001 * (step + 1))
            o = w(b)
            torch.cuda.synchronize()
            rt = snap.runtime
            outs.append((o["energy"].clone(), o["forces"].clone()))
            if (
                fold == "1"
            ):  # the glue itself, bitwise, on THIS call's step outputs (the model step is not bitwise run to run)
                bk = next(reversed(rt._buckets.values()))
                f2p = snap._cache["md"]["f2p"]
                assert torch.equal(
                    _bits(bk.inputs.pos.reshape(-1, 3)[f2p]), _bits(b["positions"])
                ), "static positions"
                po = bk.captured.outputs if bk.captured is not None else None
                if po is not None:
                    if (
                        kind == "direct"
                    ):  # the stacked (P, N, K, 3) forces at each packed row's owning slot, then the caller order
                        pf = po.forces.reshape(bk.slot_a.numel(), -1, 3)
                        f_ref = pf[torch.arange(pf.shape[0], device="cuda"), bk.slot_a.long()][f2p]
                    else:
                        f_ref = po.forces.reshape(-1, 3)[f2p]
                    assert torch.equal(_bits(o["forces"]), _bits(f_ref)), "forces gather"
                    e_ref = po.energy[
                        torch.arange(po.energy.shape[0], device="cuda"), bk.slot_s.long()
                    ][:1].reshape(1, 1)
                    assert torch.equal(_bits(o["energy"]), _bits(e_ref)), "energy pick"
        res[fold] = outs
        del w, snap
    # fold vs torch glue within the step's OWN run-to-run floor (two torch-glue runs; fp32 atomics / bf16 in the step, not in the glue)
    for (e1, f1), (e0, f0), (eb, fb) in zip(res["1"], res["0"], res["0b"], strict=True):
        fl_e, fl_f = (e0 - eb).abs().max().item(), (f0 - fb).abs().max().item()
        # the glue itself is asserted bitwise above (on the same step's outputs); this leg only checks the two runs are the same physics. The default class
        # (bf16 step) is not run-to-run reproducible at 1e-7 on every device (two torch-glue runs can agree to 1e-7 and a third differ by ~3e-3 of |F|):
        # its floor is a fraction of the force scale, not the two-run difference alone.
        default_f = 5e-3 * max(1.0, f0.abs().max().item()) if cls == "default" else 0.0
        default_e = 1e-5 * max(1.0, e0.abs().max().item()) if cls == "default" else 0.0
        assert (e1 - e0).abs().max().item() <= 4 * fl_e + 1e-9 * max(
            1.0, e0.abs().max().item()
        ) + default_e
        assert (f1 - f0).abs().max().item() <= 4 * fl_f + 1e-6 * max(
            1.0, f0.abs().max().item()
        ) + default_f


def _cellg():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import file_module

    return file_module("cell_geometry/cell_geometry.py")


def _wrapper_cell(src, pbc, mode):
    """What ``InputPacker._pack`` writes per call into the packed cell: the copy (mode 1) or ``addcmul(fill, cell, mask)`` (mode 2)."""
    if mode == 1:
        return src.clone()
    mask = pbc.to(torch.float32).unsqueeze(-1)
    fill = torch.eye(3, dtype=torch.float32, device=src.device) * 300.0 * (1.0 - mask)
    return torch.addcmul(fill, src, mask)


@pytest.mark.parametrize(
    "s", [5, 600]
)  # the shared-table kernel and the many-sample path (S > S_MAX)
@pytest.mark.parametrize("mode", [1, 2])
def test_cell_geometry_src_cell_fold_is_bitwise_the_wrapper_refresh(s, mode):
    """The MD cell fold: ``cell_geometry.run(..., src_cell=, src_mode=)`` reads the caller's cell, regularises it as
    the release packer's per-call copy / ``addcmul`` does, writes it into the static ``cell`` (rows < B; padding samples untouched) and
    gives every output BITWISE the unfolded launch on the wrapper-refreshed cell. Includes negative zeros, a singular cell and mixed pbc."""
    G = _cellg()
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(s + mode)
    b = s - 2  # two padding samples
    src = (torch.eye(3) * 6.0 + 0.7 * torch.rand(b, 3, 3, generator=g)).to(dev)
    src[0, 0, 1] = -0.0
    src[1, 2, 0] = -0.0
    src[2] = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0]]
    )  # singular -> the identity sentinel
    pbc = (
        torch.ones(s, 3, dtype=torch.bool, device=dev)
        if mode == 1
        else (torch.rand(s, 3, generator=g) > 0.4).to(dev)
    )
    pbc[b:] = False
    base = torch.eye(3, device=dev).repeat(
        s, 1, 1
    )  # the packed cell (padding samples: the repack's identity)
    a = 64 * s
    sid = torch.randint(-1, s, (a,), generator=g).to(dev)

    def outs():
        return (torch.empty(s, 9, device=dev), torch.empty(s, 3, dtype=torch.uint8, device=dev),
                torch.empty(a, 9, device=dev), torch.empty(a, 9, device=dev), torch.empty(a, 3, device=dev))  # fmt: skip

    tab = torch.empty(s * G.ROW, device=dev) if s > G.S_MAX else None
    ref_cell = base.clone()
    ref_cell[:b] = _wrapper_cell(src, pbc[:b], mode)
    o_ref = outs()
    G.run(ref_cell.view(s, 9), pbc.view(torch.uint8), sid, *o_ref, tab=tab)
    got_cell = base.clone()
    got_cell[:b] = 7.0  # stale on purpose: the fold must overwrite rows < B
    o = outs()
    G.run(
        got_cell.view(s, 9),
        pbc.view(torch.uint8),
        sid,
        *o,
        tab=tab,
        src_cell=src.view(b, 9),
        src_mode=mode,
    )
    torch.cuda.synchronize()
    assert torch.equal(_bits(got_cell), _bits(ref_cell)), "static cell written back"
    for x, y in zip(o, o_ref, strict=True):
        assert torch.equal(
            _bits(x) if x.dtype != torch.uint8 else x, _bits(y) if y.dtype != torch.uint8 else y
        )


@pytest.mark.parametrize(
    "pbc_row", [[True, True, True], [True, True, False]], ids=["crystal", "slab"]
)
def test_wrapper_cell_fold_reads_the_callers_cell_in_place(pbc_row):
    """End to end (``CHI_TEST_CHECKPOINT``): an MD-bound ``ChiModel`` on a periodic system whose cell the caller rewrites IN PLACE
    every call (a variable-cell integrator, behind the version counter): from the bound call on the model does no per-call cell refresh,
    the plan's ``cell_geometry`` reads the caller's cell, and the static cell equals ``regularize_cells`` of the caller's cell bitwise after
    every call (plan, capture, replays)."""
    _cellg()
    EXPORT = EXPORTS["gradient"]
    if not EXPORT or not os.path.exists(EXPORT):
        pytest.skip("CHI_TEST_CHECKPOINT (a gradient native checkpoint) needed")
    from nvalchemi_models.models.chi._serving.packer import regularize_cells

    g = torch.Generator().manual_seed(5)
    n = 48
    box = 8.0
    b = _inputs(
        torch.rand(n, 3, generator=g) * box, torch.tensor([8, 1, 1] * (n // 3)),
        torch.eye(3) * box + 0.2 * torch.rand(3, 3, generator=g), torch.tensor(pbc_row),
    )  # fmt: skip
    probe = _chi_model(EXPORT, "high_precision", "omol_main_group")
    probe_exec, probe_snap = optimized(probe)
    facts = probe_snap._ensure_runtime(
        probe_exec._call_model.periodic_route
    ).facts  # the runtime alone: a periodic call on a dense-on preset is refused
    ds = next(
        nm for nm, dead in zip(facts.dataset_names, facts.dense_dead, strict=True) if dead
    )  # periodic: a dense-off dataset
    probe_snap.runtime.release()
    del probe, probe_exec, probe_snap
    w, snap = optimized(_chi_model(EXPORT, "high_precision", ds))
    for step in range(4):
        b["cell"].data.mul_(1.0 + 0.002 * (step + 1))  # in place: no version bump, no repack
        b["positions"].add_(0.001)
        w(b)
        torch.cuda.synchronize()
        rt = snap.runtime
        bk = next(reversed(rt._buckets.values()))
        fold = snap._cache["md"].get("cell_fold")
        assert fold is not None and fold["mode"] == (1 if all(pbc_row) else 2)
        assert bk.inputs.src_cell is fold["src_cell"] and fold["state"]["bound"]
        want, _ = regularize_cells(b["cell"], b["pbc"])
        assert torch.equal(_bits(bk.inputs.cell[:1]), _bits(want)), f"static cell, call {step}"
    rt.release()
