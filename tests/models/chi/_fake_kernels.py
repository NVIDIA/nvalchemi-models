# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Torch stand-ins for the installed CuTe kernels' ``run(...)`` entry points (their destination-passing CONTRACTS), so the native route of the embedding wrappers -- arena slices, dtype / alignment handling, per-pack views, the glue ops between kernels -- is exercised on a CPU."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.embedding import torch_stages as ref
from nvalchemi_models.models.chi._backends.cute.geometry import prep as GP
from nvalchemi_models.models.chi._backends.cute.planning import ARCH_SM103A


def _contig(*ts):
    for t in ts:
        assert t.is_contiguous(), f"kernel input must be contiguous: {tuple(t.shape)} {t.stride()}"


def cell_geometry_run(
    cell, pbc, sid, reg_cell, reg_pbc, cell_pa, inv_pa, pbc_pa, tab=None, src_cell=None, src_mode=0
):
    _contig(cell, pbc, sid, reg_cell, reg_pbc, cell_pa, inv_pa, pbc_pa)
    assert cell.dtype == torch.float32 and pbc.dtype == torch.uint8 and sid.dtype == torch.int64
    s = cell.shape[0]
    if (
        src_cell is not None and src_mode
    ):  # the MD cell fold: the caller's cell, regularised as the wrapper did, written back
        b = src_cell.shape[0]
        src = src_cell.view(b, 3, 3)
        if src_mode == 1:
            cell.view(s, 3, 3)[:b] = src
        else:
            mask = pbc[:b].to(torch.float32).unsqueeze(-1)
            fill = torch.eye(3, dtype=torch.float32) * 300.0 * (1.0 - mask)
            cell.view(s, 3, 3)[:b] = torch.addcmul(fill, src, mask)
    rc, rp, cp, ip, pp = ref.cell_geometry_reference(
        cell.view(s, 3, 3), pbc.bool(), sid.view(1, -1)
    )
    reg_cell.copy_(rc.reshape(s, 9))
    reg_pbc.copy_(rp.to(torch.uint8))
    cell_pa.copy_(cp.reshape(-1, 9))
    inv_pa.copy_(ip.reshape(-1, 9))
    pbc_pa.copy_(pp.reshape(-1, 3))


def tile_csr_run(pos, amask, sid, dense_live, cutoff, rowptr, cols, fbox, ibox, bits, tile=128):
    _contig(pos, amask, sid, dense_live, rowptr, cols, fbox, ibox, bits)
    assert amask.dtype == sid.dtype == dense_live.dtype == torch.int32
    rp, cj = ref.tile_csr_reference(pos, amask.bool(), sid.long(), dense_live, cutoff, tile)
    rowptr.copy_(rp)
    cols.copy_(cj)


def list_images_run(
    pos,
    cell,
    inv,
    pbc,
    amask,
    sid,
    cutoff,
    capacity,
    row0,
    n_rows,
    nbr_disp,
    nbr_dist,
    nbr_col,
    cnt,
):
    _contig(pos, cell, inv, pbc, amask, sid, nbr_disp, nbr_dist, nbr_col, cnt)
    assert amask.dtype == sid.dtype == torch.int32 and nbr_col.dtype == cnt.dtype == torch.int32
    assert row0 == 0 and n_rows == pos.shape[0] and nbr_disp.shape[1] == capacity
    d, r, c, k = ref.lattice_neighbors_reference(
        pos[None], cell[None], inv[None], pbc[None], amask[None].float(), sid[None].long(), capacity, cutoff
    )  # fmt: skip
    nbr_disp.copy_(d[0])
    nbr_dist.copy_(r[0])
    nbr_col.copy_(c[0])
    cnt.copy_(k[0])


def segsum_run(keys, perm, grad, out):
    _contig(keys, perm, grad, out)
    assert (
        keys.dtype == torch.int32 and perm.dtype == torch.int64 and grad.shape == (keys.numel(), 3)
    )
    assert bool((keys[1:] >= keys[:-1]).all()), "keys must be sorted"
    s = out.shape[0]
    acc = torch.zeros(s + 1, 3)
    acc.index_add_(0, keys.long().clamp(max=s), grad[perm])
    out.copy_(acc[:s])


def dm_fwd_run(
    disp,
    dist,
    col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    gm,
    rc,
    wg,
    wp,
    rowptr,
    cols,
    occ,
    moment,
):
    _contig(
        disp, dist, col, pos, amask, sid, centers, width, eparams, gm, rowptr, cols, occ, moment
    )
    assert (
        disp.shape[2] % 32 == 0
        and disp.shape[2] <= 1024
        and amask.dtype == sid.dtype == torch.int32
        and col.dtype == torch.int32
    )
    mom, oc = ref.moments_reference(
        disp, dist, pos, amask.bool(), sid.long(), centers, width, eparams, gm, rc
    )
    moment.copy_(mom)
    occ.copy_(oc)


def dm_bwd_run(
    disp,
    dist,
    col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    gm,
    rc,
    wg,
    wp,
    rowptr,
    cols,
    gocc,
    gmom,
    deparams,
    dnd,
    dpos,
):
    _contig(disp, dist, col, pos, amask, sid, gocc, gmom, deparams, dnd, dpos)
    assert wg == 1 and wp == 0 and disp.shape[2] == 1024
    with torch.enable_grad():
        d = disp.detach().clone().requires_grad_(True)
        p = pos.detach().clone().requires_grad_(True)
        mom, oc = ref.moments_reference(
            d, dist, p, amask.bool(), sid.long(), centers, width, eparams, gm, rc
        )
        gd, gp = torch.autograd.grad((mom, oc), (d, p), (gmom, gocc), allow_unused=True)
    dnd.copy_(torch.zeros_like(d) if gd is None else gd)
    dpos.copy_(torch.zeros_like(p) if gp is None else gp)
    deparams.zero_()


def _glue_atoms(
    sid,
    dataset_id,
    pos,
    head_tab,
    group_tab,
    amask,
    am32,
    sid32,
    sid64,
    pos_out,
    hm,
    hm_masked,
    gm,
    dl32,
    flag,
    dense_from,
    charge=None,
    spin=None,
    dsid=None,
    atomf=None,
    z=None,
    zmask=None,
    ds32=None,
    src_pos=None,
    src_map=None,
):
    """``geom_glue.atoms`` on torch (the glue chain it replaces)."""
    m = sid.numel()
    sid = sid.reshape(-1)
    live = sid >= 0
    amask.copy_(live.view_as(amask))
    am32.copy_(live.view_as(am32))
    sid32.copy_(sid.view_as(sid32))
    sid64.copy_(sid.view_as(sid64))
    if (
        src_pos is not None
    ):  # the caller's rows gathered into the static input (and pos_out), padding rows untouched
        rows = src_map.reshape(-1) >= 0
        pos.view(-1, 3)[rows] = src_pos.reshape(-1, 3)[src_map.reshape(-1)[rows].long()]
    pos_out.copy_(pos)
    ok = live & (sid < dataset_id.numel())
    ds = torch.where(
        ok,
        dataset_id.long()[sid.clamp(min=0).clamp(max=max(dataset_id.numel() - 1, 0))],
        torch.zeros_like(sid.long()),
    )
    h = head_tab[ds]
    hm.copy_(h.view_as(hm))
    hm_masked.copy_((h * live.unsqueeze(-1)).view_as(hm_masked))
    g = group_tab[ds] * live.unsqueeze(-1)
    gm.copy_(g.view_as(gm))
    dl = torch.zeros(m, dtype=torch.bool, device=sid.device)
    if dense_from < h.shape[1]:
        dl |= (h[:, dense_from:] > 0).any(-1)
    if g.shape[1] > 1:
        dl |= (g[:, 1:] > 0).any(-1)
    dl32.copy_(dl.view_as(dl32))
    flag.zero_()
    if charge is not None:  # the readout's torch ops, exactly (clamp -> index_select -> * mask)
        sidc = sid.clamp(min=0).long()
        live64 = live.to(torch.int64)
        dsid.copy_(dataset_id.long()[sidc] * live64)
        atomf.view(2, -1)[0].copy_(charge[sidc] * live.to(charge.dtype))
        atomf.view(2, -1)[1].copy_(spin[sidc] * live.to(spin.dtype))
    if z is not None:  # the FUSED_EMBEDDING forward's Z * amask (int64) and int32 dataset ids
        zmask.copy_(z.reshape(-1).long() * live.long())
        ds32.copy_(dataset_id.to(torch.int32))


def _glue_overflow(cnt, sid, words, cap, samples, acc=None):
    """``geom_glue.overflow`` on torch (``words`` was zeroed by ``atoms``)."""
    sid = sid.reshape(-1).long()
    sel = (sid >= 0) & (sid < samples) & (cnt.reshape(-1) > cap)
    w = words.numel()
    flag = torch.zeros(w * 32, dtype=torch.int64, device=words.device)
    flag[sid[sel]] = 1
    val = (flag.view(w, 32) << torch.arange(32, device=words.device)).sum(-1)
    words.copy_(((val + 2**31) % 2**32 - 2**31).to(torch.int32))
    if acc is not None and acc is not words:
        acc[: words.numel()] |= words


def install(monkeypatch) -> None:
    """Make the native route selectable on a CPU and route every kernel call to its stand-in."""
    files = {
        "cell_geometry/cell_geometry.py": cell_geometry_run,
        "tile_csr/tile_csr.py": tile_csr_run,
        "list_column_gradient/list_col_segsum.py": segsum_run,
    }
    glue = SimpleNamespace(atoms=_glue_atoms, overflow=_glue_overflow)
    regs = {
        "list_images": list_images_run,
        "displacement_moments_forward": dm_fwd_run,
        "displacement_moments_backward": dm_bwd_run,
    }
    for mod in (E, GP):
        monkeypatch.setattr(
            mod,
            "file_module",
            lambda rel: glue
            if rel.startswith("geometry_prep")
            else SimpleNamespace(run=files[rel]),
        )
        monkeypatch.setattr(
            mod, "registry_module", lambda name, dev=None: SimpleNamespace(run=regs[name])
        )
    monkeypatch.setattr(E, "native_ok", lambda internal, device: True)
    monkeypatch.setattr(E, "cute_available", lambda: True)
    monkeypatch.setattr(GP, "native_ok", lambda internal, device: True)


# ---------------------------------------------------------------------------------------------------- the fused FUSED_EMBEDDING bundles
def _check_fused_embedding_args(v: dict, f32: tuple[str, ...], i32: tuple[str, ...]) -> None:
    for k, t in v.items():
        if torch.is_tensor(t):
            assert t.is_contiguous(), f"FUSED_EMBEDDING kernel input {k} must be contiguous"
    for k in f32:
        assert v[k].dtype == torch.float32, (k, v[k].dtype)
    for k in i32:
        assert v[k].dtype == torch.int32, (k, v[k].dtype)


def fused_embedding_fwd_run(*args):
    """The ``embedding_forward`` entry's contract (47 positional arguments) computed with the torch references: every output of
    BOTH classes is written (the real kernels pin ``ec = 1``)."""
    from nvalchemi_models.models.chi._backends.cute.embedding import fused as FUSED_EMBEDDING

    v = dict(zip(FUSED_EMBEDDING.FUSED_EMBEDDING_FWD_ARGS, args, strict=True))
    wkeys = [
        k for k in FUSED_EMBEDDING.FUSED_EMBEDDING_FWD_ARGS if k.startswith(("w_", "g_", "b_"))
    ]
    _check_fused_embedding_args(
        v,
        ("nbr_disp", "nbr_dist", "pos", "group_mask", "charge", "spin", "x0", "xn0_hp", "occ", "h_pre", "p2_pre",
         "node_pre", *wkeys, "rbf_centers", "rbf_widths", "env_params"),
        ("amask", "sid", "tile_rowptr", "tile_cols", "dataset_id"),
    )  # fmt: skip
    assert (
        v["Z"].dtype == torch.int64
        and v["xn0_default"].dtype == torch.bfloat16
        and isinstance(v["hp"], int)
    )
    p, n, _c = v["nbr_dist"].shape
    m, d = p * n, v["w_atom"].shape[1]
    assert (
        v["x0"].shape == (m, d) and v["xn0_default"].shape == (m, d) and v["xn0_hp"].shape == (m, d)
    )
    assert not bool(((v["amask"] == 0) & (v["Z"] != 0)).any()), "padding Z must be 0"
    w = {
        "atomic_embedding.weight": v["w_atom"], "atomic_norm.weight": v["g_atom"],
        "disp_basis.moment_linears.0.weight": v["w_mom0"], "disp_basis.occ_linears.0.weight": v["w_occ0"],
        "disp_basis.moment_linears.1.weight": v["w_mom1"], "disp_basis.occ_linears.1.weight": v["w_occ1"],
        "disp_basis.post.0.weight": v["w_post1"], "disp_basis.post.0.bias": v["b_post1"],
        "disp_basis.post.2.weight": v["w_post2"], "disp_norm.weight": v["g_disp"], "node_linear.0.weight": v["w_node"],
        "node_linear_norm.weight": v["g_node"], "charge_embedding.weight": v["w_charge"],
        "charge_embedding.bias": v["b_charge"], "charge_norm.weight": v["g_charge"],
        "spin_embedding.weight": v["w_spin"], "spin_embedding.bias": v["b_spin"], "spin_norm.weight": v["g_spin"],
        "charge_spin_linear.0.weight": v["w_cs"], "charge_spin_norm.weight": v["g_cs"],
        "dataset_embedding.weight": v["w_ds"], "dataset_to_group": torch.arange(v["w_ds"].shape[0]),
    }  # fmt: skip
    am = v["amask"].bool()
    sid = v["sid"].long()
    s = sid.clamp(min=0)
    mom, occ = ref.moments_reference(
        v["nbr_disp"], v["nbr_dist"], v["pos"], am, sid, v["rbf_centers"], v["rbf_widths"], v["env_params"],
        v["group_mask"], float(v["list_cutoff"]),
    )  # fmt: skip
    amf = am.float()
    saved = {"h_pre": v["h_pre"], "p2_pre": v["p2_pre"], "node_pre": v["node_pre"]}
    x0 = ref.embed_nodes(
        w, mom, occ, v["Z"], v["charge"][s] * amf, v["spin"][s] * amf, v["dataset_id"].long()[s] * am.long(), am,
        float(v["eps"]), saved_out=saved,
    )  # fmt: skip
    v["x0"].copy_(x0.reshape(m, d))
    xn = ref.rms_norm(x0, v["g_in0"], float(v["eps"])).reshape(m, d)
    v["xn0_hp"].copy_(xn)
    v["xn0_default"].copy_(xn.to(torch.bfloat16))
    v["occ"].copy_(occ)


def fused_embedding_bwd_run(*args, dpos_col=None):
    """The ``embedding_backward`` entry's contract (38 positional arguments): layer 0's input-norm backward, the readout dgrads,
    the moments' autograd backward, the list's row / column sums and the per-sample strain chain, with torch. ``dpos_col`` = the
    owned-row mode (P = 1, ``nbr_col`` local ids in [0, NC)): ``dpos_col = -colsum``, ``dpos = rowsum + direct``, no finish."""
    from nvalchemi_models.models.chi._backends.cute.embedding import fused as FUSED_EMBEDDING

    v = dict(zip(FUSED_EMBEDDING.FUSED_EMBEDDING_BWD_ARGS, args, strict=True))
    _check_fused_embedding_args(
        v,
        ("dx0", "dxn0", "d_nbr_disp", "dpos_acc", "x0", "occ", "h_pre", "p2_pre", "node_pre", "pos", "cell",
         "group_mask", "nbr_disp", "nbr_dist", "dpos", "virial", "forces", "stress", "w_mom0", "w_occ0", "w_mom1", "w_occ1", "w_post1",
         "w_post2", "g_disp", "w_node", "g_node", "g_in0", "rbf_centers", "rbf_widths", "env_params"),
        ("amask", "sid", "nbr_col", "tile_rowptr", "tile_cols"),
    )  # fmt: skip
    p, n, c = v["nbr_dist"].shape
    m, d = p * n, v["x0"].shape[1]
    s_out = v["virial"].shape[0]
    assert v["cell"].shape == (s_out, 3, 3) and v["dpos"].shape == (p, n, 3)
    eps, rc = float(v["eps"]), float(v["list_cutoff"])
    w = {
        "disp_basis.moment_linears.0.weight": v["w_mom0"], "disp_basis.occ_linears.0.weight": v["w_occ0"],
        "disp_basis.moment_linears.1.weight": v["w_mom1"], "disp_basis.occ_linears.1.weight": v["w_occ1"],
        "disp_basis.post.0.weight": v["w_post1"], "disp_basis.post.2.weight": v["w_post2"],
        "disp_norm.weight": v["g_disp"], "node_linear.0.weight": v["w_node"], "node_linear_norm.weight": v["g_node"],
    }  # fmt: skip
    am = v["amask"].bool()
    x0 = v["x0"].view(p, n, d)
    dx = (
        v["dx0"].view(p, n, d)
        + ref._rms_norm_backward(v["dxn0"].view(p, n, d), x0, v["g_in0"], eps)
    ) * am.unsqueeze(-1)
    saved = {
        "occ": v["occ"], "h_pre": v["h_pre"].view(p, n, -1), "p2_pre": v["p2_pre"].view(p, n, -1),
        "node_pre": v["node_pre"].view(p, n, -1),
    }  # fmt: skip
    d_mom, d_occ = ref.backward_readout(w, dx, saved, am, eps, 2, int(v["rbf_centers"].shape[1]))
    sid = v["sid"].long()
    with torch.enable_grad():
        nd = v["nbr_disp"].detach().clone().requires_grad_(True)
        pos = v["pos"].detach().clone().requires_grad_(True)
        mom, occ = ref.moments_reference(
            nd, v["nbr_dist"], pos, am, sid, v["rbf_centers"], v["rbf_widths"], v["env_params"], v["group_mask"], rc
        )  # fmt: skip
        g_nd, g_pos = torch.autograd.grad((mom, occ), (nd, pos), (d_mom, d_occ), allow_unused=True)
    g_nd = torch.zeros_like(nd) if g_nd is None else g_nd
    g_pos = torch.zeros_like(pos) if g_pos is None else g_pos
    live = (v["nbr_dist"] < 2.0 * rc).unsqueeze(-1)
    g = (v["d_nbr_disp"] + g_nd) * live  # (P, N, C, 3)
    direct = g_pos + v["dpos_acc"]
    if dpos_col is not None:
        dc = torch.zeros(dpos_col.shape[0], 3)
        dc.index_add_(0, v["nbr_col"].long().reshape(-1), g.reshape(m * c, 3))
        dpos_col.copy_(-dc)
        v["dpos"].copy_(g.sum(2) + direct)
    else:
        col = torch.zeros(m, 3)
        keys = (v["nbr_col"].long() + torch.arange(p).view(p, 1, 1) * n).reshape(-1)
        col.index_add_(0, keys, g.reshape(m * c, 3))
        v["dpos"].copy_((g.sum(2) - col.view(p, n, 3) + direct) * am.unsqueeze(-1))
    gi = torch.einsum("pnca,pncb->pnab", v["nbr_disp"], g) + v["pos"].unsqueeze(
        -1
    ) * direct.unsqueeze(-2)
    gi = 0.5 * (gi + gi.transpose(-1, -2)) * am.view(p, n, 1, 1)
    vir = torch.zeros(s_out + 1, 3, 3)
    idx = torch.where(am, sid, torch.full_like(sid, s_out)).reshape(-1)
    vir.index_add_(0, idx, gi.reshape(m, 3, 3))
    v["virial"].copy_(vir[:s_out])
    if dpos_col is not None:  # the caller finishes after the reverse exchange
        return
    # the folded finish: forces = -dpos; stress = Voigt(virial) / |det cell| (xx, yy, zz, yz, xz, xy), exactly 0 for a singular cell
    v["forces"].copy_(-v["dpos"])
    cell = v["cell"].double()
    det = (cell[:, 0] * torch.linalg.cross(cell[:, 1], cell[:, 2])).sum(-1).abs()
    scale = cell.norm(dim=-1).prod(-1).clamp_min(1e-6)
    ok = det / scale >= 1e-6
    v6 = v["virial"].reshape(-1, 9)[:, [0, 4, 8, 5, 2, 1]].double()
    v["stress"].copy_(
        torch.where(
            ok.unsqueeze(1), v6 / det.clamp_min(1e-30).unsqueeze(1), torch.zeros_like(v6)
        ).float()
    )


def install_fused_embedding(monkeypatch) -> None:
    """Make the FUSED_EMBEDDING rows selectable on a CPU (any device, any arch) and route the two bundles to their stand-ins."""
    from nvalchemi_models.models.chi._backends.cute.embedding import fused as FUSED_EMBEDDING

    monkeypatch.setattr(FUSED_EMBEDDING, "native_ok", lambda internal, device: True)
    monkeypatch.setattr(
        FUSED_EMBEDDING, "device_arch", lambda device=None: ARCH_SM103A
    )  # the registry row of the FUSED_EMBEDDING internals decides: Blackwell
    mods = {
        FUSED_EMBEDDING.FWD_BUNDLE: SimpleNamespace(run=fused_embedding_fwd_run),
        FUSED_EMBEDDING.BWD_BUNDLE: SimpleNamespace(run=fused_embedding_bwd_run),
    }
    monkeypatch.setattr(FUSED_EMBEDDING, "bundle_module", lambda name: mods[name])
