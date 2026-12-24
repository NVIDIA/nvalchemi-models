# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side contract checks for the v3 CuTe DSL disp-moment kernel bundles (dm_fwd / dm_bwd / dm_dbl_bwd: dm_fwd, dm_bwd, dm_dbl_bwd)."""

from __future__ import annotations

import torch

__all__ = [
    "ContractError",
    "set_value_checks",
    "value_checks_on",
    "check_dm_fwd",
    "check_dm_bwd_full",
    "check_dm_dbl_bwd",
    "check_dm_outputs",
]

SID_MAX = 1 << 24
P_MAX = 65535
PN_MAX = 699_050
INT32_MAX = (1 << 31) - 1
ALIGN = 16
POS_LIMIT = 16384.0


class ContractError(ValueError):
    """An input violates the kernel contract (would be silently wrong or crash inside the kernel)."""


_VALUE = False  # the host value checks (set_value_checks; off by default)


def set_value_checks(on: bool) -> None:
    global _VALUE
    _VALUE = bool(on)


def value_checks_on() -> bool:
    if not _VALUE:
        return False
    try:
        return not torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001
        return True


def _t(name, t, dtype, ndim=None, shape=None, out=False):
    """Metadata contract of one tensor: dtype, CUDA, contiguous, 16-B aligned, optional shape."""
    if not isinstance(t, torch.Tensor):
        raise ContractError(f"{name}: expected a tensor, got {type(t).__name__}")
    if t.dtype != dtype:
        raise ContractError(f"{name}: dtype {t.dtype}, contract {dtype}")
    if t.device.type != "cuda":
        raise ContractError(f"{name}: device {t.device}, contract cuda")
    if not t.is_contiguous():
        raise ContractError(
            f"{name}: non-contiguous (strides {tuple(t.stride())}); the kernels read / write raw dense pointers"
            + (" -- a non-contiguous OUTPUT is silently never written" if out else "")
        )
    if t.data_ptr() % ALIGN:
        raise ContractError(
            f"{name}: base pointer not {ALIGN}-byte aligned (offset {t.data_ptr() % ALIGN}); every compiled entry assumes it"
        )
    if ndim is not None and t.dim() != ndim:
        raise ContractError(f"{name}: {t.dim()}-D, contract {ndim}-D")
    if shape is not None and tuple(t.shape) != tuple(shape):
        raise ContractError(f"{name}: shape {tuple(t.shape)}, contract {tuple(shape)}")
    if t.numel() > INT32_MAX:
        raise ContractError(
            f"{name}: {t.numel()} elements exceed the int32 extent the kernels bind"
        )
    return t


def _pack_bounds(P, N, C=None):
    if P < 1 or N < 1:
        raise ContractError(f"empty pack geometry P {P} N {N}")
    if P > P_MAX:
        raise ContractError(f"P {P} > {P_MAX}: packs sit on gridDim.y")
    if P * N > PN_MAX:
        raise ContractError(
            f"P * N = {P * N} > {PN_MAX}: the flattened image list exceeds the int32 extent"
        )
    if C is not None and P * N * C * 3 > INT32_MAX:
        raise ContractError(f"P * N * C * 3 = {P * N * C * 3} exceeds the int32 extent")


def _scalar(name, v, lo=None, hi=None, kind=float):
    try:
        x = kind(v)
    except Exception as ex:  # noqa: BLE001
        raise ContractError(f"{name}: not a Python {kind.__name__} ({ex})") from None
    if isinstance(v, torch.Tensor):
        raise ContractError(
            f"{name}: must be a Python scalar, not a tensor (it is baked into the launch)"
        )
    if lo is not None and x < lo or hi is not None and x > hi:
        raise ContractError(f"{name} = {x} outside [{lo}, {hi}]")
    return x


def _device_facts(amask, sid, pos=None, width=None, group_mask=None):
    """All value checks as device booleans, ONE host sync (a stacked .tolist()); raises listing every failure."""
    real = amask == 1
    facts = {
        "amask in {0, 1}": ((amask == 0) | real).all(),
        "sid == -1 on padding": (sid[~real] == -1).all(),
        "0 <= sid < 2^24 on real atoms": ((sid[real] >= 0) & (sid[real] < SID_MAX)).all(),
    }
    if pos is not None:
        facts[f"|pos| < {POS_LIMIT:g} A on real atoms"] = (pos[real].abs() < POS_LIMIT).all()
    if width is not None:
        facts["width > 0"] = (width > 0).all()
    if group_mask is not None:
        facts["group_mask in {0, 1}"] = ((group_mask == 0) | (group_mask == 1)).all()
        facts["group_mask == 0 on padding"] = (group_mask[~real] == 0).all()
    names = list(facts)
    vals = torch.stack([facts[k].reshape(()) for k in names]).tolist()
    bad = [k for k, v in zip(names, vals) if not v]
    if bad:
        raise ContractError("value contract violated: " + "; ".join(bad))


def _dm_common(
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    group_mask,
    list_cutoff,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
):
    _t("amask", amask, torch.int32, 2)
    P, N = amask.shape
    _t("nbr_dist", nbr_dist, torch.float32, 3)
    C = nbr_dist.shape[2]
    _pack_bounds(P, N, C)
    _t("nbr_disp", nbr_disp, torch.float32, shape=(P, N, C, 3))
    _t("nbr_dist", nbr_dist, torch.float32, shape=(P, N, C))
    _t("nbr_col", nbr_col, torch.int32, shape=(P, N, C))
    _t("pos", pos, torch.float32, shape=(P, N, 3))
    _t("sid", sid, torch.int32, shape=(P, N))
    _t("centers", centers, torch.float32, 2)
    G, M = centers.shape
    if G != 2:
        raise ContractError(f"centers: G = {G}, the kernels are compiled for 2 groups")
    _t("width", width, torch.float32, shape=(G, M))
    _t("eparams", eparams, torch.float32, shape=(G, 3))
    _t("group_mask", group_mask, torch.float32, shape=(P, N, G))
    _scalar("list_cutoff", list_cutoff, 1e-6, None, float)
    _scalar("want_geom", want_geom, 0, 1, int)
    _scalar("want_params", want_params, 0, 1, int)
    _t("tile_rowptr", tile_rowptr, torch.int32, 2)
    _t("tile_cols", tile_cols, torch.int32, 2)
    if tile_rowptr.shape[0] != P or tile_cols.shape[0] != P:
        raise ContractError(
            f"tile CSR leading dim {tile_rowptr.shape[0]} / {tile_cols.shape[0]} != P {P}"
        )
    if value_checks_on():
        _device_facts(amask, sid, pos=pos, width=width, group_mask=group_mask)
    return P, N, C, G, M


def check_dm_outputs(P, N, C, G, M, **outs):
    """Output / cotangent tensors by contract name (any subset)."""
    shapes = {
        "occ": (P, N, G, M),
        "moment": (P, N, G, M, 3),
        "gocc": (P, N, G, M),
        "gmom": (P, N, G, M, 3),
        "deparams": (P, G, 3),
        "d_nbr_disp": (P, N, C, 3),
        "dpos": (P, N, 3),
        "dd_eparams": (P, G, 3),
        "dd_nbr_disp": (P, N, C, 3),
        "dd_pos": (P, N, 3),
        "g2_nbr_disp": (P, N, C, 3),
        "g2_pos": (P, N, 3),
        "g2_eparams": (P, G, 3),
        "g2_gocc": (P, N, G, M),
        "g2_gmom": (P, N, G, M, 3),
    }
    written = {
        "occ",
        "moment",
        "deparams",
        "d_nbr_disp",
        "dpos",
        "g2_nbr_disp",
        "g2_pos",
        "g2_eparams",
        "g2_gocc",
        "g2_gmom",
    }
    for name, t in outs.items():
        _t(name, t, torch.float32, shape=shapes[name], out=name in written)


def check_dm_fwd(
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    group_mask,
    list_cutoff,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    occ,
    moment,
):
    P, N, C, G, M = _dm_common(
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        amask,
        sid,
        centers,
        width,
        eparams,
        group_mask,
        list_cutoff,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
    )
    check_dm_outputs(P, N, C, G, M, occ=occ, moment=moment)


def check_dm_bwd_full(
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    group_mask,
    list_cutoff,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    gocc,
    gmom,
    deparams,
    d_nbr_disp,
    dpos,
):
    P, N, C, G, M = _dm_common(
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        amask,
        sid,
        centers,
        width,
        eparams,
        group_mask,
        list_cutoff,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
    )
    check_dm_outputs(
        P, N, C, G, M, gocc=gocc, gmom=gmom, deparams=deparams, d_nbr_disp=d_nbr_disp, dpos=dpos
    )


def check_dm_dbl_bwd(
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    group_mask,
    list_cutoff,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    gocc,
    gmom,
    dd_eparams,
    dd_nbr_disp,
    dd_pos,
    g2_nbr_disp,
    g2_pos,
    g2_eparams,
    g2_gocc,
    g2_gmom,
):
    P, N, C, G, M = _dm_common(
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        amask,
        sid,
        centers,
        width,
        eparams,
        group_mask,
        list_cutoff,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
    )
    check_dm_outputs(
        P,
        N,
        C,
        G,
        M,
        gocc=gocc,
        gmom=gmom,
        dd_eparams=dd_eparams,
        dd_nbr_disp=dd_nbr_disp,
        dd_pos=dd_pos,
        g2_nbr_disp=g2_nbr_disp,
        g2_pos=g2_pos,
        g2_eparams=g2_eparams,
        g2_gocc=g2_gocc,
        g2_gmom=g2_gmom,
    )
