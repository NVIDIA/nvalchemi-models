# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side contract checks of the six_term list double backward (q / k / v / gq / gk / go as fp32 strided operands: unit last stride, leading strides multiples of 4 elements = 16-byte rows).

The kernels are correct inside their contract and silently wrong or crashing outside it: non-contiguous or 4-byte-aligned tensors read through raw pointers, sample ids beyond 2^24 (round-tripped through fp32), packs beyond gridDim.y, flattened extents beyond int32, widths <= 0, group masks other than 0 / 1, coordinates far from the origin. This module turns those into errors at the call site.

Two levels:
* METADATA checks (always on, no device sync, CUDA-graph safe): dtype, device, contiguity, 16-byte alignment, shapes, P < 65536, P * N < 699051, flattened extents < 2^31, scalar ranges.
* VALUE checks (device reductions = one host sync per call): sid layout and range, amask in {0, 1}, width > 0, group_mask in {0, 1}, |pos| coordinate limit, one cell per sample. On after ``set_value_checks(True)``; always skipped while a CUDA graph is being captured."""

from __future__ import annotations

import math
import os  # noqa: F401

import torch

__all__ = [
    "ContractError",
    "set_value_checks",
    "value_checks_on",
    "check_list_dbl_bwd",
    "check_list_dbl_bwd_rect",
    "dbl_rect_geometry",
    "pack_chunk",
    "run_in_pack_chunks",
    "LIST_PACK_ARGS_DBL_BWD",
    "LIST_OUT_ARGS_DBL_BWD",
]

SID_MAX = 1 << 24  # sids ride through fp32 in shared memory -- exact only below 2^24
P_MAX = 65535  # pack index on gridDim.y in every bundle
PN_MAX = 699_050  # P * N atom rows: the flattened (P, N, C, 3) image list binds as an int32 extent (C = 1024)
INT32_MAX = (1 << 31) - 1
ALIGN = 16  # every compiled entry assumes 16-byte-aligned base pointers (vector loads / stores)
POS_LIMIT = 16384.0  # absolute pruning margins vs |pos|-proportional fp32 rounding; below this no live image is dropped
# list attention (variable-head kernels)
LIST_DH, LIST_NB, LIST_CD, LIST_C = 128, 64, 24, 1024
LIST_C_GRANULE = (
    256  # list capacity C: any multiple of 256 up to LIST_C (the bundle's (H, HL, C) module key)
)
LIST_HL_MAX_FWD, LIST_HL_MAX_BWD = 24, 16  # variable-head envelope: H = 2 HL, HL % 4 == 0
LIST_PNHL_MAX = (
    1 << 21
)  # fwd / bwd per-image workspaces P * N * 1024 * HL fp32 bound to int32 extents (fwd review F1)
LIST_M_MIN = -70.0  # envelope floor m: the pair log-sum-exp has no max-shift; every-image log-weight < -87 needs m <= -77 (fwd F4); production -23
LIST_STRIDE_MULT = 8  # strided bf16 operands: unit last stride, other strides multiples of 8 elements (16-byte rows)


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
    except Exception:  # noqa: BLE001 -- no CUDA context yet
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


def _device_facts(amask, sid, pos=None, width=None, group_mask=None, cell=None):
    """All value checks as device booleans, ONE host sync (a stacked .tolist()); raises listing every failure.

    Not checked on purpose: sid block order and padding placement -- KARMA's probes (scattered padding, interleaved
    sids, amask holes inside samples) passed on every dm class, so the kernels do not require them."""
    real = amask == 1
    true = torch.ones((), dtype=torch.bool, device=amask.device)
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
    if (
        cell is not None
    ):  # tile pruning uses each column atom's own cell inverse -> one cell per (pack, sample)
        P, N = amask.shape
        key = (torch.arange(P, device=sid.device).unsqueeze(1) * (SID_MAX + 1) + sid.clamp_min(0))[
            real
        ]
        cells = cell.reshape(P, N, 9)[real]
        _, inv = torch.unique(key, return_inverse=True)
        hi = torch.full((P * N, 9), -float("inf"), device=cell.device).index_reduce_(
            0, inv, cells, "amax", include_self=True
        )
        lo = torch.full((P * N, 9), float("inf"), device=cell.device).index_reduce_(
            0, inv, cells, "amin", include_self=True
        )
        used = torch.zeros(P * N, dtype=torch.bool, device=cell.device)
        used[inv] = True
        facts["one cell per sample (cell constant within each sid of a pack)"] = (
            (hi[used] == lo[used]).all() if cells.numel() else true
        )
    names = list(facts)
    vals = torch.stack([facts[k].reshape(()) for k in names]).tolist()
    bad = [k for k, v in zip(names, vals) if not v]
    if bad:
        raise ContractError("value contract violated: " + "; ".join(bad))


# ---------------------------------------------------------------------------------------------------------------------
# list attention: strided bf16 activations are part of the contract (views of the trainer's fused buffers)
def _strided(name, t, dtype, shape, out=False):
    if not isinstance(t, torch.Tensor):
        raise ContractError(f"{name}: expected a tensor, got {type(t).__name__}")
    if t.dtype != dtype:
        raise ContractError(f"{name}: dtype {t.dtype}, contract {dtype}")
    if t.device.type != "cuda":
        raise ContractError(f"{name}: device {t.device}, contract cuda")
    if tuple(t.shape) != tuple(shape):
        raise ContractError(f"{name}: shape {tuple(t.shape)}, contract {tuple(shape)}")
    st = t.stride()
    if st[-1] != 1:
        raise ContractError(f"{name}: last dim must be unit-stride (strides {tuple(st)})")
    mult = ALIGN // t.element_size()  # 16-byte rows: 8 bf16 / 4 fp32 elements
    if any(s_ < 0 or s_ % mult for sz, s_ in zip(t.shape[:-1], st[:-1]) if sz > 1):
        raise ContractError(
            f"{name}: leading strides must be non-negative multiples of {mult} elements (strides {tuple(st)})"
        )
    if t.data_ptr() % ALIGN:
        raise ContractError(f"{name}: base pointer not {ALIGN}-byte aligned")
    span = 1 + sum((sz - 1) * s_ for sz, s_ in zip(t.shape, st)) if t.numel() else 1
    if span > INT32_MAX:
        raise ContractError(
            f"{name}: strided span {span} elements exceeds the int32 extent (fwd review F8)"
        )
    return t


def _list_common(
    q,
    k,
    v,
    nbr_disp,
    nbr_dist,
    nbr_col,
    gq,
    gk,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    list_cutoff,
    dv_cubic_scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    hl_max,
):
    _t("amask", amask, torch.int32, 2)
    P, N = amask.shape
    if not isinstance(q, torch.Tensor) or q.dim() != 4:
        raise ContractError("q: expected a 4-D (P, H, N, DH) tensor")
    H, DH = int(q.shape[1]), int(q.shape[3])
    if not isinstance(gq, torch.Tensor) or gq.dim() != 4:
        raise ContractError("gq: expected a 4-D (P, N, HL, NB) tensor")
    HL, NB = int(gq.shape[2]), int(gq.shape[3])
    if DH != LIST_DH or NB != LIST_NB:
        raise ContractError(
            f"DH {DH} / NB {NB}: the kernels are compiled for DH {LIST_DH}, NB {LIST_NB}"
        )
    if H != 2 * HL or HL % 4 or not 4 <= HL <= hl_max:
        raise ContractError(
            f"head geometry H {H} HL {HL}: contract H = 2 HL, HL a multiple of 4 in [4, {hl_max}]"
        )
    _t("nbr_dist", nbr_dist, torch.float32, 3)
    C = int(nbr_dist.shape[2])
    if C % LIST_C_GRANULE or not LIST_C_GRANULE <= C <= LIST_C:
        raise ContractError(
            f"image-list capacity C {C}: a multiple of {LIST_C_GRANULE} up to {LIST_C} (the module key)"
        )
    _pack_bounds(P, N, C)
    if P * N * HL > LIST_PNHL_MAX:
        raise ContractError(
            f"P * N * HL = {P * N * HL} > 2^21: the per-image workspaces exceed the int32 extent (single system N < {LIST_PNHL_MAX // HL} at HL {HL})"
        )
    for name, t in (("q", q), ("k", k), ("v", v)):
        _strided(name, t, torch.float32, (P, H, N, DH))
    _strided("gq", gq, torch.float32, (P, N, HL, NB))
    _strided("gk", gk, torch.float32, (P, N, HL, NB))
    _t("nbr_disp", nbr_disp, torch.float32, shape=(P, N, C, 3))
    _t("nbr_col", nbr_col, torch.int32, shape=(P, N, C))
    _t("pos", pos, torch.float32, shape=(P, N, 3))
    _t("sid", sid, torch.int32, shape=(P, N))
    _t("params", params, torch.float32, shape=(2, 4))
    _t("head_mask", head_mask, torch.float32, shape=(P, N, H))
    _scalar("scale", scale, 1e-9, None, float)
    _scalar("list_cutoff", list_cutoff, 1e-6, None, float)
    _scalar("dv_cubic_scale", dv_cubic_scale, 1e-9, None, float)
    _scalar("want_geom", want_geom, 0, 1, int)
    _scalar("want_params", want_params, 0, 1, int)
    _t("tile_rowptr", tile_rowptr, torch.int32, 2)
    _t("tile_cols", tile_cols, torch.int32, 2)
    if tile_rowptr.shape[0] != P or tile_cols.shape[0] != P:
        raise ContractError(
            f"tile CSR leading dim {tile_rowptr.shape[0]} / {tile_cols.shape[0]} != P {P}"
        )
    if value_checks_on():
        _device_facts(amask, sid, pos=None)
        real = amask == 1
        facts = {
            "head_mask in {0, 1}": ((head_mask == 0) | (head_mask == 1)).all(),
            "head_mask == 0 on padding": (head_mask[~real] == 0).all(),
            f"params m >= {LIST_M_MIN:g} (pair log-sum-exp underflow floor)": (
                params[:, 3] >= LIST_M_MIN
            ).all(),
            "params cutoffs: 0 < c0 <= list_cutoff, 0 < c1 <= 30": (
                (params[0, 0] > 0)
                & (params[0, 0] <= float(list_cutoff) + 1e-6)
                & (params[1, 0] > 0)
                & (params[1, 0] <= 30.0 + 1e-6)
            ),
            "params alpha, beta > 0": (params[:, 1:3] > 0).all(),
        }
        names = list(facts)
        vals = torch.stack([facts[kk].reshape(()) for kk in names]).tolist()
        bad = [kk for kk, vv in zip(names, vals) if not vv]
        if bad:
            raise ContractError("value contract violated: " + "; ".join(bad))
    return P, N, H, HL, C


def _list_bwd_inputs(P, N, H, HL, o32, lse, go, dD):
    _t("o32", o32, torch.float32, shape=(P, N, H, LIST_DH))
    _t("lse", lse, torch.float32, shape=(P, H, N))
    _strided("go", go, torch.float32, (P, N, H, LIST_DH))
    _t("dD", dD, torch.float32, shape=(P, N, HL, LIST_CD))


# list double backward: run(<20 inputs>, o32, lse, go, dD, dd_q, dd_k, dd_v, dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos,
#                              g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params, g2_nbr_disp, g2_pos, g2_go, g2_dD)
def check_list_dbl_bwd(
    q,
    k,
    v,
    nbr_disp,
    nbr_dist,
    nbr_col,
    gq,
    gk,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    list_cutoff,
    dv_cubic_scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    o32,
    lse,
    go,
    dD,
    dd_q,
    dd_k,
    dd_v,
    dd_gq,
    dd_gk,
    dd_params,
    dd_nbr_disp,
    dd_pos,
    g2_q,
    g2_k,
    g2_v,
    g2_gq,
    g2_gk,
    g2_params,
    g2_nbr_disp,
    g2_pos,
    g2_go,
    g2_dD,
):
    P, N, H, HL, C = _list_common(
        q,
        k,
        v,
        nbr_disp,
        nbr_dist,
        nbr_col,
        gq,
        gk,
        pos,
        amask,
        sid,
        params,
        head_mask,
        scale,
        list_cutoff,
        dv_cubic_scale,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
        LIST_HL_MAX_BWD,
    )
    _list_bwd_inputs(P, N, H, HL, o32, lse, go, dD)
    # the double backward's record workspaces are P * HL * N * min(N, C) * 4 fp32: int32 extent
    rec = P * HL * N * min(N, C) * 4
    if rec > INT32_MAX:
        raise ContractError(
            f"P * HL * N * min(N, C) * 4 = {rec} exceeds the int32 extent of the dbl_bwd record workspaces"
        )
    for name, t, shp in (
        ("dd_q", dd_q, (P, H, N, LIST_DH)),
        ("dd_k", dd_k, (P, H, N, LIST_DH)),
        ("dd_v", dd_v, (P, H, N, LIST_DH)),
        ("dd_gq", dd_gq, (P, N, HL, LIST_NB)),
        ("dd_gk", dd_gk, (P, N, HL, LIST_NB)),
        ("dd_params", dd_params, (P, 2, 3)),
        ("dd_nbr_disp", dd_nbr_disp, (P, N, C, 3)),
        ("dd_pos", dd_pos, (P, N, 3)),
    ):
        _t(name, t, torch.float32, shape=shp)
    for name, t, shp in (
        ("g2_q", g2_q, (P, H, N, LIST_DH)),
        ("g2_k", g2_k, (P, H, N, LIST_DH)),
        ("g2_v", g2_v, (P, H, N, LIST_DH)),
        ("g2_gq", g2_gq, (P, N, HL, LIST_NB)),
        ("g2_gk", g2_gk, (P, N, HL, LIST_NB)),
        ("g2_params", g2_params, (P, 2, 3)),
        ("g2_nbr_disp", g2_nbr_disp, (P, N, C, 3)),
        ("g2_pos", g2_pos, (P, N, 3)),
        ("g2_go", g2_go, (P, N, H, LIST_DH)),
        ("g2_dD", g2_dD, (P, N, HL, LIST_CD)),
    ):
        _t(name, t, torch.float32, shape=shp, out=True)


def dbl_rect_geometry(P, NR, N, row0, H, HL, C):
    """Geometry limits of the RECTANGULAR double backward call (rows ``[row0, row0 + NR)`` of ``N`` columns): pure ints, no
    tensors. The square-only ``check_list_dbl_bwd`` (rows == columns, ``P * N * HL <= 2^21``, the 4-record int32 bound) rejects
    legal graph-parallel windows; ``run_rect`` row- / pack-chunks past those bounds itself, so only the limits that chunking
    cannot cure are enforced: P < 65536 (gridDim.y), ``P * N`` below the flattened image-list extent, one chunk of rows at
    least 128 rows' workspace within the int32 flat view (``run_rect`` raises that one), the head geometry and the slot capacity."""
    P, NR, N, row0, H, HL, C = (int(x) for x in (P, NR, N, row0, H, HL, C))
    _pack_bounds(P, N)
    if NR < 1 or row0 < 0 or row0 + NR > N:
        raise ContractError(f"rows [{row0}, {row0 + NR}) outside the {N} columns")
    if H != 2 * HL or HL % 4 or not 4 <= HL <= LIST_HL_MAX_BWD:
        raise ContractError(
            f"head geometry H {H} HL {HL}: contract H = 2 HL, HL a multiple of 4 in [4, {LIST_HL_MAX_BWD}]"
        )
    if C % LIST_C_GRANULE or not LIST_C_GRANULE <= C <= LIST_C:
        raise ContractError(
            f"image-list capacity C {C}: a multiple of {LIST_C_GRANULE} up to {LIST_C} (the module key)"
        )
    if NR * C * 3 > INT32_MAX:
        raise ContractError(
            f"NR * C * 3 = {NR * C * 3} exceeds the int32 extent of one pack's image list"
        )


def check_list_dbl_bwd_rect(
    q,
    k,
    v,
    nbr_disp,
    nbr_dist,
    nbr_col,
    gq,
    gk,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    list_cutoff,
    dv_cubic_scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    row0,
    o32,
    lse,
    go,
    dD,
    dd_q,
    dd_k,
    dd_v,
    dd_gq,
    dd_gk,
    dd_params,
    dd_nbr_disp,
    dd_pos,
    g2_q,
    g2_k,
    g2_v,
    g2_gq,
    g2_gk,
    g2_params,
    g2_nbr_disp,
    g2_pos,
    g2_go,
    g2_dD,
):
    """Metadata contract of ``run_rect`` (the ``run`` arguments minus ``gen_code``): row tensors carry ``NR`` rows, column
    tensors ``N`` columns; dtype / CUDA / contiguity / 16-byte alignment / shapes; no device sync."""
    P, H, NR, DH = (int(x) for x in q.shape)
    N, HL, C = int(k.shape[2]), int(gq.shape[2]), int(nbr_dist.shape[2])
    if DH != LIST_DH or int(gq.shape[3]) != LIST_NB or int(dD.shape[3]) != LIST_CD:
        raise ContractError(
            f"DH {DH} / NB {int(gq.shape[3])} / CD {int(dD.shape[3])}: compiled for {LIST_DH} / {LIST_NB} / {LIST_CD}"
        )
    dbl_rect_geometry(P, NR, N, row0, H, HL, C)
    for name, t, shp in (
        ("q", q, (P, H, NR, DH)),
        ("k", k, (P, H, N, DH)),
        ("v", v, (P, H, N, DH)),
        ("gq", gq, (P, NR, HL, LIST_NB)),
        ("gk", gk, (P, N, HL, LIST_NB)),
        ("go", go, (P, NR, H, LIST_DH)),
    ):
        _strided(name, t, torch.float32, shp)
    for name, t, dt, shp in (
        ("nbr_disp", nbr_disp, torch.float32, (P, NR, C, 3)),
        ("nbr_dist", nbr_dist, torch.float32, (P, NR, C)),
        ("nbr_col", nbr_col, torch.int32, (P, NR, C)),
        ("pos", pos, torch.float32, (P, N, 3)),
        ("amask", amask, torch.int32, (P, N)),
        ("sid", sid, torch.int32, (P, N)),
        ("head_mask", head_mask, torch.float32, (P, NR, H)),
        ("lse", lse, torch.float32, (P, H, NR)),
        ("dD", dD, torch.float32, (P, NR, HL, LIST_CD)),
        ("dd_gq", dd_gq, torch.float32, (P, NR, HL, LIST_NB)),
        ("dd_gk", dd_gk, torch.float32, (P, N, HL, LIST_NB)),
        ("dd_params", dd_params, torch.float32, (P, 2, 3)),
        ("dd_nbr_disp", dd_nbr_disp, torch.float32, (P, NR, C, 3)),
        ("dd_pos", dd_pos, torch.float32, (P, N, 3)),
    ):
        _t(name, t, dt, shape=shp)
    _t("params", params, torch.float32, ndim=2)
    for name, t, shp in (
        ("dd_q", dd_q, (P, H, NR, DH)),
        ("dd_k", dd_k, (P, H, N, DH)),
        ("dd_v", dd_v, (P, H, N, DH)),
    ):
        _t(name, t, torch.float32, shape=shp)
    for name, t, shp in (
        ("g2_q", g2_q, (P, H, NR, DH)),
        ("g2_k", g2_k, (P, H, N, DH)),
        ("g2_v", g2_v, (P, H, N, DH)),
        ("g2_gq", g2_gq, (P, NR, HL, LIST_NB)),
        ("g2_gk", g2_gk, (P, N, HL, LIST_NB)),
        ("g2_params", g2_params, (P, 2, 3)),
        ("g2_nbr_disp", g2_nbr_disp, (P, NR, C, 3)),
        ("g2_pos", g2_pos, (P, N, 3)),
        ("g2_go", g2_go, (P, NR, H, LIST_DH)),
        ("g2_dD", g2_dD, (P, NR, HL, LIST_CD)),
    ):
        _t(name, t, torch.float32, shape=shp, out=True)
    _scalar("scale", scale, 1e-9, None, float)
    _scalar("list_cutoff", list_cutoff, 1e-6, None, float)
    _scalar("dv_cubic_scale", dv_cubic_scale, 1e-9, None, float)
    _scalar("want_geom", want_geom, 0, 1, int)
    _scalar("want_params", want_params, 0, 1, int)


# ---------------------------------------------------------------------------------------------------------------------
# pack chunking (host-only): the list kernels allocate per-call workspaces proportional to P and bind them to int32
# extents (fwd / bwd_full: P * N * 1024 * HL fp32 per-image records -- fwd review F1; dbl_bwd: P * HL * N * min(N, C) * 4
# fp32 pair records -- row 67). Packs are independent (per-pack dparams / g2_params, per-pack sids), so a call over P
# packs equals consecutive calls over pack slices; every tensor with a pack dim slices as a view, strided activations
# included. A single pack that exceeds the bound cannot be split and keeps raising in the contract check.
def pack_chunk(P, needed, limit=INT32_MAX):
    """Largest pack-chunk size whose share of `needed` (elements for P packs) stays within `limit`; 1 when nothing fits."""
    if P <= 1 or needed <= limit:
        return P
    return max(1, (P * limit) // needed)


def run_in_pack_chunks(run_one, args, pack_args, P, step, out_args=frozenset()):
    """Call `run_one` on consecutive pack slices: args at the indices in `pack_args` are sliced `[p0:p1]` along dim 0
    (views), the others pass through. The compiled entries need 16-byte-aligned bases (relay row 69: a chunk view of
    tile_cols at N 4100 starts 8 bytes off), so the chunk size is rounded down to the multiple of packs that keeps every
    pack argument's chunk base aligned (per-pack bytes = stride(0) * itemsize); if the workspace bound allows fewer
    packs than that multiple, misaligned chunks go through aligned copies instead (inputs cloned, outputs written to a
    temporary and copied back -- `out_args`)."""
    if step >= P:
        return run_one(*args)
    need = 1
    for i in pack_args:
        a = args[i]
        if isinstance(a, torch.Tensor) and a.dim() >= 1 and a.shape[0] == P:
            m = ALIGN // math.gcd(ALIGN, max(1, a.stride(0) * a.element_size()))
            need = need * m // math.gcd(need, m)
    aligned_step = (step // need) * need
    copies = aligned_step < 1
    if not copies:
        step = aligned_step
    for p0 in range(0, P, step):
        p1 = min(P, p0 + step)
        sl, backs = [], []
        for i, a in enumerate(args):
            if i not in pack_args:
                sl.append(a)
                continue
            v = a[p0:p1]
            if copies and v.data_ptr() % ALIGN:
                tmp = (
                    torch.empty_like(v, memory_format=torch.contiguous_format)
                    if i in out_args
                    else v.clone(memory_format=torch.contiguous_format)
                )
                if i in out_args:
                    backs.append((v, tmp))
                v = tmp
            sl.append(v)
        run_one(*sl)
        for v, tmp in backs:
            v.copy_(tmp)


_LIST_PACK_IN = frozenset(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 18, 19]
)  # of the 20 inputs: all but params and the 6 scalars
LIST_PACK_ARGS_DBL_BWD = _LIST_PACK_IN | frozenset(
    range(20, 42)
)  # + o32, lse, go, dD, dd_* (8), g2_* (10)
LIST_OUT_ARGS_DBL_BWD = frozenset(range(32, 42))
