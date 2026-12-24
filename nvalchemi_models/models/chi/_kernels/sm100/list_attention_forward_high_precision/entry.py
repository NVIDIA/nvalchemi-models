# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ONE kernel family (``lr9``) for every row."""

import kernel as lr9
import torch

DH, NB, CD, C, HL_MAX, TILE = 128, 64, 24, 1024, 24, 128


class ContractError(ValueError):
    """An input violates the kernel contract."""


def _t(name, t, dtype, shape=None, ndim=None):
    if not isinstance(t, torch.Tensor) or t.dtype != dtype or t.device.type != "cuda":
        raise ContractError(f"{name}: expected a CUDA {dtype} tensor")
    if not t.is_contiguous() or t.data_ptr() % 16:
        raise ContractError(
            f"{name}: must be contiguous and 16-byte aligned (strides {tuple(t.stride())})"
        )
    if (ndim is not None and t.dim() != ndim) or (
        shape is not None and tuple(t.shape) != tuple(shape)
    ):
        raise ContractError(
            f"{name}: shape {tuple(t.shape)}, contract {shape if shape is not None else f'{ndim}-D'}"
        )


def _strided(name, t, shape, dtype):
    if not isinstance(t, torch.Tensor) or t.dtype != dtype or t.device.type != "cuda":
        raise ContractError(
            f"{name}: expected a CUDA {dtype} tensor (q / k / v / gq / gk are fp32)"
        )
    if tuple(t.shape) != tuple(shape):
        raise ContractError(f"{name}: shape {tuple(t.shape)}, contract {tuple(shape)}")
    st, q = t.stride(), 16 // t.element_size()
    if (
        st[-1] != 1
        or any(s_ < 0 or s_ % q for sz, s_ in zip(t.shape[:-1], st[:-1]) if sz > 1)
        or t.data_ptr() % 16
    ):
        raise ContractError(
            f"{name}: need unit last stride, 16-byte rows and 16-byte alignment ({tuple(st)})"
        )


def _check(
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
    tile_rowptr,
    tile_cols,
    row0,
    o32,
    D,
    lse,
):
    _t("amask", amask, torch.int32, ndim=2)
    P, N = amask.shape
    if (
        not isinstance(q, torch.Tensor)
        or q.dim() != 4
        or not isinstance(gq, torch.Tensor)
        or gq.dim() != 4
    ):
        raise ContractError("q (P, H, NR, DH) / gq (P, NR, HL, NB): expected 4-D tensors")
    H, NR, HL = int(q.shape[1]), int(q.shape[2]), int(gq.shape[2])
    if int(q.shape[3]) != DH or int(gq.shape[3]) != NB:
        raise ContractError(f"DH / NB: the kernels are compiled for DH {DH}, NB {NB}")
    if H != 2 * HL or HL % 4 or not 4 <= HL <= HL_MAX:
        raise ContractError(
            f"head geometry H {H} HL {HL}: contract H = 2 HL, HL a multiple of 4 in [4, {HL_MAX}]"
        )
    r0 = int(row0)
    if r0 % TILE or NR < 1 or r0 < 0 or r0 + NR > N:
        raise ContractError(
            f"row range [{r0}, {r0 + NR}): row0 a multiple of {TILE} inside the columns [0, {N})"
        )
    f32 = torch.float32
    _strided("q", q, (P, H, NR, DH), f32)
    _strided("k", k, (P, H, N, DH), f32)
    _strided("v", v, (P, H, N, DH), f32)
    _strided("gq", gq, (P, NR, HL, NB), f32)
    _strided("gk", gk, (P, N, HL, NB), f32)
    C = (
        int(nbr_dist.shape[2])
        if isinstance(nbr_dist, torch.Tensor) and nbr_dist.dim() == 3
        else 1024
    )
    _t("nbr_disp", nbr_disp, f32, (P, NR, C, 3))
    _t("nbr_dist", nbr_dist, f32, (P, NR, C))
    _t("nbr_col", nbr_col, torch.int32, (P, NR, C))
    _t("pos", pos, f32, (P, N, 3))
    _t("sid", sid, torch.int32, (P, N))
    _t(
        "params",
        params,
        f32,
        (16,) if isinstance(params, torch.Tensor) and params.numel() == 16 else (2, 4),
    )
    _t("head_mask", head_mask, f32, (P, NR, H))
    TR = (NR + TILE - 1) // TILE
    _t("tile_rowptr", tile_rowptr, torch.int32, (P, TR + 1))
    _t("tile_cols", tile_cols, torch.int32, ndim=2)
    if int(tile_cols.shape[0]) != P:
        raise ContractError(f"tile_cols: first dimension {tile_cols.shape[0]}, contract P {P}")
    _t("o32", o32, f32, (P, NR, H, DH))
    _t("D", D, f32, (P, NR, HL, CD))
    _t("lse", lse, f32, (P, H, NR))


HOIST_STAGES = True


def run(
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
    gen_code,
    o32,
    D,
    lse,
    stage=None,
    state=None,
):
    P, H, NR, N, HL = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
        int(k.shape[2]),
        int(gq.shape[2]),
    )
    if (
        tuple(k.shape) != (P, H, N, DH)
        or tuple(v.shape) != (P, H, N, DH)
        or tuple(gq.shape) != (P, NR, HL, NB)
        or tuple(gk.shape) != (P, N, HL, NB)
        or tuple(o32.shape) != (P, NR, H, DH)
        or tuple(D.shape) != (P, NR, HL, CD)
        or tuple(lse.shape) != (P, H, NR)
        or tuple(amask.shape) != (P, N)
    ):
        _check(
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
            tile_rowptr,
            tile_cols,
            row0,
            o32,
            D,
            lse,
        )
        raise ContractError(
            "operand shapes inconsistent with q (P, H, NR, DH) / k (P, H, N, DH) / gq (P, NR, HL, NB)"
        )
    return lr9.run(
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
        int(row0),
        gen_code,
        o32,
        D,
        lse,
        stage=stage,
        state=state,
    )
