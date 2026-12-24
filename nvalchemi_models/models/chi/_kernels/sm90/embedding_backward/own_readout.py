# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scaled-F16 readout with exact nearest-fill resident split selection."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32
from cutlass.cute.runtime import from_dlpack
from own_gemm import (
    gemm_wgmma_bothplanes_split,
    gemm_wgmma_folded_split,
    gemm_wgmma_to_bound_planes,
)
from own_rownorm import norm01_vec, norm01_vec_flagdefer, norm2_vec, reduce_rows_f16
from readout_fold_planes_cached import (
    _cached_weight_planes,
)


@cute.jit
def _host(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    occ: cute.Tensor,
    h: cute.Tensor,
    p2: cute.Tensor,
    node: cute.Tensor,
    am: cute.Tensor,
    gd: cute.Tensor,
    gn: cute.Tensor,
    gi: cute.Tensor,
    eps: Float32,
    a: cute.Tensor,
    c: cute.Tensor,
    dh: cute.Tensor,
    pn: cute.Tensor,
    pw2: cute.Tensor,
    pf: cute.Tensor,
    en: cute.Tensor,
    e2: cute.Tensor,
    ea: cute.Tensor,
    ec: cute.Tensor,
    eh: cute.Tensor,
    edh: cute.Tensor,
    minimum_fused_embedding: cute.Tensor,
    partn: cute.Tensor,
    part2: cute.Tensor,
    partf: cute.Tensor,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    centres: cute.Tensor,
    widths: cute.Tensor,
    windows: cute.Tensor,
    tile_live: cute.Tensor,
    group_mask: cute.Tensor,
    env_params: cute.Tensor,
    model_support: cute.Tensor,
    live_cols: cute.Tensor,
    SPLIT2: cutlass.Constexpr,
    SPLITF: cutlass.Constexpr,
    TN1: cutlass.Constexpr,
    TN2: cutlass.Constexpr,
    TNF: cutlass.Constexpr,
    R1: cutlass.Constexpr,
    R2: cutlass.Constexpr,
    RF: cutlass.Constexpr,
    K641: cutlass.Constexpr,
    K642: cutlass.Constexpr,
    K64F: cutlass.Constexpr,
    NREP: cutlass.Constexpr,
    EARLY2: cutlass.Constexpr,
    LOG_K: cutlass.Constexpr,
    FLAGDEFER: cutlass.Constexpr,
    S1: cutlass.Constexpr,
    S2: cutlass.Constexpr,
    SF: cutlass.Constexpr,
    B2F32: cutlass.Constexpr,
    PERMUTED: cutlass.Constexpr,
    NREP2: cutlass.Constexpr,
    stream,
):
    x0.shape[0]
    D = x0.shape[1]
    if cutlass.const_expr(FLAGDEFER):
        norm01_vec_flagdefer(
            dx0,
            dxn0,
            x0,
            node,
            gi,
            gn,
            am,
            a,
            eps,
            acc_pos,
            acc_vir,
            tile_live,
            group_mask,
            model_support,
            ea,
            D,
            stream,
            NREP,
        )
    else:
        norm01_vec(
            dx0,
            dxn0,
            x0,
            node,
            gi,
            gn,
            am,
            a,
            eps,
            acc_pos,
            acc_vir,
            tile_live,
            group_mask,
            model_support,
            ea,
            D,
            stream,
            NREP,
        )
    gemm_wgmma_bothplanes_split(
        a,
        pn,
        tile_live,
        partn,
        D,
        D,
        0,
        partn.shape[0],
        stream,
        TN1,
        RESIDENT=R1,
        F16=True,
        K64_OK=K641,
        SELF_OK=S1,
        EC=en,
        COLSCALE=True,
    )
    norm2_vec(partn, p2, gd, am, c, eps, ea, en, ec, D, stream, NREP2)
    if cutlass.const_expr(SPLIT2 == 1):
        gemm_wgmma_to_bound_planes(
            c,
            pw2,
            tile_live,
            h,
            dh,
            ec,
            e2,
            minimum_fused_embedding,
            edh,
            LOG_K,
            stream,
            TN2,
            RESIDENT=R2,
            K64_OK=K642,
            SELF_OK=S2,
            FP32_SCALE=B2F32,
        )
    else:
        gemm_wgmma_bothplanes_split(
            c,
            pw2,
            tile_live,
            part2,
            pw2.shape[1],
            pw2.shape[2],
            0,
            SPLIT2,
            stream,
            TN2,
            RESIDENT=R2,
            F16=True,
            K64_OK=K642,
            SELF_OK=S2,
        )
        reduce_rows_f16(part2, h, dh, ec, e2, minimum_fused_embedding, edh, LOG_K, EARLY2, stream)
    gemm_wgmma_folded_split(
        dh,
        pf,
        tile_live,
        partf,
        edh,
        eh,
        pf.shape[1],
        pf.shape[2],
        0,
        SPLITF,
        stream,
        TNF,
        RESIDENT=RF,
        F16=True,
        K64_OK=K64F,
        SELF_OK=SF,
        live_cols=live_cols,
        PERMUTED=PERMUTED,
        UNSCALE=PERMUTED == 1 and SPLITF == 1,
    )


_CODE = {}


H100_PROPS = {"sms": 132, "smem_block": 232448, "smem_sm": 233472, "threads_sm": 2048}


def _plan(m, d, hidden, width, sms, smem_block, smem_sm, threads_sm):
    """The HOST route of one ``run`` (pure Python over the shapes and the device limits: no tensor): the K splits, tile widths, resident / K64 / self-ring choices, the norm repetitions and flags the compiled host reads."""

    def split_count(k, n, waves=None, tn=64):
        tiles_k = (k + 63) // 64
        tiles_out = ((m + 63) // 64) * ((n + tn - 1) // tn)
        if waves is None:
            waves = min(2, max(1, (((m + 63) // 64) + 1) // 2))
        target_ctas = sms * waves
        for split in range(1, tiles_k + 1):
            if tiles_k % split == 0 and split * tiles_out >= target_ctas:
                return split
        return tiles_k

    late = 0.5 if m <= 64 else (1 if 128 < m <= 256 else None)
    late2 = 0.7 if m <= 64 else late
    split1 = split_count(d, d)
    if m <= 64:
        half = split_count(d, d, 0.5)
        if ((d + 63) // 64) // half <= 5:
            split1 = half
    elif 128 < m <= 256:
        mid = split_count(d, d, 1.5)
        if ((d + 63) // 64) // mid <= 5:
            split1 = mid
    splits = [
        split1,
        split_count(d, hidden, late2),
        split_count(hidden, width, late),
    ]
    tile_widths = [64, 64, 64]
    if m >= 1280:
        for g, (k, n, waves) in enumerate(
            ((d, d, None), (d, hidden, late2), (hidden, width, late))
        ):
            ctas = splits[g] * ((m + 63) // 64) * ((n + 63) // 64)
            fill = ctas / sms - ctas // sms
            if 0.0 < fill < 0.7 or k >= 2048:
                tile_widths[g] = 128
                splits[g] = split_count(k, n, waves, 128)
    planned_resident = [0, 0, 0]
    row_tiles = (m + 63) // 64
    wanted = [0.5 if row_tiles == 1 else (1.5 if 2 < row_tiles <= 4 else None), late2, late]
    for g, (k, n) in enumerate(((d, d), (d, hidden), (hidden, width))):
        tn = tile_widths[g]
        tiles = row_tiles * ((n + tn - 1) // tn)
        tiles_k64 = (k + 63) // 64
        k32 = (k + 31) // 32
        stage_bytes = (64 + tn) * 32 * 2 * 2 + 8
        max_stages = min(8, smem_block // stage_bytes)
        fraction = wanted[g]
        if fraction is None:
            fraction = min(2, max(1, (row_tiles + 1) // 2))
        target = sms * min(1, fraction)
        minimum_fill = 0.45 if row_tiles == 1 else 0.7
        candidates = []
        for split in range(1, tiles_k64 + 1):
            if tiles_k64 % split == 0:
                ctas = split * tiles
                nt = (k32 + split - 1) // split
                if row_tiles == 1 and minimum_fill * sms <= ctas <= sms and nt <= max_stages:
                    candidates.append((abs(ctas - target), split, nt))
        if candidates:
            _, split, nt = min(candidates)
            splits[g] = split
            planned_resident[g] = 2 if nt > 4 else 1
    resident = []
    for g, (k, n) in enumerate(((d, d), (d, hidden), (hidden, width))):
        tn = tile_widths[g]
        tiles = ((m + 63) // 64) * ((n + tn - 1) // tn)
        k32 = (k + 31) // 32
        fits = (k32 + splits[g] - 1) // splits[g] <= 4 and splits[g] * tiles <= sms
        deep = False
        if planned_resident[g]:
            fits = True
            deep = planned_resident[g] == 2
        if not fits and m <= 64 and tn == 64:
            tiles_k = (k + 63) // 64
            for split in range(1, tiles_k + 1):
                if (
                    tiles_k % split == 0
                    and split * tiles <= sms
                    and (k32 + split - 1) // split <= 8
                ):
                    splits[g] = split
                    fits = True
                    deep = True
        resident.append(2 if deep else int(fits))
    splits = tuple(splits)
    resident = tuple(resident)
    k64_buffer_bytes = 2 * 2 * 2 * (64 + 64) * 64
    k64_reserve_bytes = 1024 + 2 * 2 * 8
    k64_ctas_per_sm = min(smem_sm // (k64_buffer_bytes + k64_reserve_bytes), threads_sm // 160)
    k64_ok = tuple(
        tn == 128 or split * row_tiles * ((n + tn - 1) // tn) <= sms * k64_ctas_per_sm
        for split, tn, n in zip(splits, tile_widths, (d, hidden, width))
    )
    nrep = 2 if (d // 4 > 256 and m > (threads_sm // (d // 4)) * sms and m < sms * 10) else 1
    reduce_ctas = (m * (hidden // 4) + 127) // 128
    early2 = int(splits[1] > 1 and m <= 64 and reduce_ctas <= sms)
    flagdefer = int(m <= sms * 2)
    wide_k64_bytes = 2 * 2 * 2 * (64 + 128) * 64
    wide_k64_capacity = min(smem_sm // (wide_k64_bytes + k64_reserve_bytes), threads_sm // 160)
    self_ok = []
    for g, n in enumerate((d, hidden, width)):
        ctas = splits[g] * row_tiles * ((n + tile_widths[g] - 1) // tile_widths[g])
        waves = ctas / max(1, sms * wide_k64_capacity)
        self_ok.append(
            int(
                (tile_widths[g] == 128 and wide_k64_capacity > 0 and waves - int(waves) >= 0.35)
                or (tile_widths[g] == 64 and not resident[g] and not k64_ok[g])
            )
        )
    if m >= 16384:
        self_ok = [int(tile_widths[g] == 128) or self_ok[g] for g in range(3)]
    b2f32 = int(m >= 16384)
    nrep2 = 3 if (m >= 2048 and (d // 4) % 96 == 0) else nrep
    return {
        "splits": splits,
        "tile_widths": tuple(tile_widths),
        "resident": resident,
        "k64_ok": k64_ok,
        "nrep": nrep,
        "early2": early2,
        "flagdefer": flagdefer,
        "self_ok": tuple(self_ok),
        "b2f32": b2f32,
        "nrep2": nrep2,
        "m": m,
    }


def route_name(r, permuted=1):
    """A short name of ``_plan``'s route (+ the owned queue's rows per warp and the scaled-partials flag of the owned call)."""
    f = []
    for g in range(3):
        f += [f"g{g}_tw{r['tile_widths'][g]}", f"g{g}_res{r['resident'][g]}"]
        f += [f"g{g}_k64"] if r["k64_ok"][g] else []
        f += [f"g{g}_self"] if r["self_ok"][g] else []
        f += [f"g{g}_split"] if r["splits"][g] > 1 else []
    f += [f"nrep{r['nrep']}", f"nrep2_{r['nrep2']}"] + [
        k for k in ("early2", "flagdefer", "b2f32") if r[k]
    ]
    f += [
        "scaled" if not (permuted == 1 and r["splits"][2] == 1) else "unscaled",
        "rpw2" if r["m"] >= 32768 else "rpw1",
    ]
    return "+".join(f)


def run(
    dx0,
    dxn0,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    amask,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    eps,
    acc_pos,
    acc_vir,
    centres,
    widths,
    windows,
    group_mask,
    env_params,
    model_support,
    pruned=None,
):
    """Run the V17 readout."""
    m, d = x0.shape
    hidden = w_post1.shape[0]
    nread = w_occ0.shape[1]
    groups = w_post1.shape[1] // (4 * w_occ0.shape[0])
    width = groups * 4 * nread
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    pn, pw2, pf_bf16, en, e2, ph, eh, minimum_fused_embedding = _cached_weight_planes(
        (w_node, w_post2, w_post1, w_occ0, w_mom0, w_occ1, w_mom1), eps, stream
    )
    a, c = (torch.empty((2, m, d), dtype=torch.float16, device=x0.device) for _ in range(2))
    ea, ec = (torch.empty((m,), dtype=torch.int32, device=x0.device) for _ in range(2))
    edh = torch.empty((m,), dtype=torch.int32, device=x0.device)
    props = torch.cuda.get_device_properties(x0.device)
    r = _plan(m, d, hidden, width, props.multi_processor_count, props.shared_memory_per_block_optin, props.shared_memory_per_multiprocessor,
              props.max_threads_per_multi_processor)  # fmt: skip
    splits, tile_widths, resident, k64_ok = (
        r["splits"],
        list(r["tile_widths"]),
        r["resident"],
        r["k64_ok"],
    )
    dh = torch.empty((2, m, hidden), dtype=torch.float16, device=x0.device)
    pf = ph
    live_cols = model_support
    permuted = 0
    if pruned is not None:
        pf, eh, live_cols = pruned
        permuted = 1
    tile_live = torch.empty(((m + 63) // 64,), dtype=torch.int32, device=x0.device)
    partn = torch.empty((splits[0], m, d), dtype=torch.float32, device=x0.device)
    part2 = (
        torch.empty((splits[1], m, hidden), dtype=torch.float32, device=x0.device)
        if splits[1] > 1
        else partn
    )
    partf = torch.empty((splits[2], m, width), dtype=torch.float32, device=x0.device)
    tensors = (
        dx0,
        dxn0,
        x0,
        occ.view(m, groups, nread),
        h_pre,
        p2_pre,
        node_pre,
        amask.view(m),
        g_disp,
        g_node,
        g_in0,
    )
    outputs = (
        a,
        c,
        dh,
        pn,
        pw2,
        pf,
        en,
        e2,
        ea,
        ec,
        eh,
        edh,
        minimum_fused_embedding,
        partn,
        part2,
        partf,
        acc_pos,
        acc_vir,
        centres,
        widths,
        windows,
        tile_live,
        group_mask.view(m, groups),
        env_params,
        model_support,
        live_cols,
    )
    args = (
        tuple(from_dlpack(t, assumed_align=16) for t in tensors)
        + (Float32(eps),)
        + tuple(from_dlpack(t, assumed_align=16) for t in outputs)
        + (splits[1], splits[2], *tile_widths, *resident, *k64_ok)
    )
    nrep, early2, flagdefer, self_ok, b2f32, nrep2 = (
        r["nrep"],
        r["early2"],
        r["flagdefer"],
        list(r["self_ok"]),
        r["b2f32"],
        r["nrep2"],
    )
    args = args + (nrep, early2, (d - 1).bit_length(), flagdefer, *self_ok, b2f32, permuted, nrep2)
    codekey = (
        m,
        d,
        hidden,
        nread,
        groups,
        splits,
        tuple(tile_widths),
        resident,
        k64_ok,
        nrep,
        early2,
        flagdefer,
        tuple(self_ok),
        acc_vir.shape[0],
        permuted,
        nrep2,
    )
    codekey = codekey + (tuple((tuple(t.shape), tuple(t.stride())) for t in tensors + outputs),)
    fn = _CODE.get(codekey)
    if fn is None:
        fn = cute.compile(_host, *args, stream)
        _CODE[codekey] = fn
    fn(*args[:-21], stream)
    return partf, edh, eh, not (permuted == 1 and splits[2] == 1)
