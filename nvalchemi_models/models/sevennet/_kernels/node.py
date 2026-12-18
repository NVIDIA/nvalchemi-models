# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node-level elementwise kernels: equivariant gate forward / backward (one launch each).

Buffers are flat block-major (engine/layout.py): block b of a buffer with N rows starts at
N*cum_b and element (n, m, k) is at N*cum_b + (n*d_b + m)*K_b + k.
Thread mapping: one thread per (node, column) of the y-side 0e/0o blocks (scalars + gates);
a gate thread also handles every m-component of its gated channel.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

NT = 256


def _act(fn, cst, a):
    if fn == "silu":
        s = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-a))
        return cutlass.Float32(cst) * a * s, cutlass.Float32(cst) * s * (
            cutlass.Float32(1.0) + a * (cutlass.Float32(1.0) - s)
        )
    if fn != "tanh":
        raise ValueError(f"unsupported gate activation {fn!r}")
    t = cute.math.tanh(a)
    return cutlass.Float32(cst) * t, cutlass.Float32(cst) * (cutlass.Float32(1.0) - t * t)


def _plan(L, yblocks, xblocks):
    """Columns handled by threads: [(y_block, col, kind, info)], kind ∈ {'scalar', 'gate'}."""
    yb = {b.ir: b for b in yblocks}
    xb = {b.ir: b for b in xblocks}
    cols = []
    for s, k in L["scalars"].items():
        a = L["scalar_acts"][s]
        cols.append(("scalar", yb[s], xb[s], k, a["fn"], a["cst"]))
    if L["gated"]:
        ga = L["gate_act"]
        gi = L["gates_ir"]
        k0 = L["scalars"][gi]
        cols.extend(
            (
                "gate",
                yb[gi],
                k0 + gd["gate_off"] - L["scalars"][gi],
                yb[gd["ir"]],
                xb[gd["ir"]],
                gd["mul"],
                ga["fn"],
                ga["cst"],
            )
            for gd in L["gated"]
        )
    return cols


def make_gate(L, yblocks, xblocks, backward=False):
    cols = _plan(L, yblocks, xblocks)
    scal = [c for c in cols if c[0] == "scalar"]
    gats = [c for c in cols if c[0] == "gate"]
    s_w = [c[3] for c in scal]
    g_w = [c[5] for c in gats]
    s_st = [sum(s_w[:i]) for i in range(len(scal))]
    g_st = [sum(s_w) + sum(g_w[:i]) for i in range(len(gats))]
    W = sum(s_w) + sum(g_w)

    @cute.kernel
    def kernel(y: cute.Tensor, gx: cute.Tensor, out: cute.Tensor, N: cutlass.Int32):
        """forward: out = x_next (gx unused); backward: out = grad_y given gx = grad_x_next."""
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = b * NT + tid
        n = i // W
        c = i % W
        if n < N:
            for ci, (_, ybl, xbl, k, fn, cst) in enumerate(scal):
                u = c - s_st[ci]
                if u >= 0:
                    if u < k:
                        yo = N * ybl.cum + n * ybl.K + u
                        xo = N * xbl.cum + n * xbl.K + u
                        f, df = _act(fn, cst, y[yo])
                        if cutlass.const_expr(backward):
                            out[yo] = gx[xo] * df
                        else:
                            out[xo] = f
            for ci, (_, gbl, goff, ybl, xbl, mul, fn, cst) in enumerate(gats):
                u = c - g_st[ci]
                if u >= 0:
                    if u < mul:
                        go = N * gbl.cum + n * gbl.K + goff + u
                        g, dg = _act(fn, cst, y[go])
                        acc = cutlass.Float32(0.0)
                        for m in cutlass.range_constexpr(ybl.d):
                            yo = N * ybl.cum + (n * ybl.d + m) * ybl.K + u
                            xo = N * xbl.cum + (n * xbl.d + m) * xbl.K + u
                            if cutlass.const_expr(backward):
                                gv = gx[xo]
                                out[yo] = gv * g
                                acc = acc + gv * y[yo]
                            else:
                                out[xo] = y[yo] * g
                        if cutlass.const_expr(backward):
                            out[go] = acc * dg

    @cute.jit
    def launch(
        y: cute.Tensor, gx: cute.Tensor, out: cute.Tensor, N: cutlass.Int32, stream: cuda.CUstream
    ):
        kernel(y, gx, out, N).launch(
            stream=stream, grid=[(N * W + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch
