# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The position frame's own kernels (backends/cute/direct.py): edge vectors from positions, and forces
and stress from the per-edge energy gradients, each in one launch instead of a chain of small ops.

- ``make_edge_vectors``: v = r_sender - r_receiver - shift @ cell in float64, with the shift term
  formed per component as (s0 c0k + s1 c1k) + s2 c2k; an edge and its reverse image stay exactly
  opposite (every operation is sign-symmetric).
- ``make_force_scatter``: total[receiver] += g, total[sender] -= g in float64 atomics.
- ``make_frame_finalize``: forces rounded to float32, and stress = sym(virial) / |volume| per system
  (zero with no periodic direction).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

NT = 128

# shift modes of make_edge_vectors
NO_SHIFTS, CARTESIAN, ONE_CELL, CELLS = 0, 1, 2, 3


def make_edge_vectors(mode):
    """v64 [E,3] float64 of every edge. ``shifts`` [E,3] (any dtype) are lattice
    offsets (ONE_CELL: the cell of system 0; CELLS: of system ``esys[e]``), Cartesian displacements
    (CARTESIAN) or unused (NO_SHIFTS); ``cell`` [B,9] any float dtype."""
    MODE = int(mode)

    @cute.kernel
    def kernel(
        p: cute.Tensor,
        cell: cute.Tensor,
        shifts: cute.Tensor,
        sender: cute.Tensor,
        receiver: cute.Tensor,
        esys: cute.Tensor,
        v64: cute.Tensor,
        E: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < E:
            a = cutlass.Int32(sender[e])
            c = cutlass.Int32(receiver[e])
            d = [cutlass.Float64(p[a, k]) - cutlass.Float64(p[c, k]) for k in range(3)]
            if cutlass.const_expr(MODE == CARTESIAN):
                d = [d[k] - cutlass.Float64(shifts[e, k]) for k in range(3)]
            if cutlass.const_expr(MODE == ONE_CELL or MODE == CELLS):
                sy = cutlass.Int32(0)
                if cutlass.const_expr(MODE == CELLS):
                    sy = cutlass.Int32(esys[e])
                s = [cutlass.Float64(shifts[e, k]) for k in range(3)]
                for k in cutlass.range_constexpr(3):
                    t0 = s[0] * cutlass.Float64(cell[sy, k])
                    t1 = s[1] * cutlass.Float64(cell[sy, 3 + k])
                    t2 = s[2] * cutlass.Float64(cell[sy, 6 + k])
                    d[k] = d[k] - ((t0 + t1) + t2)
            for k in cutlass.range_constexpr(3):
                v64[e, k] = d[k]

    @cute.jit
    def launch(
        p: cute.Tensor,
        cell: cute.Tensor,
        shifts: cute.Tensor,
        sender: cute.Tensor,
        receiver: cute.Tensor,
        esys: cute.Tensor,
        v64: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(p, cell, shifts, sender, receiver, esys, v64, E).launch(
            stream=stream, grid=[(E + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_force_scatter():
    """total [N,3] float64 (zeroed) += the per-edge gradient g [E,3] at the receiver, -= at the sender."""

    @cute.kernel
    def kernel(
        g: cute.Tensor,
        sender: cute.Tensor,
        receiver: cute.Tensor,
        total: cute.Tensor,
        E: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < E:
            a = cutlass.Int32(sender[e])
            c = cutlass.Int32(receiver[e])
            for k in cutlass.range_constexpr(3):
                v = cutlass.Float64(g[e, k])
                cute.arch.atomic_add(total.iterator + (c * 3 + k), v)
                cute.arch.atomic_add(total.iterator + (a * 3 + k), -v)

    @cute.jit
    def launch(
        g: cute.Tensor,
        sender: cute.Tensor,
        receiver: cute.Tensor,
        total: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(g, sender, receiver, total, E).launch(
            stream=stream, grid=[(E + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_frame_finalize(pbc_flags):
    """forces [N,3] float32 from total [N,3] float64, and for every system b < B: stress[b] =
    (V + Vᵀ) / 2 / |(c0 × c1) · c2| as float32 from the virial V [B,9] float64 and the cell [B,9];
    with ``pbc_flags`` ([B,3] uint8 PBC flags read), systems without a periodic direction get zero
    stress (unit volume)."""
    PBC = bool(pbc_flags)

    @cute.kernel
    def kernel(
        total: cute.Tensor,
        forces: cute.Tensor,
        virial: cute.Tensor,
        cell: cute.Tensor,
        pbc: cute.Tensor,
        stress: cute.Tensor,
        N: cutlass.Int32,
        B: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = b * NT + tid
        if i < N:
            for k in cutlass.range_constexpr(3):
                forces[i, k] = cutlass.Float32(total[i, k])
        if i < B:
            c = [cutlass.Float64(cell[i, k]) for k in range(9)]
            x0 = c[1] * c[5] - c[2] * c[4]
            x1 = c[2] * c[3] - c[0] * c[5]
            x2 = c[0] * c[4] - c[1] * c[3]
            vol = (x0 * c[6] + x1 * c[7]) + x2 * c[8]
            if vol < cutlass.Float64(0.0):
                vol = -vol
            scale = cutlass.Float64(1.0)
            if cutlass.const_expr(PBC):
                n_periodic = (
                    cutlass.Int32(pbc[i, 0]) + cutlass.Int32(pbc[i, 1]) + cutlass.Int32(pbc[i, 2])
                )
                if n_periodic == 0:
                    vol = cutlass.Float64(1.0)
                    scale = cutlass.Float64(0.0)
            for r in cutlass.range_constexpr(3):
                for q in cutlass.range_constexpr(3):
                    v = (virial[i, 3 * r + q] + virial[i, 3 * q + r]) * cutlass.Float64(0.5)
                    stress[i, 3 * r + q] = cutlass.Float32((v * scale) / vol)

    @cute.jit
    def launch(
        total: cute.Tensor,
        forces: cute.Tensor,
        virial: cute.Tensor,
        cell: cute.Tensor,
        pbc: cute.Tensor,
        stress: cute.Tensor,
        N: cutlass.Int32,
        B: cutlass.Int32,
        n: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(total, forces, virial, cell, pbc, stress, N, B).launch(
            stream=stream, grid=[(n + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch
