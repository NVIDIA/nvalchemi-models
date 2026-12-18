# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-edge glue kernels (SIMT): geometry, radial-MLP activations + fp16 split, per-edge gradients.

edge_prep   vec → r, û, Y (16), ∂Y/∂û (48), emb (8), ∂emb/∂r (8)            one thread per edge
mlp_act     a, a′ → silu(a), silu′(a)·a′  (fp32 out, used between the two MLP GEMMs)
mlp_split   a2, a2′ → h2 = silu(a2), h2′ = silu′(a2)·a2′, each as packed fp16 hi/lo int32 rows
edge_grad   (∂E/∂r, ∂E/∂û) per edge → ∂E/∂(edge vector)
prep_pair   table mode: vec → r, û, Y, ∂Y/∂û per pair, and Y of both directed edges     one thread per pair
grad_pair   table mode: per-pair (∂E/∂r, ∂E/∂û) → ∂E/∂(edge vector) in input edge order
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

NT = 256


def _sh_terms(T, lmax):
    """[(component, [(coef, a, b, c)])] for every SH component with l ≥ 1 (l = 0 is 1)."""
    out = []
    comp = 1
    for ell in range(1, lmax + 1):
        exps = T[f"sh{ell}_exps"].tolist()
        coef = T[f"sh{ell}_coef"].double().cpu()
        for m in range(2 * ell + 1):
            terms = [
                (float(coef[m, p]), a, b, c) for p, (a, b, c) in enumerate(exps) if coef[m, p] != 0
            ]
            out.append((comp, terms))
            comp += 1
    return out


def _pw(v, n):
    if n == 0:
        return None
    r = v
    for _ in range(n - 1):
        r = r * v
    return r


def _mono(ux, uy, uz, a, b, c):
    f = [x for x in (_pw(ux, a), _pw(uy, b), _pw(uz, c)) if x is not None]
    if not f:
        return cutlass.Float32(1.0)
    r = f[0]
    for x in f[1:]:
        r = r * x
    return r


def make_edge_prep(T, spec):
    terms = _sh_terms(T, spec["lmax"])
    coeffs = [float(c) for c in T["bessel_coeffs"].double().tolist()]
    pref = float(spec["bessel_prefactor"])
    rc = float(spec["cutoff"])
    poly = spec.get("cutoff_kind", "xplor") == "polynomial"
    order = int(spec.get("cutoff_order") or 1)
    pa, pb, pc = (order + 1) * (order + 2) / 2, order * (order + 2), order * (order + 1) / 2
    ron = rc if poly else float(spec["cutoff_on"])
    rc2, ron2 = rc * rc, ron * ron
    den = 0.0 if poly else 1.0 / (rc2 - ron2) ** 3

    @cute.kernel
    def kernel(
        vec: cute.Tensor,
        R: cute.Tensor,
        Uo: cute.Tensor,
        Yo: cute.Tensor,
        Jo: cute.Tensor,
        Eo: cute.Tensor,
        Do: cute.Tensor,
        E: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < E:
            x, y, z = vec[e, 0], vec[e, 1], vec[e, 2]
            r2 = x * x + y * y + z * z
            r = cute.math.sqrt(r2)
            # the canonical route divides by max(r, 1e-12): a zero vector has û = 0 and stays finite
            ir = cutlass.Float32(1.0e12)
            if r > cutlass.Float32(1.0e-12):
                ir = cutlass.Float32(1.0) / r
            ux, uy, uz = x * ir, y * ir, z * ir
            R[e] = r
            Uo[e, 0] = ux
            Uo[e, 1] = uy
            Uo[e, 2] = uz
            Yo[e, 0] = cutlass.Float32(1.0)
            for k in cutlass.range_constexpr(3):
                Jo[e, k] = cutlass.Float32(0.0)
            for comp, tl in terms:
                yv = cutlass.Float32(0.0)
                jv = [cutlass.Float32(0.0)] * 3
                for c, a, b_, cc in tl:
                    ex = (a, b_, cc)
                    yv = yv + cutlass.Float32(c) * _mono(ux, uy, uz, a, b_, cc)
                    for d in cutlass.range_constexpr(3):
                        if ex[d] > 0:
                            de = list(ex)
                            de[d] -= 1
                            jv[d] = jv[d] + cutlass.Float32(c * ex[d]) * _mono(ux, uy, uz, *de)
                Yo[e, comp] = yv
                for d in cutlass.range_constexpr(3):
                    Jo[e, comp * 3 + d] = jv[d]
            # radial cutoff envelope and its derivative
            fc = cutlass.Float32(1.0)
            dfc = cutlass.Float32(0.0)
            if cutlass.const_expr(
                poly
            ):  # polynomial envelope 1 - A x^p + B x^(p+1) - C x^(p+2), x = r / rc
                x = r * cutlass.Float32(1.0 / rc)
                xp1 = cutlass.Float32(1.0)  # x^(p-1)
                for _ in cutlass.range_constexpr(order - 1):
                    xp1 = xp1 * x
                xp = xp1 * x
                fc = (
                    cutlass.Float32(1.0)
                    - cutlass.Float32(pa) * xp
                    + cutlass.Float32(pb) * xp * x
                    - cutlass.Float32(pc) * xp * x * x
                )
                dfc = (
                    cutlass.Float32(-pa * order) * xp1
                    + cutlass.Float32(pb * (order + 1)) * xp
                    - cutlass.Float32(pc * (order + 2)) * xp * x
                ) * cutlass.Float32(1.0 / rc)
            else:  # XPLOR
                if r >= cutlass.Float32(ron):
                    a_ = cutlass.Float32(rc2) - r2
                    b2 = (
                        cutlass.Float32(rc2)
                        + cutlass.Float32(2.0) * r2
                        - cutlass.Float32(3.0 * ron2)
                    )
                    fc = a_ * a_ * b2 * cutlass.Float32(den)
                    dfc = (
                        cutlass.Float32(-4.0) * r * a_ * b2 + a_ * a_ * cutlass.Float32(4.0) * r
                    ) * cutlass.Float32(den)
            if r >= cutlass.Float32(rc):  # edges at or beyond the cutoff contribute nothing
                fc = cutlass.Float32(0.0)
                dfc = cutlass.Float32(0.0)
            for n in cutlass.range_constexpr(len(coeffs)):
                cr = cutlass.Float32(coeffs[n]) * r
                s = cute.math.sin(cr)
                co = cute.math.cos(cr)
                bes = cutlass.Float32(pref) * s * ir
                dbes = cutlass.Float32(pref) * (cutlass.Float32(coeffs[n]) * co * r - s) * ir * ir
                if r <= cutlass.Float32(1.0e-12):  # sin(c r) / r -> c, with zero slope
                    bes = cutlass.Float32(pref * coeffs[n])
                    dbes = cutlass.Float32(0.0)
                Eo[e, n] = bes * fc
                Do[e, n] = dbes * fc + bes * dfc

    @cute.jit
    def launch(
        vec: cute.Tensor,
        R: cute.Tensor,
        Uo: cute.Tensor,
        Yo: cute.Tensor,
        Jo: cute.Tensor,
        Eo: cute.Tensor,
        Do: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(vec, R, Uo, Yo, Jo, Eo, Do, E).launch(
            stream=stream, grid=[(E + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_edge_prep_pair(T, spec):
    """Table mode, one thread per pair: the canonical edge's vector (input order, row ``oc``) → r, û, Y (16)
    and ∂Y/∂û (48) of the pair, plus Y of both directed edges at their sorted positions ``eidx`` for the
    forward. The reverse edge's vector is the exact negative, so its Y is (−1)^l Y bit for bit. No radial
    basis: the tables take r directly."""
    terms = _sh_terms(T, spec["lmax"])
    odd = {}
    comp = 1
    for ell in range(1, spec["lmax"] + 1):
        for _ in range(2 * ell + 1):
            odd[comp] = ell % 2 == 1
            comp += 1

    @cute.kernel
    def kernel(
        vec: cute.Tensor,
        oc: cute.Tensor,
        eidx: cute.Tensor,
        R: cute.Tensor,
        Uo: cute.Tensor,
        Yo: cute.Tensor,
        Jo: cute.Tensor,
        Ye: cute.Tensor,
        P: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < P:
            o = oc[e]
            x, y, z = vec[o, 0], vec[o, 1], vec[o, 2]
            r2 = x * x + y * y + z * z
            r = cute.math.sqrt(r2)
            ir = cutlass.Float32(1.0e12)
            if r > cutlass.Float32(1.0e-12):
                ir = cutlass.Float32(1.0) / r
            ux, uy, uz = x * ir, y * ir, z * ir
            R[e] = r
            Uo[e, 0] = ux
            Uo[e, 1] = uy
            Uo[e, 2] = uz
            e0 = eidx[e, 0]
            e1 = eidx[e, 1]
            Yo[e, 0] = cutlass.Float32(1.0)
            Ye[e0, 0] = cutlass.Float32(1.0)
            Ye[e1, 0] = cutlass.Float32(1.0)
            for k in cutlass.range_constexpr(3):
                Jo[e, k] = cutlass.Float32(0.0)
            for comp, tl in terms:
                yv = cutlass.Float32(0.0)
                jv = [cutlass.Float32(0.0)] * 3
                for c, a, b_, cc in tl:
                    ex = (a, b_, cc)
                    yv = yv + cutlass.Float32(c) * _mono(ux, uy, uz, a, b_, cc)
                    for d in cutlass.range_constexpr(3):
                        if ex[d] > 0:
                            de = list(ex)
                            de[d] -= 1
                            jv[d] = jv[d] + cutlass.Float32(c * ex[d]) * _mono(ux, uy, uz, *de)
                Yo[e, comp] = yv
                Ye[e0, comp] = yv
                Ye[e1, comp] = -yv if odd[comp] else yv
                for d in cutlass.range_constexpr(3):
                    Jo[e, comp * 3 + d] = jv[d]

    @cute.jit
    def launch(
        vec: cute.Tensor,
        oc: cute.Tensor,
        eidx: cute.Tensor,
        R: cute.Tensor,
        Uo: cute.Tensor,
        Yo: cute.Tensor,
        Jo: cute.Tensor,
        Ye: cute.Tensor,
        P: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(vec, oc, eidx, R, Uo, Yo, Jo, Ye, P).launch(
            stream=stream, grid=[(P + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_edge_prep64(T, spec):
    """make_edge_prep for fp64 edge vectors (accurate mode): r, û, the XPLOR cutoff and the Bessel basis
    with its r-derivative are evaluated in fp64 from the unrounded vector, so the fp32 rounding of the
    vector does not shift every radial function coherently along d/dr; Y and ∂Y/∂û come from the
    once-rounded unit vector. Y and J are fp32; R, U, emb and demb take the dtype of their buffers (fp64
    in accurate mode)."""
    terms = _sh_terms(T, spec["lmax"])
    coeffs = [float(c) for c in T["bessel_coeffs"].double().tolist()]
    pref = float(spec["bessel_prefactor"])
    rc = float(spec["cutoff"])
    poly = spec.get("cutoff_kind", "xplor") == "polynomial"
    order = int(spec.get("cutoff_order") or 1)
    pa, pb, pc = (order + 1) * (order + 2) / 2, order * (order + 2), order * (order + 1) / 2
    ron = rc if poly else float(spec["cutoff_on"])
    rc2, ron2 = rc * rc, ron * ron
    den = 0.0 if poly else 1.0 / (rc2 - ron2) ** 3
    F64 = cutlass.Float64

    @cute.kernel
    def kernel(
        vec: cute.Tensor,
        R: cute.Tensor,
        Uo: cute.Tensor,
        Yo: cute.Tensor,
        Jo: cute.Tensor,
        Eo: cute.Tensor,
        Do: cute.Tensor,
        E: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < E:
            x, y, z = vec[e, 0], vec[e, 1], vec[e, 2]
            r2 = x * x + y * y + z * z
            r = cute.math.sqrt(r2)
            ir = F64(1.0e12)  # as make_edge_prep: the canonical clamp of a zero vector
            if r > F64(1.0e-12):
                ir = F64(1.0) / r
            ux, uy, uz = cutlass.Float32(x * ir), cutlass.Float32(y * ir), cutlass.Float32(z * ir)
            R[e] = R.element_type(r)
            Uo[e, 0] = Uo.element_type(x * ir)
            Uo[e, 1] = Uo.element_type(y * ir)
            Uo[e, 2] = Uo.element_type(z * ir)
            Yo[e, 0] = cutlass.Float32(1.0)
            for k in cutlass.range_constexpr(3):
                Jo[e, k] = cutlass.Float32(0.0)
            for comp, tl in terms:
                yv = cutlass.Float32(0.0)
                jv = [cutlass.Float32(0.0)] * 3
                for c, a, b_, cc in tl:
                    ex = (a, b_, cc)
                    yv = yv + cutlass.Float32(c) * _mono(ux, uy, uz, a, b_, cc)
                    for d in cutlass.range_constexpr(3):
                        if ex[d] > 0:
                            de = list(ex)
                            de[d] -= 1
                            jv[d] = jv[d] + cutlass.Float32(c * ex[d]) * _mono(ux, uy, uz, *de)
                Yo[e, comp] = yv
                for d in cutlass.range_constexpr(3):
                    Jo[e, comp * 3 + d] = jv[d]
            fc = F64(1.0)
            dfc = F64(0.0)
            if cutlass.const_expr(
                poly
            ):  # polynomial envelope 1 - A x^p + B x^(p+1) - C x^(p+2), x = r / rc
                x = r * F64(1.0 / rc)
                xp1 = F64(1.0)  # x^(p-1)
                for _ in cutlass.range_constexpr(order - 1):
                    xp1 = xp1 * x
                xp = xp1 * x
                fc = F64(1.0) - F64(pa) * xp + F64(pb) * xp * x - F64(pc) * xp * x * x
                dfc = (
                    F64(-pa * order) * xp1
                    + F64(pb * (order + 1)) * xp
                    - F64(pc * (order + 2)) * xp * x
                ) * F64(1.0 / rc)
            else:  # XPLOR
                if r >= F64(ron):
                    a_ = F64(rc2) - r2
                    b2 = F64(rc2) + F64(2.0) * r2 - F64(3.0 * ron2)
                    fc = a_ * a_ * b2 * F64(den)
                    dfc = (F64(-4.0) * r * a_ * b2 + a_ * a_ * F64(4.0) * r) * F64(den)
            if r >= F64(rc):  # edges at or beyond the cutoff contribute nothing
                fc = F64(0.0)
                dfc = F64(0.0)
            for n in cutlass.range_constexpr(len(coeffs)):
                cr = F64(coeffs[n]) * r
                s = cute.math.sin(cr)
                co = cute.math.cos(cr)
                bes = F64(pref) * s * ir
                dbes = F64(pref) * (F64(coeffs[n]) * co * r - s) * ir * ir
                if r <= F64(1.0e-12):
                    bes = F64(pref * coeffs[n])
                    dbes = F64(0.0)
                Eo[e, n] = Eo.element_type(bes * fc)
                Do[e, n] = Do.element_type(dbes * fc + bes * dfc)

    @cute.jit
    def launch(
        vec: cute.Tensor,
        R: cute.Tensor,
        Uo: cute.Tensor,
        Yo: cute.Tensor,
        Jo: cute.Tensor,
        Eo: cute.Tensor,
        Do: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(vec, R, Uo, Yo, Jo, Eo, Do, E).launch(
            stream=stream, grid=[(E + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def _silu_parts(a):
    s = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-a))
    return a * s, s * (cutlass.Float32(1.0) + a * (cutlass.Float32(1.0) - s))


def make_mlp_act():
    """In place on X [2, M] (rows: a, a′): X[0] ← silu(a), X[1] ← silu′(a)·a′."""

    @cute.kernel
    def kernel(A: cute.Tensor, Ap: cute.Tensor, n: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = b * NT + tid
        if i < n:
            a = A[i]
            h, dh = _silu_parts(a)
            A[i] = h
            Ap[i] = dh * Ap[i]

    @cute.jit
    def launch(A: cute.Tensor, Ap: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):
        kernel(A, Ap, n).launch(stream=stream, grid=[(n + NT - 1) // NT, 1, 1], block=[NT, 1, 1])

    return launch


def split_pair(x0, x1):
    """fp32 pair -> (hi, lo) packed f16 pairs (x0 in the low half): hi = f16(x) rounded to nearest
    even, lo = f16(x - hi), so hi + lo carries ~22 bits of x."""
    hi = cute.make_rmem_tensor((2,), cutlass.Float16)
    lo = cute.make_rmem_tensor((2,), cutlass.Float16)
    for i, x in enumerate((x0, x1)):
        hi[i] = cutlass.Float16(x)
        lo[i] = cutlass.Float16(x - cutlass.Float32(hi[i]))
    return cute.recast_tensor(hi, cutlass.Int32)[0], cute.recast_tensor(lo, cutlass.Int32)[0]


def make_mlp_split(with_grad=True):
    """A2, A2′ [E, 64] fp32 → H [E, 64] int32 (32 hi pairs | 32 lo pairs), H′ likewise."""

    @cute.kernel
    def kernel(A: cute.Tensor, Ap: cute.Tensor, H: cute.Tensor, Hp: cute.Tensor, E: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = b * NT + tid  # one thread per (edge, k pair)
        e = i // 32
        k = i % 32
        if e < E:
            a0 = A[e, 2 * k]
            a1 = A[e, 2 * k + 1]
            h0, d0 = _silu_parts(a0)
            h1, d1 = _silu_parts(a1)
            hi, lo = split_pair(h0, h1)
            H[e, k] = hi
            H[e, 32 + k] = lo
            if with_grad:
                p0 = d0 * Ap[e, 2 * k]
                p1 = d1 * Ap[e, 2 * k + 1]
                hi2, lo2 = split_pair(p0, p1)
                Hp[e, k] = hi2
                Hp[e, 32 + k] = lo2

    @cute.jit
    def launch(
        A: cute.Tensor,
        Ap: cute.Tensor,
        H: cute.Tensor,
        Hp: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(A, Ap, H, Hp, E).launch(
            stream=stream, grid=[(E * 32 + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_mlp_split3():
    """Like make_mlp_split, but rows in the radial-GEMM operand layout: H [E, 96] int32 = fp16
    [lo | hi | hi] (kernels/radial_gemm.py), H′ likewise."""

    @cute.kernel
    def kernel(A: cute.Tensor, Ap: cute.Tensor, H: cute.Tensor, Hp: cute.Tensor, E: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = b * NT + tid  # one thread per (edge, k pair)
        e = i // 32
        k = i % 32
        if e < E:
            a0 = A[e, 2 * k]
            a1 = A[e, 2 * k + 1]
            h0, d0 = _silu_parts(a0)
            h1, d1 = _silu_parts(a1)
            hi, lo = split_pair(h0, h1)
            H[e, k] = lo
            H[e, 32 + k] = hi
            H[e, 64 + k] = hi
            p0 = d0 * Ap[e, 2 * k]
            p1 = d1 * Ap[e, 2 * k + 1]
            hi2, lo2 = split_pair(p0, p1)
            Hp[e, k] = lo2
            Hp[e, 32 + k] = hi2
            Hp[e, 64 + k] = hi2

    @cute.jit
    def launch(
        A: cute.Tensor,
        Ap: cute.Tensor,
        H: cute.Tensor,
        Hp: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(A, Ap, H, Hp, E).launch(
            stream=stream, grid=[(E * 32 + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def _bf16x3(v):
    """FP32 → three round-to-nearest BF16 pieces (big, small, tiny) with v ≈ big + small + tiny."""
    big = v.to(cutlass.BFloat16)
    r1 = v - big.to(cutlass.Float32)
    small = r1.to(cutlass.BFloat16)
    tiny = (r1 - small.to(cutlass.Float32)).to(cutlass.BFloat16)
    return big, small, tiny


def make_mlp_split6():
    """Like make_mlp_split3, for the BF16x6 radial GEMM: H [E, 384] bf16 =
    [tiny | small | big | small | big | big] of h2 (64 each), H′ likewise; paired with B rows
    [w_big | w_small | w_tiny | w_big | w_small | w_big] (kernels/radial_gemm.py), the six products
    with piece indices i + j ≤ 2 accumulate smallest first."""

    @cute.kernel
    def kernel(A: cute.Tensor, Ap: cute.Tensor, H: cute.Tensor, Hp: cute.Tensor, E: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = b * NT + tid  # one thread per (edge, k)
        e = i // 64
        k = i % 64
        if e < E:
            a = A[e, k]
            h, d = _silu_parts(a)
            big, small, tiny = _bf16x3(h)
            H[e, k] = tiny
            H[e, 64 + k] = small
            H[e, 128 + k] = big
            H[e, 192 + k] = small
            H[e, 256 + k] = big
            H[e, 320 + k] = big
            big2, small2, tiny2 = _bf16x3(d * Ap[e, k])
            Hp[e, k] = tiny2
            Hp[e, 64 + k] = small2
            Hp[e, 128 + k] = big2
            Hp[e, 192 + k] = small2
            Hp[e, 256 + k] = big2
            Hp[e, 320 + k] = big2

    @cute.jit
    def launch(
        A: cute.Tensor,
        Ap: cute.Tensor,
        H: cute.Tensor,
        Hp: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(A, Ap, H, Hp, E).launch(
            stream=stream, grid=[(E * 64 + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_edge_grad(f64=False):
    """fr [E,4] = (∂E/∂r, ∂E/∂û) per edge → G [E,3] = ∂E/∂(edge vector) = ∂E/∂r û + (I - û ûᵀ) ∂E/∂û / r.

    f64: U, R, fr and G in fp64 (accurate mode); otherwise fp32 arithmetic (fr may be fp64)."""

    @cute.kernel
    def kernel(fr: cute.Tensor, U: cute.Tensor, R: cute.Tensor, G: cute.Tensor, E: cutlass.Int32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < E:
            FT = cutlass.Float64 if f64 else cutlass.Float32
            gr = FT(fr[e, 0])
            ux, uy, uz = FT(U[e, 0]), FT(U[e, 1]), FT(U[e, 2])
            gx, gy, gz = FT(fr[e, 1]), FT(fr[e, 2]), FT(fr[e, 3])
            ir = FT(1.0e12)  # the canonical clamp: d û / d vec = 1e12 at a zero vector
            if FT(R[e]) > FT(1.0e-12):
                ir = FT(1.0) / FT(R[e])
            dot = gx * ux + gy * uy + gz * uz
            G[e, 0] = gr * ux + (gx - dot * ux) * ir
            G[e, 1] = gr * uy + (gy - dot * uy) * ir
            G[e, 2] = gr * uz + (gz - dot * uz) * ir

    @cute.jit
    def launch(
        fr: cute.Tensor,
        U: cute.Tensor,
        R: cute.Tensor,
        G: cute.Tensor,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(fr, U, R, G, E).launch(
            stream=stream, grid=[(E + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_edge_grad_pair():
    """Table mode: fr [P,4] = (∂E/∂r, ∂E/∂û) of each pair (both directions combined on the canonical edge)
    → G [E,3] in input edge order: the canonical edge (row ``oc``) gets the pair's gradient, the reverse
    edge (row ``orv``) zero. Every input row belongs to one pair, so G needs no initialization."""

    @cute.kernel
    def kernel(
        fr: cute.Tensor,
        U: cute.Tensor,
        R: cute.Tensor,
        oc: cute.Tensor,
        orv: cute.Tensor,
        G: cute.Tensor,
        P: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < P:
            gr = cutlass.Float32(fr[e, 0])
            ux, uy, uz = U[e, 0], U[e, 1], U[e, 2]
            gx, gy, gz = (
                cutlass.Float32(fr[e, 1]),
                cutlass.Float32(fr[e, 2]),
                cutlass.Float32(fr[e, 3]),
            )
            ir = cutlass.Float32(1.0e12)
            if R[e] > cutlass.Float32(1.0e-12):
                ir = cutlass.Float32(1.0) / R[e]
            dot = gx * ux + gy * uy + gz * uz
            o = oc[e]
            v = orv[e]
            G[o, 0] = gr * ux + (gx - dot * ux) * ir
            G[o, 1] = gr * uy + (gy - dot * uy) * ir
            G[o, 2] = gr * uz + (gz - dot * uz) * ir
            for k in cutlass.range_constexpr(3):
                G[v, k] = cutlass.Float32(0.0)

    @cute.jit
    def launch(
        fr: cute.Tensor,
        U: cute.Tensor,
        R: cute.Tensor,
        oc: cute.Tensor,
        orv: cute.Tensor,
        G: cute.Tensor,
        P: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(fr, U, R, oc, orv, G, P).launch(
            stream=stream, grid=[(P + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_table_locate(n_layers):
    """Table mode, one thread per pair: every layer's table row q, t and 1/h of the pair's distance R, as
    ``radial_table.TableSet.locate`` (bit for bit for finite distances): ``lp`` [layers, ≥3P] holds (q as a
    float, t, 1/h) per pair, and ``qe`` / ``te`` [layers, ≥E] q and t at both directed edges' sorted
    positions ``eidx``. Entries past 3P in ``lp`` are zeroed and entries [E, Ep) of ``qe`` / ``te`` get
    pair 0's values (the padding the per-layer rows are aligned with). S segments share their inner
    boundaries ``inner`` [S - 1] across layers; ``cut`` [1] is the cutoff."""
    NL = int(n_layers)

    @cute.kernel
    def kernel(
        R: cute.Tensor,
        eidx: cute.Tensor,
        inner: cute.Tensor,
        r0: cute.Tensor,
        ih: cute.Tensor,
        start: cute.Tensor,
        nmax: cute.Tensor,
        zero: cute.Tensor,
        cut: cute.Tensor,
        qe: cute.Tensor,
        te: cute.Tensor,
        lp: cute.Tensor,
        P: cutlass.Int32,
        S1: cutlass.Int32,
        E: cutlass.Int32,
        Ep: cutlass.Int32,
        LP: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        e = b * NT + tid
        if e < P:
            r = R[e]
            s = cutlass.Int32(0)
            for k in cutlass.range(S1):
                if r >= inner[k]:
                    s = s + 1
            inside = r < cut[0]
            e0 = eidx[e, 0]
            e1 = eidx[e, 1]
            for li in cutlass.range_constexpr(NL):
                h = ih[li, s]
                x = (r - r0[li, s]) * h
                i = cute.math.floor(x)
                nm = nmax[li, s]
                if i > nm:
                    i = nm
                if i < cutlass.Float32(0.0):
                    i = cutlass.Float32(0.0)
                t = x - i
                if t < cutlass.Float32(0.0):
                    t = cutlass.Float32(0.0)
                if t > cutlass.Float32(1.0):
                    t = cutlass.Float32(1.0)
                q = start[li, s] + cutlass.Int32(i)
                if not inside:
                    q = zero[li]
                    t = cutlass.Float32(0.0)
                lp[li, 3 * e] = cutlass.Float32(q)
                lp[li, 3 * e + 1] = t
                lp[li, 3 * e + 2] = h
                qe[li, e0] = q
                qe[li, e1] = q
                te[li, e0] = t
                te[li, e1] = t
                if e == 0:
                    for j in cutlass.range(E, Ep):
                        qe[li, j] = q
                        te[li, j] = t
                    for j in cutlass.range(3 * P, LP):
                        lp[li, j] = cutlass.Float32(0.0)

    @cute.jit
    def launch(
        R: cute.Tensor,
        eidx: cute.Tensor,
        inner: cute.Tensor,
        r0: cute.Tensor,
        ih: cute.Tensor,
        start: cute.Tensor,
        nmax: cute.Tensor,
        zero: cute.Tensor,
        cut: cute.Tensor,
        qe: cute.Tensor,
        te: cute.Tensor,
        lp: cute.Tensor,
        P: cutlass.Int32,
        S1: cutlass.Int32,
        E: cutlass.Int32,
        Ep: cutlass.Int32,
        LP: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(R, eidx, inner, r0, ih, start, nmax, zero, cut, qe, te, lp, P, S1, E, Ep, LP).launch(
            stream=stream, grid=[(P + NT - 1) // NT, 1, 1], block=[NT, 1, 1]
        )

    return launch
