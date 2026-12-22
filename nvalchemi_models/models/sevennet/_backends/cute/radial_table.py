# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Radial weights from cubic Hermite tables, evaluated inside the lean convolution kernels.

Each interaction's radial weights W(r) = silu(silu(basis(r) w0) w1) w2 depend only on the edge length. Instead of
evaluating the MLP and a [pairs, n_w] GEMM for every pair, the weights are tabulated once per model: the range
[0, cutoff) is split into equal segments (plus a boundary at the XPLOR onset, where the envelope's second
derivative jumps), and each segment gets the smallest number of equal intervals whose cubic Hermite interpolant
(exact values and derivatives at the knots) meets ``tol`` relative to each column's largest |W|, for the value and
for 0.1 Angstrom times the derivative, at a quarter, half and three quarters of every interval. The counts are
powers of two, then 5/8, 3/4 or 7/8 of the first passing one, capped at 4,096 per segment.

The coefficients of interval q, column c are stored as one fp32 quadruple (a, b, c, d) at ``(q * n_w + c) * 4`` (one
16-byte load), ``W(r) = a + t (b + t (c + t d))`` with ``t`` in [0, 1) and ``dW/dr = (b + t (2 c + 3 t d)) / h``; a
final zero row serves edges at or beyond the cutoff.
The rows a layer's typical bonds touch fit the L2 cache, so the kernels read 16 bytes per weight from L2 instead of
a materialised weight (and its derivative) from DRAM, and no per-pair weight buffer exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ("RadialTable", "TableSet", "build_radial_tables", "locate")

_DT = torch.float64
_TS = (0.25, 0.5, 0.75)
_MAX_INTERVALS = 4096


@dataclass
class RadialTable:
    """One layer's table. ``planes``: [rows + 1, n_w, 4] fp32 (the last row is zero); segment arrays fp32/int32."""

    planes: torch.Tensor
    bounds: torch.Tensor  # [S + 1] segment boundaries
    r0: torch.Tensor  # [S] segment starts
    inv_h: torch.Tensor  # [S] 1 / interval length
    start: torch.Tensor  # [S] first row of the segment
    n: torch.Tensor  # [S] intervals of the segment
    rows: int
    cutoff: float
    max_error: float  # the largest sampled error of the search (relative to column max)

    @property
    def flat(self) -> torch.Tensor:
        """The coefficients as one flat fp32 buffer (the kernels load 16 bytes per weight)."""
        return self.planes.view(-1)

    @property
    def zero_row(self) -> int:
        return self.rows


def _basis(spec, coeffs, r):
    """Bessel x cutoff envelope and its d/dr, [n, 8] each, fp64 (the engine's edge prep in exact arithmetic)."""
    rr = r.clamp_min(1e-8)
    cr = coeffs[None] * rr[:, None]
    s, c = torch.sin(cr), torch.cos(cr)
    pref = spec["bessel_prefactor"]
    bes = pref * s / rr[:, None]
    dbes = pref * (coeffs[None] * c * rr[:, None] - s) / (rr[:, None] ** 2)
    rc = spec["cutoff"]
    if spec["cutoff_kind"] == "polynomial":
        p = spec["cutoff_order"]
        x = r / rc
        pa, pb, pc = (p + 1.0) * (p + 2.0) / 2.0, p * (p + 2.0), p * (p + 1.0) / 2.0
        f = 1.0 - pa * x**p + pb * x ** (p + 1) - pc * x ** (p + 2)
        df = (-pa * p * x ** (p - 1) + pb * (p + 1) * x**p - pc * (p + 2) * x ** (p + 1)) / rc
    else:
        ron = spec["cutoff_on"]
        rc2, ron2, r2 = rc * rc, ron * ron, r * r
        den = (rc2 - ron2) ** 3
        a = rc2 - r2
        b = rc2 + 2 * r2 - 3 * ron2
        inside = r < ron
        f = torch.where(inside, torch.ones_like(r), a * a * b / den)
        df = torch.where(inside, torch.zeros_like(r), (-4 * r * a * b + a * a * 4 * r) / den)
    beyond = r >= rc
    f = torch.where(beyond, torch.zeros_like(f), f)
    df = torch.where(beyond, torch.zeros_like(df), df)
    return bes * f[:, None], dbes * f[:, None] + bes * df[:, None]


def _silu(x):
    s = torch.sigmoid(x)
    return x * s, s * (1 + x * (1 - s))


class _Radial:
    """W(r) and dW/dr of one layer in fp64, [n, n_w]."""

    def __init__(self, spec, coeffs, w0, w1, w2):
        self.spec, self.coeffs, self.w0, self.w1, self.w2 = spec, coeffs, w0, w1, w2

    def __call__(self, r):
        e, de = _basis(self.spec, self.coeffs, r)
        a, da = e @ self.w0, de @ self.w0
        h, g = _silu(a)
        dh = g * da
        a2, da2 = h @ self.w1, dh @ self.w1
        h2, g2 = _silu(a2)
        dh2 = g2 * da2
        return h2 @ self.w2, dh2 @ self.w2


def _hermite(y0, y1, d0, d1):
    """Cubic coefficients on t in [0, 1] from end values and end slopes (slopes already times h)."""
    return y0, d0, 3 * (y1 - y0) - 2 * d0 - d1, 2 * (y0 - y1) + d0 + d1


def _segment_error(f, a, b, n, colmax):
    h = (b - a) / n
    dev = colmax.device
    k = torch.arange(n + 1, device=dev, dtype=_DT)
    y, d = f(a + k * h)
    ts = torch.tensor(_TS, device=dev, dtype=_DT)
    rt = (a + (torch.arange(n, device=dev, dtype=_DT)[:, None] + ts[None]) * h).reshape(-1)
    yt, dt = f(rt)
    ca, cb, cc, cd = (
        z.repeat_interleave(len(_TS), 0) for z in _hermite(y[:-1], y[1:], d[:-1] * h, d[1:] * h)
    )
    t = ts.repeat(n)[:, None]
    yi = ca + t * (cb + t * (cc + t * cd))
    di = (cb + t * (2 * cc + 3 * t * cd)) / h
    err = torch.maximum((yi - yt).abs(), 0.1 * (di - dt).abs()) / colmax[None]
    return float(err.max())


def _intervals(f, a, b, colmax, tol):
    n, last_fail = 1, 0
    while True:
        err = _segment_error(f, a, b, n, colmax)
        if err <= tol or n >= _MAX_INTERVALS:
            break
        last_fail = n
        n *= 2
    best, best_err = n, err
    for frac in (5 / 8, 3 / 4, 7 / 8):
        m = int(n * frac)
        if m <= last_fail or m >= best:
            continue
        e = _segment_error(f, a, b, m, colmax)
        if e <= tol:
            best, best_err = m, e
            break
    return best, best_err


def build_radial_tables(spec, tensors, layouts, device, tol=1e-7, n_segments=32):
    """Tables of every layer, columns in the kernels' order (``lay.w2_perm``), unscaled weights."""
    coeffs = tensors["bessel_coeffs"].to(device, _DT)
    rc = float(spec["cutoff"])
    bounds = [rc * i / n_segments for i in range(n_segments + 1)]
    if spec["cutoff_kind"] != "polynomial" and spec.get("cutoff_on") is not None:
        ron = float(spec["cutoff_on"])
        if 0.0 < ron < rc and min(abs(ron - x) for x in bounds) > 1e-9:
            bounds = sorted(bounds + [ron])
    tables = []
    for lay in layouts:
        t = lay.t
        w0 = tensors[f"L{t}.mlp.w0"].to(device, _DT)
        w1 = tensors[f"L{t}.mlp.w1"].to(device, _DT)
        w2 = tensors[f"L{t}.mlp.w2"].to(device, _DT)[:, lay.w2_perm.to(device)].contiguous()
        f = _Radial(spec, coeffs, w0, w1, w2)
        ys, _ = f(torch.linspace(min(0.5, rc / 2), rc * (1 - 1e-9), 600, device=device, dtype=_DT))
        colmax = ys.abs().max(0).values
        colmax = torch.clamp(colmax, min=1e-6 * float(colmax.max()))
        counts, worst = [], 0.0
        for a, b in zip(bounds[:-1], bounds[1:]):
            n, e = _intervals(f, a, b, colmax, tol)
            counts.append(n)
            worst = max(worst, e)
        rows = sum(counts)
        n_w = w2.shape[1]
        planes = torch.zeros(rows + 1, n_w, 4, device=device, dtype=torch.float32)
        q = 0
        for (a, b), n in zip(zip(bounds[:-1], bounds[1:]), counts):
            h = (b - a) / n
            k = torch.arange(n + 1, device=device, dtype=_DT)
            y, d = f(a + k * h)
            for i, c in enumerate(_hermite(y[:-1], y[1:], d[:-1] * h, d[1:] * h)):
                planes[q : q + n, :, i] = c.float()
            q += n
        starts = [0]
        for n in counts[:-1]:
            starts.append(starts[-1] + n)
        tables.append(
            RadialTable(
                planes=planes.contiguous(),
                bounds=torch.tensor(bounds, device=device, dtype=torch.float32),
                r0=torch.tensor(bounds[:-1], device=device, dtype=torch.float32),
                inv_h=torch.tensor(
                    [n / (b - a) for (a, b), n in zip(zip(bounds[:-1], bounds[1:]), counts)],
                    device=device,
                    dtype=torch.float32,
                ),
                start=torch.tensor(starts, device=device, dtype=torch.int32),
                n=torch.tensor(counts, device=device, dtype=torch.int32),
                rows=rows,
                cutoff=rc,
                max_error=worst,
            )
        )
    return tables


def locate(table: RadialTable, r: torch.Tensor):
    """Row index (int32), t and 1/h (fp32) of each distance; at or beyond the cutoff: the zero row, t = 0."""
    s = torch.bucketize(r, table.bounds[1:-1], right=True)
    x = (r - table.r0[s]) * table.inv_h[s]
    i = torch.minimum(x.floor(), (table.n[s] - 1).to(x.dtype)).clamp_min(0)
    t = (x - i).clamp(0.0, 1.0)
    q = table.start[s] + i.to(torch.int32)
    beyond = ~(r < table.cutoff)  # NaN distances read the zero row too
    q = torch.where(beyond, torch.full_like(q, table.zero_row), q)
    t = torch.where(beyond, torch.zeros_like(t), t)
    return q.to(torch.int32), t.to(torch.float32), table.inv_h[s].to(torch.float32)


class TableSet:
    """Every layer's table with the segment data stacked ([layers, S]); the layers share the segment
    boundaries, so one search locates a distance in all of them."""

    def __init__(self, tables):
        self.tables = list(tables)
        b0 = self.tables[0].bounds
        if any(not torch.equal(tb.bounds, b0) for tb in self.tables):
            raise ValueError("radial tables of one model must share their segment boundaries")
        self.inner = b0[1:-1].contiguous()
        self.r0 = torch.stack([tb.r0 for tb in self.tables])
        self.inv_h = torch.stack([tb.inv_h for tb in self.tables])
        self.start = torch.stack([tb.start for tb in self.tables])
        self.nmax = torch.stack([tb.n - 1 for tb in self.tables]).to(torch.float32)
        self.zero = torch.tensor(
            [tb.zero_row for tb in self.tables], dtype=torch.int32, device=b0.device
        )
        self.cutoff = self.tables[0].cutoff
        # the arguments of the locate kernel (kernels/edge.make_table_locate)
        self.cut = torch.tensor([self.cutoff], dtype=torch.float32, device=b0.device)
        self.inner_k = (
            self.inner.clone() if self.inner.numel() else torch.zeros(1, device=b0.device)
        )

    def __getitem__(self, t):
        return self.tables[t]

    def __len__(self):
        return len(self.tables)

    def locate(self, r: torch.Tensor):
        """[layers, n] row index (int32), t and 1/h of each distance, as ``locate`` per layer."""
        s = torch.bucketize(r, self.inner, right=True)
        x = (r[None] - self.r0[:, s]) * self.inv_h[:, s]
        i = torch.minimum(x.floor(), self.nmax[:, s]).clamp_min(0)
        t = (x - i).clamp(0.0, 1.0)
        q = self.start[:, s] + i.to(torch.int32)
        beyond = (~(r < self.cutoff))[None]  # NaN distances read the zero row too
        q = torch.where(beyond, self.zero[:, None], q)
        t = torch.where(beyond, torch.zeros_like(t), t)
        return q, t, self.inv_h[:, s]


def table_bytes(tables) -> int:
    return sum(tb.planes.numel() * 4 for tb in tables)
