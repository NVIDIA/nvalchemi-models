# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lattice-image LIST attention primitives shared by the HF and mcore models.

The lattice-image list path attends over the compacted per-row periodic
image list ``(nbr_disp (P, N, C, 3), nbr_dist (P, N, C), nbr_col (P, N, C))`` that
``data_preprocess`` builds with ``list_images``:

* :func:`radial_gate_logits` -- the per-image radial gate ``s_ijL`` (Gaussian shells x real
  SH of the image direction, contracted with per-head-group q / k projections);
* :func:`smooth_attention_scores` -- the full pre-softmax scores under the smooth cutoff (the only
  one): the list group's ``T_ij cap(x_ij) + log max(sum_L exp(m (1 - env(d_L)) + t(d_L) s_ijL), e^m)``
  (:func:`smooth_list_scores`, which also gives the dir-value pair value ``g_ij``: the image
  displacement monomials averaged with the bias's own per-image weights) and the dense groups'
  ``t(d) cap(x) + m (1 - env(d))``, -1e4 beyond c1 (:func:`smooth_dense_scores`);
* :func:`compute_list_features` -- the per-step features every layer shares (gate basis, CSR
  of the live list, dir-value monomials).

Both models call these on their attention modules, which carry the SAME attribute names
(``rad_q`` / ``rad_k`` / ``rad_centres`` / ``rad_sigma`` / ``rad_r_max`` / ``rad_clamp`` /
``rad_lmax`` / ``rad_groups``, ``envelope``, ``dir_value_*``), so the math
is single-sourced. Torch-only (the kernels are imported lazily through their wrappers).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

# Attention logit of a pair without an in-window image (list group) / beyond c1 (dense groups), part of the smooth
# cutoff contract: -1e4 logits is exactly 0 after exp in fp32 / bf16 against any realistic content logit, yet finite, so
# adding it to the packing mask (finfo.min) cannot overflow to -inf and all-masked padding rows stay finite.
LIST_HARD_MASK = -1.0e4

# The radial-gate logit clamp (``attn_radial_gate_clamp`` = c, the v3 value 10), soft:
# s for |s| <= c - w, else sign(s) (c - w + w tanh((|s| - (c - w)) / w)), w = SOFT_GATE_CLAMP_WIDTH = 1
# C1 at the knee c - w (= 9 at c = 10), saturates at +-c and returns ``s`` itself (bitwise) below the knee.
SOFT_GATE_CLAMP_WIDTH = 1.0


def radial_gate_clamp(s: torch.Tensor, clamp: float) -> torch.Tensor:
    """THE radial-gate logit clamp (every torch path): identity for ``|s| <= clamp - SOFT_GATE_CLAMP_WIDTH``, else the tanh
    knee onto ``+-clamp`` (module comment above). Twice differentiable."""
    w = SOFT_GATE_CLAMP_WIDTH
    knee = float(clamp) - w
    a = s.abs()
    sat = torch.copysign(knee + w * torch.tanh((a - knee) / w), s)
    return torch.where(a > knee, sat, s)


# The attention cutoff: the content logit
# x = q.k / sqrt(d_h) is soft-capped (``attn_logit_cap``, every head) and TAPERED, the gate is tapered per image inside
# the image sum, the bias keeps its envelope:
# list:  z_ij = T_ij cap(x_ij) + b_ij,  b_ij = log max(sum_L exp(m (1 - env_L) + t(d_L) s_L), e^m) (the floor wins
# ties), T_ij = t(min_L d_ijL) over the in-window images (LIST_HARD_MASK with no in-window image)
# dense: z_ij = t(d_ij) cap(x_ij) + m (1 - env(d_ij)), LIST_HARD_MASK beyond c1
# t = 1 - (3 u^2 - 2 u^3), u = clamp((d - (c - delta)) / delta, 0, 1) (``cutoff_taper``; c = the layer's c0 for the list
# group, c1 for the dense group): content and gate decay to 0 over the last ``delta`` A, so the logit is continuous
# across c. ``attn_logit_cap`` kappa (default 10): cap(x) = x for |x| <= kappa - 2, else the C1 tanh knee
# sign(x) (kappa - 2 + 2 tanh((|x| - (kappa - 2)) / 2)), saturating at +-kappa (``soft_cap_logits``).
SMOOTH_CUTOFF_DELTA = 0.5  # A, the default of ``attn_cutoff_delta``
SOFT_LOGIT_CAP = 10.0  # the default of ``attn_logit_cap`` (kappa)
SOFT_LOGIT_CAP_WIDTH = 2.0  # the knee width of the logit cap


def cutoff_taper(
    d: torch.Tensor, c: torch.Tensor | float, delta: float = SMOOTH_CUTOFF_DELTA
) -> torch.Tensor:
    """THE smooth-cutoff taper ``t(d) = 1 - S(u)``, ``S = 3 u^2 - 2 u^3``, ``u = clamp((d - (c - delta)) / delta, 0, 1)``
    (``c``: the term's group cutoff, clamped as its envelope uses it). 1 below ``c - delta``, 0 at ``c``, C1 (zero slope
    at both ends), slope <= 1.5 / delta, a polynomial: finite and twice differentiable everywhere."""
    u = ((d - (c - float(delta))) / float(delta)).clamp(0.0, 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


def soft_cap_logits(s: torch.Tensor, cap: float) -> torch.Tensor:
    """The logit cap of the smooth mode: ``s`` itself (bitwise) for ``|s| <= cap - w``, else the tanh knee
    ``sign(s) (cap - w + w tanh((|s| - (cap - w)) / w))`` onto ``+-cap``, ``w = SOFT_LOGIT_CAP_WIDTH`` = 2 (the shape of
    the soft gate clamp). C1, twice differentiable."""
    w = SOFT_LOGIT_CAP_WIDTH
    knee = float(cap) - w
    a = s.abs()
    return torch.where(a > knee, torch.copysign(knee + w * torch.tanh((a - knee) / w), s), s)


def outer_voigt(v: torch.Tensor) -> torch.Tensor:
    """``(..., 3) -> (..., 6)``: the six unique entries of ``v v^T`` as (xx, yy, zz, xy, xz, yz)."""
    x, y, z = v.unbind(-1)
    return torch.stack([x * x, y * y, z * z, x * y, x * z, y * z], dim=-1)


def cubic_monomials(v: torch.Tensor) -> torch.Tensor:
    """``(..., 3) -> (..., 10)``: the unique degree-3 monomials of ``v`` (unscaled)."""
    x, y, z = v.unbind(-1)
    return torch.stack(
        [
            x * x * x,
            y * y * y,
            z * z * z,
            x * x * y,
            x * x * z,
            y * y * x,
            y * y * z,
            z * z * x,
            z * z * y,
            x * y * z,
        ],
        dim=-1,
    )


def quartic_monomials(v: torch.Tensor) -> torch.Tensor:
    """``(..., 3) -> (..., 15)``: the unique degree-4 monomials of ``v`` (unscaled)."""
    x, y, z = v.unbind(-1)
    x2, y2, z2 = x * x, y * y, z * z
    return torch.stack(
        [
            x2 * x2,
            y2 * y2,
            z2 * z2,
            x2 * x * y,
            x2 * x * z,
            y2 * y * x,
            y2 * y * z,
            z2 * z * x,
            z2 * z * y,
            x2 * y2,
            x2 * z2,
            y2 * z2,
            x2 * y * z,
            y2 * x * z,
            z2 * x * y,
        ],
        dim=-1,
    )


def dir_value_features(vec: torch.Tensor, lmax: int, cubic_scale: float = 1.0) -> torch.Tensor:
    """Monomial features of the i->j displacement up to degree ``lmax``: 3 / 9 / 19 / 34 channels,
    the degree-3 block scaled by ``cubic_scale`` (``attn_dir_value_cubic_scale``). The torch
    twin of the Warp pair-moment kernels' channel layout, used on the lattice-image list."""
    feats = [vec]
    if lmax >= 2:
        feats.append(outer_voigt(vec))
    if lmax >= 3:
        feats.append(cubic_monomials(vec) * cubic_scale)
    if lmax >= 4:
        # Degree 4 (15 channels, 34 in total; list path only). Same scale as the cubic block.
        feats.append(quartic_monomials(vec) * cubic_scale)
    return torch.cat(feats, dim=-1) if len(feats) > 1 else vec


def real_sh_upto_l2(u: torch.Tensor, lmax: int) -> torch.Tensor:
    """Real solid harmonics of unit vectors ``u (..., 3)`` for ``l <= lmax <= 4``.

    Unnormalised (a learned Linear follows): ``[1 | x y z | xy yz 2z²-x²-y² xz x²-y² |
    y(3x²-y²) xyz y(4z²-x²-y²) z(2z²-3x²-3y²) x(4z²-x²-y²) z(x²-y²) x(x²-3y²)]``. The fused
    list-attention kernels use the same order. (Name kept from the source
    repo; it covers l <= 4.)
    """
    x, y, z = u.unbind(-1)
    parts = [torch.ones_like(x)]
    if lmax >= 1:
        parts += [x, y, z]
    if lmax >= 2:
        parts += [x * y, y * z, 2 * z * z - x * x - y * y, x * z, x * x - y * y]
    if lmax >= 3:
        x2, y2, z2 = x * x, y * y, z * z
        parts += [
            y * (3 * x2 - y2),
            x * y * z,
            y * (4 * z2 - x2 - y2),
            z * (2 * z2 - 3 * x2 - 3 * y2),
            x * (4 * z2 - x2 - y2),
            z * (x2 - y2),
            x * (x2 - 3 * y2),
        ]
    if lmax >= 4:
        # l = 4 (9), unnormalised real solid harmonics; r2 == 1 on unit vectors but kept general.
        x2, y2, z2 = x * x, y * y, z * z
        r2 = x2 + y2 + z2
        parts += [
            x * y * (x2 - y2),
            y * z * (3 * x2 - y2),
            x * y * (7 * z2 - r2),
            y * z * (7 * z2 - 3 * r2),
            35 * z2 * z2 - 30 * z2 * r2 + 3 * r2 * r2,
            x * z * (7 * z2 - 3 * r2),
            (x2 - y2) * (7 * z2 - r2),
            x * z * (x2 - 3 * y2),
            x2 * x2 - 6 * x2 * y2 + y2 * y2,
        ]
    return torch.stack(parts, dim=-1)


def list_live_prefix(nbr_dist: torch.Tensor, far: float, *, direct_forces: bool) -> int:
    """Length of the batch's longest LIVE prefix of the image list (one host sync).

    The list kernel writes live slots first and pads the tail with ``2 r_c``, so
    truncating the capacity to the last live slot + 1 is exact (dropped slots are
    padding, which contributes exactly 0) and cuts every per-image tensor 3-5x.
    Gradient heads / compiled regions take the full capacity (no host sync).
    """
    c_full = nbr_dist.shape[-1]
    if not direct_forces or torch.compiler.is_compiling():
        return c_full
    live_any = nbr_dist < far
    last = (live_any * torch.arange(c_full, device=nbr_dist.device)).amax()
    return min(c_full, int(last.item()) + 1)


def gate_basis(attn: Any, ndist: torch.Tensor, ndisp: torch.Tensor) -> torch.Tensor:
    """Per-image gate basis ``(P, N, C, R*S)``: Gaussian shells x real SH of the i -> j direction (the
    list emits pos_i - pos_j + T, hence the sign). Layer-independent -- the shells are fixed over
    ``[0, envelope_cutoff_max]`` -- so the model computes it ONCE per step and hands it to every layer."""
    dt = ndist.dtype
    z = (ndist.unsqueeze(-1) - attn.rad_centres.to(dt)) / attn.rad_sigma
    phi = torch.exp(-0.5 * z * z)  # (P, N, C, R)
    if attn.rad_lmax > 0:
        u = -ndisp / ndist.clamp_min(1e-6).unsqueeze(-1)
        # The kernel contract (``list_attention_reference._gate_basis``'s kernels): the direction is DETACHED where it is
        # undefined -- the self slot (disp = 0, the 1e-6 clamp active) and padding / dead slots (beyond the 2 r_max live
        # window). Same values; there the torch graph otherwise carried ~1e6 (first) / ~1e9 (second backward)
        # cotangents into nbr_disp that only cancelled exactly, never a physical gradient.
        undefined = (ndist <= 1e-6) | (ndist >= 2.0 * float(attn.rad_r_max))
        u = torch.where(undefined.unsqueeze(-1), u.detach(), u)
        sh = real_sh_upto_l2(u, attn.rad_lmax)  # (P, N, C, S)
        phi = (phi.unsqueeze(-1) * sh.unsqueeze(-2)).reshape(*phi.shape[:3], -1)
    return phi


@torch.autocast("cuda", enabled=False)
def gate_dtype(attn: Any) -> torch.dtype:
    """dtype of the radial-gate math: ``rad_q``'s when the module owns the projections, else (the mcore layout, the
    projections folded into ``linear_qkv``) the gate centres' fp32 / fp64."""
    rad_q = getattr(attn, "rad_q", None)
    if rad_q is not None:
        return rad_q.weight.dtype
    return attn.rad_centres.dtype


def radial_gate_logits(
    attn: Any,
    hidden_states: torch.Tensor,  # (P, N, hidden) normalised layer input
    nbr_dist: torch.Tensor,
    nbr_disp: torch.Tensor,
    nbr_col: torch.Tensor,
    *,
    basis: torch.Tensor
    | None = None,  # (P, N, C, R*S) shared per-image basis (compute_list_features)
    direct_forces: bool,
) -> torch.Tensor:
    """Per-image radial gate logit ``s_ijL`` on the image list: ``(P, N, C)`` for one gated
    head, ``(P, N, C, G)`` for ``G = attn_radial_gate_groups`` > 1 (one gate per list head).

        s_ijL[g] = f( sum_c q[i,g,c] k[j,g,c] beta_c(d_ijL, u_ijL) ),   f = radial_gate_clamp (hard / soft, +-clamp)
        beta_(r,a)(d, u) = exp(-((d - c_r) / sigma)^2 / 2) Y_a(u),   u = i -> j unit direction

    A function of (i, j, image) only, so adding it to every image's logit inside the
    logsumexp keeps merging / splitting a pair's images across columns an identity.
    Computed on the live prefix of the list and zero-padded back to ``C``; the consumers
    mask padding by their own in-window test. An eager torch gather on every device (the fused
    list-attention kernels compute the gate inside the kernel and never call this).
    """
    dt = gate_dtype(attn)
    c_full = nbr_dist.shape[-1]
    c_live = list_live_prefix(nbr_dist, 2.0 * attn.rad_r_max, direct_forces=direct_forces)
    ndist = nbr_dist[..., :c_live].to(dt)
    ncol = nbr_col[..., :c_live]
    h = hidden_states.to(dt)
    q = attn.rad_q(h)  # (P, N, G * B)
    k = attn.rad_k(h)
    p_, n_, c_ = ncol.shape
    g_ = attn.rad_groups
    r_ = q.shape[-1]
    k_img = torch.gather(k, 1, ncol.reshape(p_, n_ * c_, 1).expand(-1, -1, r_)).reshape(
        p_, n_, c_, r_
    )
    if basis is not None:
        phi = basis[..., :c_live, :].to(dt)  # shared across layers: a function of (d_L, u_L) only
    else:
        phi = gate_basis(attn, ndist, nbr_disp[..., :c_live, :].to(dt))
    if g_ > 1:
        s = (q.view(p_, n_, 1, g_, -1) * k_img.view(p_, n_, c_, g_, -1) * phi.unsqueeze(-2)).sum(-1)
        s = radial_gate_clamp(s, attn.rad_clamp)
        if c_live < c_full:
            s = torch.nn.functional.pad(s, (0, 0, 0, c_full - c_live))
        return s
    s = radial_gate_clamp((q.unsqueeze(2) * k_img * phi).sum(-1), attn.rad_clamp)
    if c_live < c_full:
        s = torch.nn.functional.pad(s, (0, c_full - c_live))
    return s


def dv_list_features(attn: Any, ndisp: torch.Tensor) -> torch.Tensor:
    """Dir-value monomials of the i -> j image displacement ``(P, N, C, K)`` in raw A, layer-independent, so the model computes them once per step."""
    return dir_value_features(-ndisp, attn.dir_value_lmax, attn.dir_value_cubic_scale)


def _heads_gate(rad: torch.Tensor | None, n_heads: int) -> torch.Tensor | float:
    """The per-image gate ``(P, N, C[, G])`` as ``(P, 1 | n_heads, N, C)`` (G gate groups repeated onto the heads)."""
    if rad is None:
        return 0.0
    if rad.dim() == 3:
        return rad.unsqueeze(1)
    return rad.permute(0, 3, 1, 2).repeat_interleave(n_heads // rad.shape[-1], dim=1)


def smooth_list_scores(
    envelope: nn.Module,
    nbr_dist: torch.Tensor,
    nbr_col: torch.Tensor,
    rad: torch.Tensor | None,
    s: torch.Tensor,
    *,
    min_value: float,
    delta: float,
    feats: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The list heads' attention scores under the smooth cutoff (separate-taper form), ``s (P, Hl, N, N)`` the
    scaled, capped q.k of the list heads:

        w_ijL = exp(m (1 - env(d_ijL)) + t(d_ijL) gate_ijL)          (the gate tapered per image)
        b_ij = log max(sum_L w_ijL, e^m)                              (in-window images L, env > 0)
        z_ij = T_ij s_ij + b_ij,   T_ij = t(min_L d_ijL)              (min over the in-window images)

    a pair with no in-window image gets ``LIST_HARD_MASK``. The content logit is NOT inside the image sum, so
    the kernels' ``z = x + b`` split survives with x tapered by ``T``. The log-sum-exp is stabilised per pair with a
    detached max (shift-invariant, so the gradients are exact; ``log max(S, e^m) = max(log S, m)``). With ``feats (P, N,
    C, K)`` also returns the dir-value pair value ``g_ij``, the image average of ``feats`` with the weights ``w_ijL`` ``(P,
    Hl, N, N, K)``, else None. Torch reference path."""
    p_, hl, n_, _ = s.shape
    c_ = nbr_dist.shape[-1]
    dt = s.dtype
    d = nbr_dist.to(dt)
    # every operand of the scatters / where's is pinned to ``dt`` (under bf16 autocast the envelope / gate / taper ops
    # can come out bf16 or fp32, and scatter_reduce / scatter_add need self.dtype == src.dtype); a no-op for fp32 / fp64
    env = envelope(d).to(dt)  # (P, N, C); exactly 0 beyond the layer's cutoff
    in_win = (env > 0).unsqueeze(1)
    cutoff = envelope.cutoff.clamp(min=1.0, max=envelope.cutoff_max).to(
        dt
    )  # as EnvelopeWithCutoff.forward
    t = cutoff_taper(d, cutoff, delta).to(dt)  # (P, N, C); 0 at and beyond the cutoff
    col = nbr_col.unsqueeze(1).expand(p_, hl, n_, c_)
    gate = _heads_gate(rad, hl)
    if isinstance(gate, torch.Tensor):
        gate = gate.to(dt)
    x = (float(min_value) * (1.0 - env)).unsqueeze(1) + t.unsqueeze(1) * gate  # (P, Hl | 1, N, C)
    x = torch.where(in_win, x.to(dt), torch.full_like(x, -1.0e30, dtype=dt)).expand(p_, hl, n_, c_)
    pair_max = torch.full((p_, hl, n_, n_), -1.0e30, dtype=dt, device=s.device)
    shift = pair_max.scatter_reduce(3, col, x.detach(), "amax", include_self=True)
    e = torch.exp(x - shift.gather(3, col)) * in_win.to(dt)
    acc = torch.zeros((p_, hl, n_, n_), dtype=dt, device=s.device).scatter_add(3, col, e)
    has = acc > 0
    # the floor wins ties (strict >): a pair whose only image sits exactly at the cutoff has log sum W == m, and the
    # kernels take the floor branch there; torch.maximum would split the gradient at the tie
    log_acc = shift + torch.log(acc.clamp_min(torch.finfo(dt).tiny))
    floor = torch.full_like(acc, float(min_value))
    bias = torch.where(log_acc > floor, log_acc, floor)
    dmin = torch.full((p_, n_, n_), 1.0e9, dtype=dt, device=s.device).scatter_reduce(
        2, nbr_col, torch.where(env > 0, d, torch.full_like(d, 1.0e9)), "amin", include_self=True
    )
    pair_t = cutoff_taper(dmin, cutoff, delta).to(dt).unsqueeze(1)  # T_ij (P, 1, N, N)
    scores = torch.where(has, pair_t * s + bias, torch.full_like(acc, LIST_HARD_MASK))
    if feats is None:
        return scores, None
    k_ = feats.shape[-1]
    num = torch.zeros((p_, hl, n_, n_, k_), dtype=dt, device=s.device).scatter_add(
        3, col.unsqueeze(-1).expand(-1, -1, -1, -1, k_), e.unsqueeze(-1) * feats.to(dt).unsqueeze(1)
    )
    pair = torch.where(
        has.unsqueeze(-1),
        num / acc.clamp_min(torch.finfo(dt).tiny).unsqueeze(-1),
        torch.zeros_like(num),
    )
    return scores, pair


def smooth_dense_scores(
    s: torch.Tensor,
    env: torch.Tensor,
    dist: torch.Tensor,
    cutoff: torch.Tensor,
    *,
    min_value: float,
    delta: float,
) -> torch.Tensor:
    """A dense head group's scores under smooth: ``t(d) s + m (1 - env)`` inside its cutoff (env > 0), the hard mask
    (``LIST_HARD_MASK``) beyond it. ``s (P, Hg, N, N)`` the capped logit, ``env`` / ``dist`` ``(P, N, N)``."""
    dt = s.dtype
    t = cutoff_taper(dist, cutoff.to(dist.dtype), delta).to(dt).unsqueeze(1)
    inside = t * s + (float(min_value) * (1.0 - env.to(dt))).unsqueeze(1)
    return torch.where((env > 0).unsqueeze(1), inside, torch.full_like(inside, LIST_HARD_MASK))


def smooth_attention_scores(
    attn: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    pack_mask: torch.Tensor,
    nbr_dist: torch.Tensor,
    nbr_disp: torch.Tensor,
    nbr_col: torch.Tensor,
    rad: torch.Tensor | None,
    dist_pairwise: torch.Tensor | None,
    dv_feats: torch.Tensor | None,
    *,
    scaling: float,
    min_value: float,
    want_pair_values: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The full pre-softmax scores ``(P, H, N, N)`` (packing mask included) of a layer under the smooth cutoff
    -- SHARED by the HF and mcore torch paths -- and the list heads' dir-value pair value (or None). ``attn`` carries
    ``envelope`` / ``head_envelopes`` / ``head_group_bounds`` / ``cutoff_delta`` / ``logit_cap`` / ``head_groups``;
    ``q`` / ``k`` ``(P, H, N, d)``, the scaled logit of every head is capped (``attn.logit_cap``), then tapered (list head
    group: :func:`smooth_list_scores`, T per pair; dense groups: :func:`smooth_dense_scores`, t per pair)."""
    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    delta = float(attn.cutoff_delta)
    s = soft_cap_logits(
        torch.matmul(q.to(dt), k.to(dt).transpose(2, 3)) * scaling, attn.logit_cap
    )  # (P, H, N, N)
    h_ = s.shape[1]
    bounds = tuple(attn.head_group_bounds) if getattr(attn, "head_groups", False) else ((0, h_),)
    h0 = bounds[0][1]
    feats = None
    if want_pair_values:
        feats = dv_feats if dv_feats is not None else dv_list_features(attn, nbr_disp.to(dt))
    list_scores, pair = smooth_list_scores(
        attn.envelope,
        nbr_dist,
        nbr_col,
        rad,
        s[:, :h0],
        min_value=min_value,
        delta=delta,
        feats=feats,
    )
    parts = [list_scores]
    for g, (a, b) in enumerate(bounds):
        if g == 0:
            continue
        dist = dist_pairwise.to(dt)
        env = attn.head_envelopes.dense(g, dist)
        parts.append(
            smooth_dense_scores(
                s[:, a:b],
                env,
                dist,
                attn.head_envelopes.clamped_cutoffs()[g],
                min_value=min_value,
                delta=delta,
            )
        )
    return pack_mask.to(dt) + torch.cat(parts, dim=1), pair


def compute_list_features(
    config: Any,
    attn: Any,
    nbr_dist: torch.Tensor | None,
    nbr_disp: torch.Tensor | None,
    nbr_col: torch.Tensor | None = None,
    pad: bool = True,
) -> dict | None:
    """Per-step list features shared by every layer: the gate basis and the dir-value monomials. ``attn`` is a gated
    attention module
    (the first layer: its gate geometry is layer-independent). Built from the (differentiable) list
    tensors inside the same graph as the layers -- ONE set of exp / SH / monomial kernels per step
    instead of one per layer, which is what kept the eager gradient path launch-bound. ``pad=False``
    (fused kernels): the kernel list keeps the builder's width (``model.list_slots`` under layer
    checkpointing; the attention pads each call's rows, ``list_capacity.pad_kernel_list``)."""
    if nbr_dist is None:
        return None
    out: dict = {}
    if getattr(attn, "fused_list_attn", False) and nbr_col is not None:
        # Fused list-attention kernels: the gate basis, the live-list CSR and the dir-value monomials are
        # computed INSIDE the kernels from the raw list (they take nbr_* and gq / gk), so the eager per-step
        # features would only be built to be ignored -- at the full 1024-slot capacity that was a
        # (P, N, 1024, 64) fp32 basis (~10 GB at 116 x 350) plus a 41M-entry sort per step, held for the
        # whole step. Only the kernels' padded list layout is shared per step.
        from nvalchemi_models.models.chi._layers.attention.state import pad_list_to_capacity

        # fp32 = the kernels' operand layout; an fp64 model (the fp64 precision anchor) keeps fp64
        fp64_ref = nbr_disp.dtype == torch.float64
        # ``pad``: at least the kernels' 1024 slots; a WIDER list (> 1024 live slots, e.g. a 20 A list cutoff)
        # keeps its width (the one forward takes any width up to 8192)
        width = int(nbr_dist.shape[-1])
        # the six_term kernels take the configured capacity C (``model.list_attn_capacity``, default 1024); a list wider
        # than C keeps its width here and the kernel call raises (``ListCapacityOverflow``) -- never a silent truncation
        slots = int(attn.list_attn_capacity)
        out["kernel_list"] = pad_list_to_capacity(
            nbr_disp,
            nbr_dist,
            nbr_col,
            capacity=max(width, slots) if pad else width,
            dtype=torch.float64 if fp64_ref else torch.float32,
        )
        return out
    if getattr(attn, "radial_gate", 0) > 0:
        dt = gate_dtype(attn)
        out["gate_basis"] = gate_basis(attn, nbr_dist.to(dt), nbr_disp.to(dt))
    if getattr(attn, "attn_dir_value", False):
        dt = attn.dir_value_proj_weight.dtype
        out["dv_feats"] = dv_list_features(attn, nbr_disp.to(dt))
    return out or None
