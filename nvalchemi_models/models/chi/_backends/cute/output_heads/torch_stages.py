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

"""Torch reference of ``head_fwd``: numerically the model's predict path for the stacked head group
(``StackedHeadGroup`` / ``GradientStackedHeadGroup``), true-fp32 GEMMs (TF32 off), heap workspace. It runs the torch
unit-seed chain (``reference/head_torch.py``); the kernel package may not import the model, so the math is re-stated
there, not borrowed. Unit seed only (there is no non-unit-cotangent ``head_bwd``).

Allocates (outputs and workspace): it is the ``reference`` impl of the plan, not the graph-capture path.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import torch

from nvalchemi_models.models.chi._backends.cute.output_heads.weights import HeadWeights
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    HeadFwdInputs,
    HeadFwdOutputs,
    ModelSpec,
)

# Torch reference of ``head_fwd`` (heap workspace, true-fp32 GEMMs): the head math for an arch / shape without a native
# route. It is NOT a release route: the native path is ``postlayer_mid`` only, and the only seed is the UNIT
# seed (no cotangent API).
#
# Math (= ``StackedHeadGroup.stacked_forward`` + ``denormalize`` / ``GradientStackedHeadGroup.energy_from_hidden`` +
# ``_routed_grads`` for a unit upstream cotangent, in the model's predict mode, i.e. the dense head over every slot):
#
# * final RMSNorm ``xn = x * rsqrt(mean(x^2) + eps) * g`` (fp32);
# * per slot ``k``: ``gate = xn Wg[k]``, ``up = xn Wu[k]``, ``mid = silu(gate) * up``, ``out_k = mid (s Wd[k]) + b[k]``;
# * per-atom physical energy ``sigma_d f(e) + mu_d`` (``f`` = identity for ``linear``, ``sinh(clamp(., +-6))`` for
#   ``arcsinh_atom``; ``(mu, sigma)`` of the atom's dataset), summed per sample in fp64 with the element references added:
#   ``energy (S, K)``. Rows with ``sample_id`` outside ``[0, S)`` are padding; a sample without atoms yields 0;
# * direct: forces ``out[..., 1:4]`` through the forces undo (``linear`` / ``arcsinh`` / ``arcsinh_norm`` with the atom's
#   dataset stats; EXACT zeros on padding rows), stress ``mean over atoms of out[..., 4:10]`` through the stress undo;
# * gradient (unit seed): ``dE_phys[k*]/dx`` of the OWNING slot ``k* = dataset_to_slot[dataset]`` through the head and the final
#   norm: ``dE/de = sigma f'(e)``, back through
#   ``mid`` / the gate-up GEMMs per slot (only rows the slot owns carry a nonzero cotangent), then the RMSNorm backward
#   ``dx = rstd (dn g - xhat mean(dn g xhat))``. Zero on padding rows and on rows of an unowned dataset.
#
# Every buffer comes from ``ws.tensor(name, dtype, shape)``: the plan's :class:`~.arena.Arena` (views only, no
# allocation) or a heap workspace. The only data-dependent ops are scatter / gather by index, no host sync anywhere.


ARCSINH_ATOM_CLAMP = 6.0
_NORM_EPS = 1e-8  # the model's arcsinh_norm radius floor
F32, F64, I64, BOOL = torch.float32, torch.float64, torch.int64, torch.bool
Mm = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], None
]  # (a, w, out): out = a @ w  /  out = a @ w^T


@dataclass(frozen=True)
class ChainDims:
    rows: int  # M
    hidden: int  # D
    inter: int  # I
    slots: int  # K
    out: int  # OUT
    samples: int  # S
    datasets: int
    gradient: bool
    seed: bool = False  # forward: also produce the unit-seed dE/dh

    @property
    def stress(self) -> bool:
        return not self.gradient and self.out == 10


class HeapWorkspace:
    """The reference's workspace: named ``torch.empty`` buffers (allocated once per name, reused)."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self._t: dict[str, torch.Tensor] = {}

    def tensor(self, name: str, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        t = self._t.get(name)
        if t is None or t.dtype != dtype or tuple(t.shape) != tuple(shape):
            t = self._t[name] = torch.empty(shape, dtype=dtype, device=self.device)
        return t


class HeadChain:
    """One reference call's executor: ``HeadChain(dims, ws, weights, mm_nn, mm_nt).forward(...)`` (unit seed only).

    ``mm_nn(a, w, out)`` writes ``out = a @ w`` (``w`` a ``(Kdim, N)`` matrix: a stored weight), ``mm_nt(a, w, out)``
    ``out = a @ w^T`` (``w`` a ``(N, Kdim)`` matrix); both fp32 in / out (the head is fp32-class: true fp32 here). The skinny down projection always runs as a true-fp32 matmul.
    """

    def __init__(self, dims: ChainDims, ws, w: HeadWeights, mm_nn: Mm, mm_nt: Mm) -> None:
        self.d, self.ws, self.w, self.mm_nn, self.mm_nt = dims, ws, w, mm_nn, mm_nt

    def t(self, name: str, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        return self.ws.tensor(name, dtype, shape)

    # ------------------------------------------------------------------------------------------------- rows
    def _rows(self, sample_id: torch.Tensor, dataset_id: torch.Tensor) -> None:
        d, t = self.d, self.t
        m, s = d.rows, d.samples
        sid_l, valid, invalid, tmpb = (
            t("sid_l", I64, (m,)),
            t("valid", BOOL, (m,)),
            t("invalid", BOOL, (m,)),
            t("tmpb", BOOL, (m,)),
        )
        sidc, dsid, ds_row = t("sidc", I64, (m,)), t("dsid", I64, (s,)), t("ds_row", I64, (m,))
        sid_l.copy_(sample_id.reshape(-1))
        torch.ge(sid_l, 0, out=valid)
        torch.lt(sid_l, s, out=tmpb)
        valid.logical_and_(tmpb)
        torch.logical_not(valid, out=invalid)
        sidc.copy_(sid_l)
        sidc.masked_fill_(invalid, 0)
        dsid.copy_(dataset_id.reshape(-1))
        dsid.clamp_(
            0, d.datasets - 1
        )  # a dataset id outside the tables reads the nearest cell (no device-side raise)
        torch.index_select(dsid, 0, sidc, out=ds_row)

    # ------------------------------------------------------------------------------------------------ seed
    def _seed_slot(
        self,
        k: int,
        gate: torch.Tensor,
        up: torch.Tensor,
        e_k: torch.Tensor,
        first: bool,
        dn: torch.Tensor,
    ) -> None:
        """Accumulate slot ``k``'s contribution to ``dn = dE/dxn`` (rows the slot owns carry the unit cotangent)."""
        d, w, t = self.d, self.w, self.t
        m, i = d.rows, d.inter
        ed, ed2, sgk, ct = (
            t("ed", F64, (m,)),
            t("ed2", F64, (m,)),
            t("sgk", F64, (m,)),
            t("ct", F64, (m,)),
        )
        outside, selk, nsel = t("outside", BOOL, (m,)), t("selk", BOOL, (m,)), t("nsel", BOOL, (m,))
        owned, kown, coef = t("owned", BOOL, (m,)), t("kown", I64, (m,)), t("coef", F32, (m,))
        ds_row = t("ds_row", I64, (m,))
        torch.index_select(w.e_std[k], 0, ds_row, out=sgk)
        ed.copy_(e_k)
        if w.e_transform == "arcsinh_atom":
            torch.abs(ed, out=ed2)
            torch.gt(ed2, ARCSINH_ATOM_CLAMP, out=outside)
            ed.clamp_(-ARCSINH_ATOM_CLAMP, ARCSINH_ATOM_CLAMP)
            ed.cosh_()
            ed.mul_(sgk)
            ed.masked_fill_(outside, 0.0)  # clamp has zero gradient outside [-c, c]
        else:
            ed.copy_(sgk)
        ed.mul_(ct)
        torch.eq(kown, k, out=selk)
        selk.logical_and_(owned)
        torch.logical_not(selk, out=nsel)
        ed.masked_fill_(nsel, 0.0)
        coef.copy_(ed)
        # silu terms of this slot: tI = sigmoid(gate); t2 = silu(gate) then dsilu
        tI, t2, dmid, dgu = (
            t("tI", F32, (m, i)),
            t("t2", F32, (m, i)),
            t("dmid", F32, (m, i)),
            t("dgu", F32, (m, 2 * i)),
        )
        dgate, dup = dgu[:, :i], dgu[:, i:]
        torch.sigmoid(gate, out=tI)
        torch.mul(gate, tI, out=t2)  # silu(gate)
        torch.mul(coef.unsqueeze(1), w.w_down_eff[k][:, 0].unsqueeze(0), out=dmid)  # d mid
        torch.mul(dmid, t2, out=dup)  # d up
        t2.copy_(tI).neg_().add_(1.0).mul_(gate).add_(1.0).mul_(tI)  # dsilu = s (1 + g (1 - s))
        dmid.mul_(up)
        torch.mul(dmid, t2, out=dgate)  # d gate
        tmp = dn if first else t("tmpD", F32, (m, d.hidden))
        self.mm_nt(dgate, w.w_gate[k], tmp)
        if not first:
            dn.add_(tmp)
        self.mm_nt(dup, w.w_up[k], t("tmpD", F32, (m, d.hidden)))
        dn.add_(t("tmpD", F32, (m, d.hidden)))

    def _seed_rows(self) -> None:
        """``kown`` / ``owned`` from the dataset ids."""
        d, w, t = self.d, self.w, self.t
        m = d.rows
        kown, owned, valid = t("kown", I64, (m,)), t("owned", BOOL, (m,)), t("valid", BOOL, (m,))
        torch.index_select(w.dataset_to_slot, 0, t("ds_row", I64, (m,)), out=kown)
        torch.ge(kown, 0, out=owned)
        owned.logical_and_(valid)

    def _norm_backward(
        self, x: torch.Tensor, xn: torch.Tensor, rstd: torch.Tensor, dn: torch.Tensor
    ) -> None:
        """``dn`` (dE/dxn) -> dE/dx in place, zero on padding rows."""
        d, w, t = self.d, self.w, self.t
        m = d.rows
        tmp, cvec, invalid = (
            t("tmpD", F32, (m, d.hidden)),
            t("cvec", F32, (m,)),
            t("invalid", BOOL, (m,)),
        )
        torch.mul(dn, xn, out=tmp)
        torch.mean(tmp, dim=-1, out=cvec)  # mean(dxhat * xhat) = mean(dn * xn_final)
        torch.mul(x, rstd.unsqueeze(1), out=tmp)  # xhat
        tmp.mul_(cvec.unsqueeze(1))
        dn.mul_(w.g_final)
        dn.sub_(tmp)
        dn.mul_(rstd.unsqueeze(1))
        dn.masked_fill_(invalid.unsqueeze(1), 0.0)

    # -------------------------------------------------------------------------------------------- forward
    def forward(
        self,
        x: torch.Tensor,
        sample_id: torch.Tensor,
        atomic_numbers: torch.Tensor,
        dataset_id: torch.Tensor,
        *,
        energy: torch.Tensor,
        forces: torch.Tensor | None = None,
        stress: torch.Tensor | None = None,
        dedh: torch.Tensor | None = None,
    ) -> None:
        d, w, t = self.d, self.w, self.t
        m, dd, i, k, out, s = d.rows, d.hidden, d.inter, d.slots, d.out, d.samples
        self._rows(sample_id, dataset_id)
        valid, invalid = t("valid", BOOL, (m,)), t("invalid", BOOL, (m,))
        sidc, ds_row = t("sidc", I64, (m,)), t("ds_row", I64, (m,))
        z_l, rowidx = t("z_l", I64, (m,)), t("rowidx", I64, (m,))
        z_l.copy_(atomic_numbers.reshape(-1))
        z_l.clamp_(0, w.elements - 1)
        # per-row dataset stats of the energy branch, all slots: (K, M)
        mu, sg = t("mu", F64, (k, m)), t("sg", F64, (k, m))
        torch.index_select(w.e_mean, 1, ds_row, out=mu)
        torch.index_select(w.e_std, 1, ds_row, out=sg)
        # final norm
        xn, rstd, sq = t("xn", F32, (m, dd)), t("rstd", F32, (m,)), t("sq", F32, (m, dd))
        torch.mul(x, x, out=sq)
        torch.mean(sq, dim=-1, out=rstd)
        rstd.add_(w.eps).rsqrt_()
        torch.mul(x, rstd.unsqueeze(1), out=xn)
        xn.mul_(w.g_final)
        gu, mid, tI = t("gu", F32, (m, 2 * i)), t("mid", F32, (m, i)), t("tI", F32, (m, i))
        okt, oall = t("okt", F32, (m, out)), t("oall", F32, (m, k, out))
        gate, up = gu[:, :i], gu[:, i:]
        if d.seed:
            self._seed_rows()
            t("ct", F64, (m,)).fill_(1.0)
        for s_k in range(k):
            self.mm_nn(xn, w.w_gate[s_k], gate)
            self.mm_nn(xn, w.w_up[s_k], up)
            torch.sigmoid(gate, out=tI)
            torch.mul(gate, tI, out=mid)
            mid.mul_(up)
            _mm_fp32(mid, w.w_down_eff[s_k], okt)
            torch.add(okt, w.b_down[s_k], out=oall[:, s_k, :])
            if d.seed:
                self._seed_slot(s_k, gate, up, oall[:, s_k, 0], s_k == 0, dedh)
        if d.seed:
            self._norm_backward(x, xn, rstd, dedh)
        # ------------------------------------------------------------------------------- energy (all slots)
        e64, ridx, esum = t("e64", F64, (k, m)), t("ridx", I64, (k, m)), t("E", F64, (k, s))
        e64.copy_(oall[..., 0].t())
        if w.e_transform == "arcsinh_atom":
            e64.clamp_(-ARCSINH_ATOM_CLAMP, ARCSINH_ATOM_CLAMP).sinh_()
        e64.mul_(sg).add_(mu)
        e64.masked_fill_(invalid.unsqueeze(0), 0.0)
        esum.zero_()
        esum.index_add_(1, sidc, e64)
        torch.mul(ds_row, w.elements, out=rowidx)
        rowidx.add_(z_l)
        torch.add(w.refs_base, rowidx.unsqueeze(0), out=ridx)
        torch.take(w.e_refs_flat, ridx, out=e64)
        e64.masked_fill_(invalid.unsqueeze(0), 0.0)
        esum.index_add_(1, sidc, e64)
        energy.copy_(esum.t())
        # ------------------------------------------------------------------------------ direct forces / stress
        if d.gradient:
            return
        if forces is not None:
            self._forces(forces.view(m, k, 3), oall, ds_row, invalid)
        if d.stress and stress is not None:
            self._stress(stress, oall, sidc, valid, invalid, dataset_id)

    def _forces(
        self, f_out: torch.Tensor, oall: torch.Tensor, ds_row: torch.Tensor, invalid: torch.Tensor
    ) -> None:
        d, w, t = self.d, self.w, self.t
        m, k = d.rows, d.slots
        fsg, fmu = t("fsg", F32, (k, m)), t("fmu", F32, (k, m))
        torch.index_select(w.f_std32, 1, ds_row, out=fsg)
        torch.index_select(w.f_mean32, 1, ds_row, out=fmu)
        sig, mean = fsg.t().unsqueeze(-1), fmu.t().unsqueeze(-1)  # (M, K, 1)
        raw = oall[..., 1:4]
        if w.f_transform == "arcsinh_norm":
            rn, rs, sc, cnd = (
                t("rn", F32, (m, k, 1)),
                t("rs", F32, (m, k, 1)),
                t("sc", F32, (m, k, 1)),
                t("cnd", BOOL, (m, k, 1)),
            )
            torch.linalg.vector_norm(raw, ord=2, dim=-1, keepdim=True, out=rn)
            torch.gt(rn, _NORM_EPS, out=cnd)
            torch.clamp_min(rn, _NORM_EPS, out=rs)
            torch.sinh(rn, out=sc)
            sc.div_(rs).mul_(sig)
            torch.where(cnd, sc, sig, out=sc)
            torch.mul(raw, sc, out=f_out)
        else:
            f_out.copy_(raw)
            if w.f_transform == "arcsinh":
                f_out.sinh_()
            f_out.mul_(sig).add_(mean)
        f_out.masked_fill_(invalid.view(m, 1, 1), 0.0)

    def _stress(self, st_out, oall, sidc, valid, invalid, dataset_id) -> None:
        d, w, t = self.d, self.w, self.t
        m, k, s = d.rows, d.slots, d.samples
        sbuf, sacc, nat, natc = (
            t("sbuf", F64, (m, k, 6)),
            t("sacc", F64, (s, k, 6)),
            t("nat", F32, (s,)),
            t("natc", F32, (s,)),
        )
        onev, ssg, smu, empty = (
            t("onev", F32, (m,)),
            t("ssg", F32, (k, s)),
            t("smu", F32, (k, s)),
            t("empty", BOOL, (s,)),
        )
        sbuf.copy_(oall[..., 4:10])
        sbuf.masked_fill_(invalid.view(m, 1, 1), 0.0)
        sacc.zero_()
        sacc.index_add_(0, sidc, sbuf)
        onev.copy_(valid)
        nat.zero_()
        nat.index_add_(0, sidc, onev)
        torch.clamp_min(nat, 1.0, out=natc)
        sacc.div_(natc.view(s, 1, 1))
        dsid = t("dsid", I64, (s,))
        torch.index_select(w.s_std32, 1, dsid, out=ssg)
        torch.index_select(w.s_mean32, 1, dsid, out=smu)
        # the pooling, the undo transform and the mean are fp64, rounded ONCE into the output (the per-sample sum of per-atom channels cancels: an fp32 pool alone cost ~3x the shipped
        # Blackwell head's stress error; the kernels pool in fp64 too)
        st64 = t("st64", F64, (k, s, 6))
        st64.copy_(sacc.permute(1, 0, 2))
        if w.s_transform == "arcsinh":
            st64.sinh_()
        st64.mul_(ssg.unsqueeze(-1).double()).add_(smu.unsqueeze(-1).double())
        torch.eq(nat, 0.0, out=empty)
        st64.masked_fill_(empty.view(1, s, 1), 0.0)
        st_out.copy_(st64)


_FP64_OVERRIDE: bool | None = (
    None  # tests / benchmarks: force (True) or forbid (False) the fp64 GEMMs; None = by device
)


@functools.lru_cache(maxsize=16)
def _fast_fp64(index: int) -> bool:
    """sm_80 (A100) / sm_90 (H100): fp64 GEMMs run at a practical rate; Blackwell and the consumer parts take the fp32-class path."""
    return torch.cuda.get_device_capability(index) in ((8, 0), (9, 0))


def _mm_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out = a @ b`` of fp32 operands. Hopper / Ampere: ONE fp64 GEMM rounded once to fp32 (the shipped Blackwell head is six_term-class, within ~1e-7 of the fp64 value; a true-fp32 GEMM sits up to 4x
    further out on single-crystal energies and large-M forces: the <= 2x-Blackwell per-row bar of the ports). Elsewhere (CPU, Blackwell, consumer GPUs): true fp32 (TF32 off for the call).

    SCOPE of the <= 2x-Blackwell bar: datacenter Hopper (sm_90) and Ampere (sm_80) only (release-1 scope). sm_86 / sm_89 / consumer parts and the CPU keep the true-fp32 GEMMs and are NOT held to the rule; the
    stress pooling is fp64 everywhere (it is cheap). The fp64 GEMMs cost +31 % (H100) / +37 % (A100) on the whole head call (geomean over the r2 head rows; worst 2.1x at M = 64, D = 2048)."""
    if a.is_cuda:
        use64 = (
            _FP64_OVERRIDE
            if _FP64_OVERRIDE is not None
            else _fast_fp64(
                a.device.index if a.device.index is not None else torch.cuda.current_device()
            )
        )
        if use64:
            out.copy_(torch.mm(a.double(), b.double()))
            return
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.mm(a, b, out=out)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
    else:
        torch.mm(a, b, out=out)


def mm_nn_fp32(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    _mm_fp32(a, w, out)


def mm_nt_fp32(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    _mm_fp32(a, w.t(), out)


__all__ = [
    "ARCSINH_ATOM_CLAMP",
    "ChainDims",
    "head_fwd_reference",
    "HeadChain",
    "HeapWorkspace",
    "mm_nn_fp32",
    "mm_nt_fp32",
]


def _dims(spec: ModelSpec, w: HeadWeights, rows: int, samples: int, **kw) -> ChainDims:
    return ChainDims(
        rows=rows, hidden=w.hidden, inter=w.inter, slots=w.slots, out=w.out, samples=samples,
        datasets=w.datasets, gradient=spec.head_kind == "gradient", **kw,
    )  # fmt: skip


def head_fwd_reference(
    spec: ModelSpec, weights: HeadWeights, inputs: HeadFwdInputs, *, want_saved: bool = False
) -> HeadFwdOutputs:
    """``head_fwd`` on the torch reference: energy ``(S, K)`` fp64, direct forces / stress, or (``want_saved``, gradient)
    the unit seed ``d_energy_d_h``."""
    x = inputs.x_last
    rows, dev = int(x.shape[0]), x.device
    samples = int(inputs.dataset_id.shape[0])
    gradient = spec.head_kind == "gradient"
    d = _dims(spec, weights, rows, samples, seed=bool(want_saved and gradient))
    f32 = torch.float32
    energy = torch.empty((samples, d.slots), dtype=torch.float64, device=dev)
    forces = None if gradient else torch.empty((1, rows, d.slots, 3), dtype=f32, device=dev)
    stress = torch.empty((d.slots, samples, 6), dtype=f32, device=dev) if d.stress else None
    dedh = torch.empty((rows, d.hidden), dtype=f32, device=dev) if d.seed else None
    chain = HeadChain(d, HeapWorkspace(dev), weights, mm_nn_fp32, mm_nt_fp32)
    chain.forward(
        x, inputs.sample_id, inputs.atomic_numbers, inputs.dataset_id,
        energy=energy, forces=forces, stress=stress, dedh=dedh,
    )  # fmt: skip
    return HeadFwdOutputs(energy=energy, forces=forces, stress=stress, d_energy_d_h=dedh)
