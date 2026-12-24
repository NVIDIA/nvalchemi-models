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

"""Torch implementation rows of ``gemm_core``: the default / high_precision GEMM phases and the row phases in torch (any device).

``TorchGemmPhases`` (default: bf16 operands, ``mm(out_dtype=fp32)`` + the epilogue in torch) and ``Ec32GemmPhases`` (high_precision: fp32
activations x bf16-valued weights) are the day-one implementation of every layer instance; ``TorchRowPhases`` is the split
form of P2 / P3 (the contract of ``the shared row kernels (rows_shared)``: exact +0.0 on masked rows). Not allocation-free.
Imports only stdlib and torch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.gemm.spec import BLK

__all__ = ["Ec32GemmPhases", "TorchGemmPhases", "TorchRowPhases"]

_MM_OUT_FP32: dict[str, bool] = {}


def mm_out_fp32_available(x: Tensor) -> bool:
    """``torch.mm(bf16, bf16, out_dtype=float32)`` (the fp32-epilogue GEMM; torch >= 2.8 on CUDA): probed once per
    device type. Measured on an L4 at (65536 x 2048) @ (2048 x 8192): 38.8 ms vs 47.9 for the GEMM plus a cast pass."""
    key = x.device.type
    hit = _MM_OUT_FP32.get(key)
    if hit is None:
        try:
            a = torch.ones((16, 16), dtype=torch.bfloat16, device=x.device)
            hit = torch.mm(a, a, out_dtype=torch.float32).dtype == torch.float32
        except Exception:  # noqa: BLE001 -- older torch / unsupported backend
            hit = False
        _MM_OUT_FP32[key] = hit
    return hit


def _mm32(a: Tensor, w: Tensor, out: Tensor | None = None, *, nt: bool = True) -> Tensor:
    """``a (M, K) @ w (N, K)^T`` (``nt``) or ``a (M, N) @ w (N, K)``, bf16 operands, fp32 result (cuBLASLt's fp32 epilogue on
    CUDA; elsewhere the fp32 GEMM of the bf16 values: every bf16 x bf16 product is exact in fp32, accumulation fp32)."""
    b = w.t() if nt else w
    if a.is_cuda and mm_out_fp32_available(a):
        if out is None:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b, out_dtype=torch.float32, out=out)
    r = a.float() @ b.float()
    return r if out is None else out.copy_(r)


def _mm16(a: Tensor, b: Tensor, out: Tensor) -> None:
    """``out (bf16) = a (M, N) @ b (N, K)``: bf16 operands, fp32 accumulation, rounded once."""
    if a.is_cuda and out.is_contiguous():
        torch.mm(a, b, out=out)
    else:
        out.copy_(
            a.float() @ b.float() if not a.is_cuda else torch.mm(a, b, out_dtype=torch.float32)
        )


def _save_buf(save, shape: tuple, dtype: torch.dtype, device) -> Tensor | None:
    if save is None or save is False:
        return None
    if save is True:
        return torch.empty(shape, dtype=dtype, device=device)
    if tuple(save.shape) != tuple(shape) or save.dtype != dtype or not save.is_contiguous():
        raise ValueError(
            f"save: expected a contiguous {dtype} {tuple(shape)}, got {save.dtype} {tuple(save.shape)}"
        )
    return save


def _bf16_once(t: Tensor) -> Tensor:
    return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)


def _head_norm_bwd(
    qk: Tensor, dq: Tensor, dk: Tensor, g_q: Tensor, g_k: Tensor, hq: int, eps: float
) -> Tensor:
    """Head-norm backward of the packed pre-norm ``qk (M, 2 hq DH)``: ``(M, 2, hq, DH)`` fp32 cotangent of ``[q | k]``."""
    m, dh = qk.shape[0], int(g_q.shape[0])
    x = qk.view(m, 2, hq, dh)
    inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(eps))
    wg = torch.stack([dq.transpose(0, 1).float() * g_q, dk.transpose(0, 1).float() * g_k], 1)
    return inv * (wg - x * (inv * inv * (wg * x).mean(-1, keepdim=True)))


class TorchGemmPhases:
    """Default-class reference: the four GEMM phases in torch (bf16 operands, ``mm(out_dtype=fp32)`` + the epilogue in torch). Any
    device. Activations may be row-STRIDED views (``STRIDED_A``). NOT allocation-free (temporaries)."""

    name = "torch"
    STRIDED_A = True

    @staticmethod
    def run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, *, pdl=False, save=None, scatter=False):
        if scatter:
            raise NotImplementedError("the torch phases do not scatter")
        m, dh, hq = x.shape[0], int(g_q.shape[0]), int(hq)
        qd = hq * dh
        gw = (w_qkv.shape[0] - 3 * qd) // 2
        acc = _mm32(x, w_qkv)
        y.copy_(acc)
        shape = (m, 2, hq, dh)
        pre = acc.as_strided(shape, (acc.stride(0), qd + gw, dh, 1))
        qk = _save_buf(save, (m, 2 * qd), torch.float32, x.device)
        if qk is not None:
            qk.view(shape).copy_(pre)
        n = F.rms_norm(pre, (dh,), None, float(eps))
        y2 = y.as_strided(shape, (y.stride(0), qd + gw, dh, 1), y.storage_offset())
        torch.mul(n[:, 0], g_q, out=y2[:, 0])
        torch.mul(n[:, 1], g_k, out=y2[:, 1])
        return qk

    @staticmethod
    def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
        _mm32(o, w_o, out=y)
        y.add_(_mm32(dmom.to(torch.bfloat16), w_dv))

    @staticmethod
    def run_gate_up(x, w_gu, h, *, pdl=False, save=None):
        m = x.shape[0]
        acc = _mm32(x, w_gu)
        gu = _save_buf(save, (m, w_gu.shape[0]), torch.bfloat16, x.device)
        if gu is not None:
            gu.copy_(acc)
        acc = acc.view(m, -1, 2, BLK)
        torch.mul(F.silu(acc[:, :, 0]), acc[:, :, 1], out=h.view(m, -1, BLK))
        return gu

    @staticmethod
    def run_down(h, w_d, y, *, pdl=False):
        _mm32(h, w_d, out=y)

    @staticmethod
    def run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w_qkv, g_q, g_k, hq, eps, dx, *, pdl=False):
        m, dh, hq = qk.shape[0], int(g_q.shape[0]), int(hq)
        qd, gw = hq * dh, int(dgq.shape[1])
        n = 3 * qd + 2 * gw
        dqk = _head_norm_bwd(qk, dq, dk, g_q, g_k, hq, eps)
        d = torch.empty((m, n), dtype=torch.bfloat16, device=dx.device)
        d.as_strided((m, 2, hq, dh), (n, qd + gw, dh, 1)).copy_(dqk)
        d[:, qd : qd + gw].copy_(dgq)
        d[:, 2 * qd + gw : 3 * qd + gw].view(m, hq, dh).copy_(dv.transpose(0, 1))
        d[:, 3 * qd + gw :].copy_(dgk)
        _mm32(d, w_qkv, out=dx, nt=False)

    @staticmethod
    def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False):
        dy16 = _bf16_once(dy)
        _mm16(dy16, w_o, go)
        _mm32(dy16, w_dv, out=gd, nt=False)

    @staticmethod
    def run_gate_up_bwd(dh, gu, w_gu, dx, *, pdl=False):
        m = gu.shape[0]
        acc = gu.float().view(m, -1, 2, BLK)
        g, u = acc[:, :, 0], acc[:, :, 1]
        t = dh.float().view(m, -1, BLK)
        d = torch.empty(gu.shape, dtype=torch.bfloat16, device=dx.device)
        dv_ = d.view(m, -1, 2, BLK)
        dv_[:, :, 0].copy_(torch.ops.aten.silu_backward(t * u, g))
        torch.mul(t, F.silu(g), out=dv_[:, :, 1])
        _mm32(d, w_gu, out=dx, nt=False)

    @staticmethod
    def run_down_bwd(dy, w_d, dh, *, pdl=False):
        _mm16(_bf16_once(dy), w_d, dh)


class Ec32GemmPhases:
    """High-precision reference: fp32 activations, cotangents and saved state; every product an fp32 matmul against the bf16-valued
    weight (exact in fp32). The class's definition (bf16 weight x fp32 activation, fp32 accumulation) without the 3-term
    split: the oracle the three_term kernels are measured against. Any device. NOT allocation-free."""

    name = "torch-fp32"
    STRIDED_A = False

    @staticmethod
    def _mm(a, w):
        return a.float().contiguous() @ w.float().t()

    @staticmethod
    def _mm_t(p, w):
        return p.float().contiguous() @ w.float()

    @staticmethod
    def run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, *, pdl=False, save=None, scatter=False):
        if scatter:
            raise NotImplementedError("the torch phases do not scatter")
        m, dh, hq = x.shape[0], int(g_q.shape[0]), int(hq)
        qd = hq * dh
        gw = (w_qkv.shape[0] - 3 * qd) // 2
        acc = Ec32GemmPhases._mm(x, w_qkv)
        shape = (m, 2, hq, dh)
        pre = acc.as_strided(shape, (acc.stride(0), qd + gw, dh, 1))
        qk = _save_buf(save, (m, 2 * qd), torch.float32, x.device)
        if qk is not None:
            qk.view(shape).copy_(pre)
        y.copy_(acc)
        n = F.rms_norm(pre, (dh,), None, float(eps))
        y2 = y.as_strided(shape, (y.stride(0), qd + gw, dh, 1), y.storage_offset())
        torch.mul(n[:, 0], g_q, out=y2[:, 0])
        torch.mul(n[:, 1], g_k, out=y2[:, 1])
        return qk

    @staticmethod
    def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
        y.copy_(Ec32GemmPhases._mm(o, w_o))
        y.add_(Ec32GemmPhases._mm(dmom, w_dv))

    @staticmethod
    def run_gate_up(x, w_gu, h, *, pdl=False, save=None):
        m = x.shape[0]
        acc = Ec32GemmPhases._mm(x, w_gu)
        gu = _save_buf(save, (m, w_gu.shape[0]), torch.float32, x.device)
        if gu is not None:
            gu.copy_(acc)
        acc = acc.view(m, -1, 2, BLK)
        torch.mul(F.silu(acc[:, :, 0]), acc[:, :, 1], out=h.view(m, -1, BLK))
        return gu

    @staticmethod
    def run_down(h, w_d, y, *, pdl=False):
        y.copy_(Ec32GemmPhases._mm(h, w_d))

    @staticmethod
    def run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w_qkv, g_q, g_k, hq, eps, dx, *, pdl=False):
        m, dh, hq = qk.shape[0], int(g_q.shape[0]), int(hq)
        qd = hq * dh
        dqk = _head_norm_bwd(qk, dq, dk, g_q, g_k, hq, eps)
        p = torch.cat([dqk[:, 0].reshape(m, qd), dgq.float(), dqk[:, 1].reshape(m, qd),
                       dv.transpose(0, 1).reshape(m, qd).float(), dgk.float()], 1)  # fmt: skip
        dx.copy_(Ec32GemmPhases._mm_t(p, w_qkv))

    @staticmethod
    def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False):
        go.copy_(Ec32GemmPhases._mm_t(dy, w_o))
        gd.copy_(Ec32GemmPhases._mm_t(dy, w_dv))

    @staticmethod
    def run_gate_up_bwd(dh, gu, w_gu, dx, *, pdl=False):
        m = gu.shape[0]
        acc = gu.float().view(m, -1, 2, BLK)
        g, u = acc[:, :, 0], acc[:, :, 1]
        t = dh.float().view(m, -1, BLK)
        p = torch.stack([torch.ops.aten.silu_backward(t * u, g), t * F.silu(g)], 2).reshape(m, -1)
        dx.copy_(Ec32GemmPhases._mm_t(p, w_gu))

    @staticmethod
    def run_down_bwd(dy, w_d, dh, *, pdl=False):
        dh.copy_(Ec32GemmPhases._mm_t(dy, w_d))


class TorchRowPhases:
    """The two row phases (and the input norm) in torch, the contract of ``the shared row kernels (rows_shared)``: exact +0.0 on
    masked rows. Any device."""

    name = "torch"

    @staticmethod
    def supports(x) -> bool:
        return True

    @staticmethod
    def run_input_norm(x, g, eps, mask, xn, *, pdl=False):
        live = (mask != 0).unsqueeze(-1)
        n = F.rms_norm(x, (x.shape[-1],), g, float(eps))
        xn.copy_(torch.where(live, n, torch.zeros_like(n)))

    @staticmethod
    def run_residual_norms(y, x, g_a, g_b, eps, mask, x_out, n_out, *, scalar=None, pdl=False):
        d = x.shape[-1]
        live = (mask != 0).unsqueeze(-1)
        v = x + F.rms_norm(y, (d,), g_a, float(eps))
        if scalar is not None:
            v = v * scalar
        v = torch.where(live, v, torch.zeros_like(v))
        n = F.rms_norm(v, (d,), g_b, float(eps))
        x_out.copy_(v)
        n_out.copy_(torch.where(live, n, torch.zeros_like(n)))

    @staticmethod
    def _rms_bwd(v: Tensor, g: Tensor, dn: Tensor, eps: float) -> Tensor:
        r = torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + float(eps))
        c = r * (v * g * dn).mean(-1, keepdim=True)
        return r * (g * dn - v * r * c)

    @staticmethod
    def run_input_norm_bwd(dn, x, g, eps, mask, dx, *, dx_res=None, pdl=False):
        live = (mask != 0).unsqueeze(-1)
        d = TorchRowPhases._rms_bwd(x, g, dn.float(), eps)
        if dx_res is not None:
            d = d + dx_res
        dx.copy_(torch.where(live, d, torch.zeros_like(d)))

    @staticmethod
    def run_residual_norms_bwd(
        dn, dx_out, y, x_out, g_a, g_b, eps, mask, dy, dx, *, scalar=None, pdl=False
    ):
        live = (mask != 0).unsqueeze(-1)
        dv = TorchRowPhases._rms_bwd(x_out, g_b, dn.float(), eps)
        if dx_out is not None:
            dv = dv + dx_out
        if scalar is not None:
            dv = dv * scalar
        dv = torch.where(live, dv, torch.zeros_like(dv))
        dx.copy_(dv)
        dyv = TorchRowPhases._rms_bwd(y, g_a, dv, eps)
        dy.copy_(torch.where(live, dyv, torch.zeros_like(dyv)))
