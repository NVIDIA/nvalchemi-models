# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Radial weights for the lean modes as one Hopper wgmma GEMM (vendored CUTLASS persistent GEMM).

    C[p, c] = Σ_k A[p, k] B[c, k],  K = 192:
        A row = [h2_lo | h2_hi | h2_hi]                (fp16, 64 each)
        B row = [w_hi  | w_lo  | w_hi ] of column c    (fp16, W3[:, c] · 2^-s_c split into hi + lo)

so C = h2 · W3[:, c] · 2^-s_c with the same 3-term fp16 split as kernels/radial.py, accumulated by the
tensor cores in one chain (no per-k16 fresh accumulator: about 3x larger, still fp32-level, error). The per-column factor 2^s_c is not applied here: every weight column feeds exactly one
message channel, so it is folded into the rows of the layer's Lin2 weights (exact, powers of 2),
which serve both the forward (Lin2) and the backward (Lin2ᵀ). See FastEngine._lin2_scaled.

precision='bf16x6' (FastEngine(radial_precision='bf16x6')): FP32-faithful variant.
A row = [tiny | small | big | small | big | big] of h2 in BF16, B row =
[w_big | w_small | w_tiny | w_big | w_small | w_big], K = 384: the six products with piece indices
i + j ≤ 2, smallest first. Twice the tensor-core work of fp16x3.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.cute.runtime import from_dlpack

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel

from . import kcache
from ._compilation import compile_once
from .conv_fwd import split_f16


def _gemm_class():
    from ._dense_gemm_persistent import HopperWgmmaGemmPersistentKernel

    return HopperWgmmaGemmPersistentKernel


def column_exponents(w3):
    """s_c = floor(log2 max_k |W3[k, c]|), as in conv_fwd.pack_unit_weights."""
    W = w3.double().T
    amax = W.abs().amax(1)
    return torch.where(
        amax > 0, torch.floor(torch.log2(amax.clamp(min=1e-300))), torch.zeros_like(amax)
    )


def a_rows(h2):
    """[M, 64] int32 (32 hi pairs, 32 lo pairs) → [M, 96] int32 = fp16 [lo | hi | hi]: the two small
    cross terms accumulate first, so the chained tensor-core accumulator truncates them while it is
    still small (pairs with B rows [w_hi | w_lo | w_hi])."""
    return torch.cat([h2[:, 32:], h2[:, :32], h2[:, :32]], 1)


class RadialGemm:
    """One layer: C[M, n_w] (fp32) = A[M, 192] (fp16) · Bᵀ, launched on the current torch stream."""

    def __init__(self, w3, tile=(128, 256), precision="fp16x3"):
        self.n_w = w3.shape[1]
        self.precision = precision
        s = column_exponents(w3)
        ws = w3.double().T * torch.pow(2.0, -s)[:, None]
        if precision == "bf16x6":
            big = ws.to(torch.bfloat16)
            r1 = ws - big.double()
            small = r1.to(torch.bfloat16)
            tiny = (r1 - small.double()).to(torch.bfloat16)
            self.B = torch.cat(
                [big, small, tiny, big, small, big], 1
            ).contiguous()  # [n_w, 384] bf16
        else:
            hi, lo = split_f16(ws)
            self.B = torch.cat([hi, lo, hi], 1).half().contiguous()  # [n_w, 192]
        self.scale = torch.pow(2.0, s).float()  # per column
        self.tile = tile
        self.fn = None

    @staticmethod
    def _cu(t):
        return from_dlpack(t.unsqueeze(-1), assumed_align=16).mark_layout_dynamic(leading_dim=1)

    def __call__(self, A, C):
        """A: [M, 96] int32 rows (fp16x3, a_rows / split3) or [M, 192] int32 rows (bf16x6, split6);
        C: [M * n_w] or [M, n_w] fp32."""
        M = A.shape[0]
        if self.precision == "bf16x6":
            a = self._cu(A.view(torch.bfloat16).view(M, 384))
        else:
            a = self._cu(A.view(torch.float16).view(M, 192))
        b = self._cu(self.B)
        c = self._cu(C.view(M, self.n_w))
        stream = cuda.CUstream(torch.cuda.current_stream(A.device).cuda_stream)
        if self.fn is None:
            key = ("radial_gemm", self.n_w, self.tile, self.precision, str(A.device))
            name = kcache.digest(key, "cute tensors, explicit stream")

            def build():
                gemm = _gemm_class()(cutlass.Float32, self.tile, (1, 1), 1, False)
                fn = compile_kernel(
                    cute.compile,
                    gemm,
                    a,
                    b,
                    c,
                    utils.HardwareInfo().get_max_active_clusters(1),
                    stream,
                )
                kcache.store(name, fn, ffi=False)
                return fn

            self.fn = compile_once(key, name, lambda n: kcache.load(n, ffi=False), build)
        self.fn(a, b, c, stream)
