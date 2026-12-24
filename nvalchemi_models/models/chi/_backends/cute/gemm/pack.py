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

"""``WeightPack`` and :func:`prepare`: ONE resident pack per linear.

Planes are bf16, row-major ``(T, N, K_seg)`` with K contiguous (``nn.Linear``'s ``(out, in)`` order); ``T = 1`` for the default
(``bf16``) and high_precision (``three_term``) classes, ``T = 3`` for ``six_term`` (``w_h + w_m + w_l`` of the fp32 master, RNE, exact). The
same buffer serves the forward and ``trans_w`` and every strategy. A multi-segment pack (``o_dv``: ``W_o | W_dv``) keeps one
plane per K segment (the installed kernels take one pointer per segment); logical ``(k0, k_len, k_pad)`` metadata follows the
spec's 64-padded layout, and :meth:`WeightPack.padded` builds the zero-padded concatenation once for a kernel that wants it.
Imports only torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.gemm.spec import Precision

__all__ = ["WeightPack", "prepare", "split_six_term"]

_N_MULT, _K_MULT = 128, 64


def _ceil(n: int, m: int) -> int:
    return -(-n // m) * m


def split_six_term(w: Tensor) -> Tensor:
    """``(3, N, K)`` bf16 planes ``(w_h, w_m, w_l)`` of an fp32 master, each the RNE remainder of the previous: exact sum."""
    w32 = w.detach().to(torch.float32)
    hi = w32.to(torch.bfloat16)
    r = w32 - hi.to(torch.float32)
    mid = r.to(torch.bfloat16)
    lo = (r - mid.to(torch.float32)).to(torch.bfloat16)
    return torch.stack([hi, mid, lo])


def _kernel_planes(master: Tensor) -> Tensor | None:
    """The pair kernel's own pre-split planes stacked ``(3, N, K)`` (same bits as ``six_term_mm.split_weight``), registered so
    the model-side ``pieces_of`` cache reuses them (one resident copy); ``None`` off the kernel path."""
    from nvalchemi_models.models.chi._backends.cute.gemm import six_term as x6

    return x6.kernel_planes(master)


@dataclass(frozen=True, eq=False)
class WeightPack:
    """The resident weight of one linear.

    Attributes:
        planes: One ``(T, N, k_len)`` bf16 tensor per K segment (views of the caller's weight for ``T = 1``).
        n / k: Logical sizes (``k`` = sum of the segments' ``k_len``).
        k_segments: ``(k0, k_len, k_pad)`` per segment, ``k_pad`` the 64-multiple of the spec's padded layout.
        row_order: ``plain`` | ``gu128`` (gate / up interleaved by 128 rows) | ``qkv`` (``[q | gq | k | v | gk]``).
        exact_bf16: ``six_term`` only: the master is bf16-valued (planes 1, 2 exactly zero), CHECKED at prepare, never assumed;
            only then may a plan run the three_term mainloop.
        master: The fp32 master of a ``six_term`` pack (reference / checks); ``None`` otherwise.
    """

    planes: tuple[Tensor, ...]
    n: int
    k: int
    precision: Precision
    k_segments: tuple[tuple[int, int, int], ...] = ()
    row_order: str = "plain"
    exact_bf16: bool = False
    master: Tensor | None = field(default=None, repr=False)

    @property
    def w(self) -> Tensor:
        """The single plane ``(T, N, K)`` of a one-segment pack."""
        if len(self.planes) != 1:
            raise ValueError("multi-segment pack: use .planes (one per K segment) or .padded()")
        return self.planes[0]

    @property
    def t(self) -> int:
        return int(self.planes[0].shape[0])

    @property
    def n_pad(self) -> int:
        return _ceil(self.n, _N_MULT)

    @property
    def k_pad(self) -> int:
        return sum(s[2] for s in self.k_segments)

    @property
    def device(self) -> torch.device:
        return self.planes[0].device

    def plane(self, seg: int = 0, t: int = 0) -> Tensor:
        """The 2-D ``(N, k_len)`` plane ``t`` of segment ``seg``."""
        return self.planes[seg][t]

    def values(self) -> Tensor:
        """The fp64 weight ``(N, K)`` the pack DEFINES (planes summed, segments concatenated along K)."""
        segs = [p.double().sum(0) for p in self.planes]
        return segs[0] if len(segs) == 1 else torch.cat(segs, 1)

    def padded(self) -> Tensor:
        """``(T, N_pad, K_pad)`` zero-padded concatenation (built on demand; a kernel's replacement layout, not resident by default)."""
        out = torch.zeros(self.t, self.n_pad, self.k_pad, dtype=torch.bfloat16, device=self.device)
        for p, (k0, kl, _) in zip(self.planes, self.k_segments, strict=True):
            out[:, : p.shape[1], k0 : k0 + kl] = p
        return out


def prepare(
    weights: Tensor | Sequence[Tensor],
    precision: Precision,
    *,
    row_order: str = "plain",
    round_to_bf16: bool = False,
) -> WeightPack:
    """Build the pack of one linear.

    Args:
        weights: ``(N, K)`` tensor, or one per K segment (``o_dv``: ``[W_o, W_dv]``, equal ``N``).
        precision: ``BF16`` / ``THREE_TERM``: bf16 weights as given (a non-bf16 input is REFUSED unless ``round_to_bf16``: rounding
            a master is a model-definition decision, D6); ``SIX_TERM``: fp32 masters split into three planes.
        row_order: ``plain`` | ``gu128`` | ``qkv`` metadata of the row layout the caller built.
    """
    segs = [weights] if isinstance(weights, Tensor) else list(weights)
    n = int(segs[0].shape[0])
    if any(int(s.shape[0]) != n or s.dim() != 2 for s in segs):
        raise ValueError("prepare: every K segment is a 2-D (N, k_len) tensor with the same N")
    planes: list[Tensor] = []
    master = None
    exact = False
    for s in segs:
        if precision is Precision.SIX_TERM:
            if len(segs) > 1:
                raise NotImplementedError(
                    "six_term multi-segment packs are not needed by any instance"
                )
            master = s.detach().to(torch.float32)
            p = _kernel_planes(master)
            if p is None:
                p = split_six_term(master)
            exact = bool((p[1:] == 0).all())
            planes.append(p)
        else:
            if s.dtype != torch.bfloat16:
                if not round_to_bf16:
                    raise TypeError(
                        f"prepare({precision.value}) takes bf16 weights, got {s.dtype} (round_to_bf16=True to round)"
                    )
                s = s.to(torch.bfloat16)
            planes.append(s.detach().unsqueeze(0))
    ks, k0 = [], 0
    for p in planes:
        kl = int(p.shape[2])
        ks.append((k0, kl, _ceil(kl, _K_MULT)))
        k0 += kl
    return WeightPack(tuple(planes), n, k0, precision, tuple(ks), row_order, exact, master)
