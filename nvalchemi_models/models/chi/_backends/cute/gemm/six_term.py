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

"""The fp32-class (``six_term``) implementation rows of ``gemm_core``: instances embedding_readout_in / embedding_readout_out (embedding readout), F8 / F9 (direct head)
and the pair-kernel primitives the head chain's slot-wise F8 / B9 glue and the embedding's occ / moment linears use.

Two entries: the pre-split family GEMM (``..six_term_mm``: weights split once into bf16 hi / mid / lo planes, Plane sets are cached per fp32 master (``pieces_of``); a
:class:`~..pack.WeightPack` built by :func:`~..pack.prepare` registers its planes here (:func:`kernel_planes`), so the resident
copy is shared. ON where the A/B wins (:data:`ENABLED`; tests patch it). Imports only torch and
``nvalchemi_models.models.chi._cute``.
"""

from __future__ import annotations

import threading
from typing import Any

import torch

from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm
from nvalchemi_models.models.chi._backends.cute.gemm.six_term_matmul import (
    _layout_ok,
    _pieces_as_bnk,
    _prefer_fp32,
    six_term_kernel_available,
    six_term_matmul,
    split_weight,
)

_LOCK = threading.Lock()
_PIECES: dict[tuple, tuple[torch.Tensor, tuple | None]] = {}
W_EPI = 16  # the family's output row stride granule (padded arena rows)


def pair_available(device: torch.device | str) -> bool:
    """CUDA device + the CuTe DSL + an engine of the family on this arch (tcgen05 sm100, wgmma sm90, mma sm80): the pre-split pair kernel can run."""
    dev = torch.device(device)
    if dev.type != "cuda" or not six_term_kernel_available():
        return False
    try:
        return x6_gemm.impl_for(dev) != "none"
    except Exception:  # noqa: BLE001 -- no DSL / no kernel: the caller keeps its fallback row
        return False


def kernel_planes(master: torch.Tensor) -> torch.Tensor | None:
    """``(3, N, K)`` stacked pair-kernel planes of an fp32 master (the SAME bits as :func:`pieces_of`), cached under the master so
    ``pieces_of(master)`` returns views of this one resident copy; ``None`` off the kernel path."""
    p = pieces_of(master)
    if p is None:
        return None
    stacked = torch.stack(list(p))
    key = (master.data_ptr(), tuple(master.shape), tuple(master.stride()), master.device)
    with _LOCK:
        _PIECES[key] = (master, tuple(stacked[i] for i in range(3)))
    return stacked


def pieces_of(w: torch.Tensor) -> tuple | None:
    """bf16 (hi, mid, lo) of the fp32 weight ``w`` (same shape; ``None`` where the kernel does not take its layout), cached."""
    key = (w.data_ptr(), tuple(w.shape), tuple(w.stride()), w.device)
    hit = _PIECES.get(key)
    if hit is None or hit[0] is not w and hit[0].data_ptr() != w.data_ptr():
        with _LOCK:
            hit = _PIECES.get(key)
            if hit is None:
                hit = _PIECES[key] = (w, split_weight(w))
    return hit[1]


def _presplit_into(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, *, w_is_kn: bool) -> bool:
    """The pair kernel straight into ``out`` when every precondition of ``six_term_mm.six_term_mm_cuda``'s presplit branch holds
    (not skinny / small, tcgen05, weight pieces in a layout the kernel takes, aligned operands and output); else ``False``."""
    m, k = a.shape
    n = out.shape[1]
    if _prefer_fp32(m, n, k, a.device):
        return False
    if x6_gemm.impl_for(a.device) == "none" or not _layout_ok(a) or out.stride(1) != 1:
        return False
    if not (out.stride(0) % W_EPI == 0 and out.stride(0) >= n and out.data_ptr() % 16 == 0):
        return False
    p = pieces_of(w)
    if p is None:
        return False
    if w_is_kn:
        views = _pieces_as_bnk(p, n, k)
    else:
        v = p[0]
        views = (
            p
            if (v.stride(1) == 1 and v.stride(0) % 8 == 0 and k % 8 == 0 and v.data_ptr() % 16 == 0)
            else None
        )
    if views is None:
        return False
    if not x6_gemm.admits(m, n, k):
        return False
    x6_gemm.run_presplit(a, *views, out)
    return True


def linear(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor) -> None:
    """``out = x @ w^T + bias`` in the six_term arithmetic (``six_term_mm.six_term_matmul`` on
    the same operands and pre-split pieces, then the bias add): ``x (M, K)`` fp32, ``w (N, K)``, ``out (M, N)``. The kernel
    writes straight into ``out`` where it can (no result copy); skinny / small shapes take ``six_term_matmul`` itself."""
    a = x if x.is_contiguous() else x.contiguous()
    if _presplit_into(a, w, out, w_is_kn=False):
        if bias is not None:
            out.add_(bias)
        return
    p = pieces_of(w)
    y = six_term_matmul(a, w.t(), None if p is None else tuple(t.t() for t in p))
    if bias is None:
        out.copy_(y)
    else:
        torch.add(y, bias, out=out)


def dgrad(g: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``g (M, N) @ w (N, K)`` on the six_term split (the data gradient of :func:`linear`)."""
    a = g if g.is_contiguous() else g.contiguous()
    return six_term_matmul(a, w, pieces_of(w))


ENABLED = True  # the row is on (a test patches the module constant to take the next row)


def enabled() -> bool:
    return bool(ENABLED)


def load() -> Any:
    """The family bundle's ``main`` (ONE import, shared with :mod:`nvalchemi_models.models.chi._backends.cute.embedding.six_term_gemm`)."""
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device")
    return x6_gemm.family()


def core_available(device: torch.device | str) -> str | None:
    """None = usable; else the reason (disabled / no pair kernel / Blackwell: no act engine / the bundle does not load)."""
    if not enabled():
        return "disabled (ENABLED is False)"
    if not pair_available(device):
        return "no six_term pair kernel (CPU / no DSL / not sm100 / sm90 / sm80)"
    why = x6_gemm.act_available(device)
    if why is not None:  # Blackwell: no act engine; the next readout row serves
        return why
    try:
        load()
    except Exception as e:  # noqa: BLE001
        return f"does not load ({type(e).__name__}: {str(e)[:120]})"
    return None
