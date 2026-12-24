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

"""Native implementation rows of ``gemm_core``: the loaders and the entry adapters of the installed bundles.

Each loader returns an *entries object* with the phase entries the installed kernels expose (``run_qkv_norm`` / ``run_o_dv`` /
``run_gate_up`` / ``run_down`` and the ``_bwd`` forms); :mod:`..plan` maps an instance onto the entry (attention_qkv -> ``run_qkv_norm``,
attention_output -> ``run_o_dv`` ...). These kernels fuse FUSED_EMBEDDING / E3 / P4 / P5 / the dead-head scatter and read PLAIN A: P2 / P3 run as the split
rows pre-pass (the shared row kernels of the fused bundles). Imports only stdlib, torch and ``nvalchemi_models.models.chi._cute``.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import threading
from typing import Any

import torch

from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
from nvalchemi_models.models.chi._kernels._layout import arch_dir_name, op_dir
from nvalchemi_models.models.chi._kernels._loading import BUNDLES, LOCK, import_bundle

# The Hopper / Ampere default-class backward GEMMs (B4-B7) on cuBLASLt.
#
# The four phase entries of :class:`~.runners.FusedPhaseRunner` with the GEMM on :func:`nvalchemi_models.models.chi._backends.cute.gemm.kernels.mm` (bf16 operands,
# fp32 compute, destination passing, graph capturable) and the operand prologues on the CuTe bundle ``small_m_gemm_bwd/kernel/sm90``
# or ``sm80`` (``run_p5_bf16``: the head-norm backward packed ``[q | gq | k | v | gk]`` cotangent; ``run_p4_bf16``: the SwiGLU backward),
# each writing the bf16 operand once; attention_output_backward / mlp_down_backward take ``p3=`` (the fused path of the runner) and build their bf16 operand with the bundle's
# ``run_p3_bf16`` (the residual-norm backward, which also writes ``dt_out``). No torch op beyond the operand allocations.
#
# Why: fp32 operands through HBM, untuned above M 1024, three_term for default mlp_gate_up_backward on sm80) and none
# fused its prologue at those shapes.


_BF16 = torch.bfloat16


def _bf16(t: torch.Tensor, what: str) -> torch.Tensor:
    if t.dtype != _BF16:
        raise TypeError(
            f"cublaslt default bwd: {what} must be bf16 (the default class operand), got {t.dtype}"
        )
    return t


class CublasSpBwd:
    """Default-class backward entries: CuTe prologue (bundle ``pro``) + cuBLASLt GEMM."""

    STRIDED_A = True

    def __init__(self, pro: Any, name: str) -> None:
        self.pro = pro
        self.name = name

    def run_qkv_norm_bwd(
        self, dq, dk, dv, dgq, dgk, qk, w_qkv, g_q, g_k, hq, eps, dx, *, pdl=False
    ):
        p = torch.empty((qk.shape[0], w_qkv.shape[0]), dtype=_BF16, device=dx.device)
        self.pro.run_p5_bf16(dq, dk, dv, dgq, dgk, qk, g_q, g_k, hq, eps, p, pdl=pdl)
        mm(p, w_qkv, dx, nt=False)

    def _p3_operand(self, dy, p3, like: torch.Tensor) -> torch.Tensor:
        """The bf16 A of attention_output_backward / mlp_down_backward: the fused P3 (residual-norm backward) on the bundle when the runner hands ``p3``, else the composed
        rows pre-pass's bf16 ``a_norm``."""
        if p3 is None:
            return _bf16(dy, "dy")
        dn = p3[1]
        a = torch.empty(dn.shape, dtype=_BF16, device=like.device)
        self.pro.run_p3_bf16(p3, a)
        return a

    def run_o_dv_bwd(self, dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
        a = self._p3_operand(dy, p3, gd)
        mm(
            a, w_o, go, nt=False
        )  # go may be the dead-head column slice (row-strided): the layout's ld
        mm(a, w_dv, gd, nt=False)

    def run_gate_up_bwd(self, dh, gu, w_gu, dx, *, pdl=False):
        p = torch.empty(gu.shape, dtype=_BF16, device=dx.device)
        self.pro.run_p4_bf16(dh, gu, p, pdl=pdl)
        mm(p, w_gu, dx, nt=False)

    def run_down_bwd(self, dy, w_d, dh, *, pdl=False, p3=None):
        mm(self._p3_operand(dy, p3, dh), w_d, dh, nt=False)


# The standalone row-phase entries over the ONE home of the row kernels: the fused GEMM bundles.
#
# ``run_input_norm`` / ``run_residual_norms`` are the fused bundle's ``layer_fwd_three_term_prologue_rows.run_p2`` (PRO 1 / 2 / 3) and
# ``run_residual_norms_bwd`` its ``layer_bwd_three_term_prologue_rows.run_p3``: the same kernels the fused prologue entries launch, called without their GEMM.
# fp32 destinations run the high_precision bundles' kernels, bf16 ones the default bundles' own (no cast). The one
# entry ``run_input_norm_bwd`` (the plain input-norm backward of layer 0, the unfused embedding route) is the high_precision bundle's ``layer_bwd_three_term_prologue_rows.run_p3_in``.
# ``pdl`` is accepted and ignored (the row launches are plain).
#
# PER-OP AVAILABILITY: the arch's bundle provides the ops it carries. An op the
# bundle lacks, or a shape outside its kernel's contract (the H/A ``R.supports_p2`` / ``P.p3_contract`` / ``P.supports_p3_in``), is the TYPED refusal
# ``BundleUnsupported(code="rows_not_native")`` naming the op and the reason: never a silent torch twin inside a native step (``TorchRowPhases`` stays the
# torch reference of the reference stages and the tests' oracle). :meth:`SharedRows.route_summary` counts the native calls and the refusals per op.
# An op is picked up as DATA: it only needs its entry on the bundle (``R.run_p2`` / ``P.run_p3`` / ``P.run_p3_in``).
# Imports only torch (and the package's own contracts).


_F32 = torch.float32
ROWS_NOT_NATIVE = (
    "rows_not_native"  # BundleUnsupported.code: a row op the arch's bundle cannot serve
)


class SharedRows:
    """The ``mega_rows`` entry contract (``run_input_norm`` / ``run_residual_norms`` / ``run_input_norm_bwd`` /
    ``run_residual_norms_bwd``) over the fused bundles: an fp32 destination uses the three_term (high_precision) bundles' ``layer_fwd_three_term_prologue_rows`` / ``layer_bwd_three_term_prologue_rows``,
    a bf16 destination (the default operands) the default bundles' own (``small_m_gemm_{fwd,bwd}``: the operand rounded ONCE to bf16 by
    the kernel, no adapter cast). Per op: the native kernel when the arch's bundle provides it, else the typed refusal (``rows_not_native``)."""

    name = "cute-rows"
    OPS = ("run_input_norm", "run_residual_norms", "run_input_norm_bwd", "run_residual_norms_bwd")

    def __init__(
        self, high_precision_fwd: Any, high_precision_bwd: Any, fwd: Any = None, bwd: Any = None
    ) -> None:
        self._high_precision = (high_precision_fwd, high_precision_bwd)
        self._loaders = (fwd, bwd)
        self._default: tuple | None = None
        self.routes: dict[str, dict[str, Any]] = {
            op: {"native": 0, "refused": 0, "reasons": set()} for op in self.OPS
        }

    # ---- per-op resolution: (callable | None, reason | None)
    def _default_pair(self):
        try:
            return self._bundles(), None
        except Exception as e:  # noqa: BLE001 -- the default bundles do not load on this arch
            return None, f"default bundles do not load ({type(e).__name__})"

    def _holder(self, idx: int, out: torch.Tensor):
        """(bundle module, None) for the destination dtype, or (None, why)."""
        if out.dtype == _F32:
            return self._high_precision[idx], None
        pair, why = self._default_pair()
        return (pair[idx], None) if pair is not None else (None, why)

    def _p2_holder(self, out: torch.Tensor):
        """(bundle module | None, why): the bundle whose ``R.run_p2`` serves this destination. A bf16 (default) destination uses the default bundle's own rows kernel (Blackwell); the Hopper / Ampere rows_last
        kernel is ONE source in the high_precision bundle (``kernel/common``, fp32 or bf16 ``xn``), so an default bundle without ``R.run_p2`` falls to the high_precision bundle's when that carries ``R.supports_p2``."""
        h, why = self._holder(0, out)
        if out.dtype != _F32 and getattr(getattr(h, "R", None), "run_p2", None) is None:
            high_precision = getattr(self._high_precision[0], "R", None)
            if getattr(high_precision, "supports_p2", None) is not None:
                return self._high_precision[0], None
        return h, why

    def _resolve_p2(self, out: torch.Tensor):
        h, why = self._p2_holder(out)
        fn = getattr(getattr(h, "R", None), "run_p2", None) if h is not None else None
        return fn, why or (None if fn is not None else "bundle has no R.run_p2")

    def _resolve_p3(self, out: torch.Tensor):
        h, why = self._holder(1, out)
        if h is None:
            return None, why
        if out.dtype == _F32:
            fn = getattr(getattr(h, "P", None), "run_p3", None)
            if fn is None:
                return None, "bundle has no P.run_p3"
            return (
                lambda dn, v, y, g_a, g_b, sc, dxr, mask, eps, ws, dt: fn(
                    dn, v, y, g_a, g_b, sc, dxr, mask, eps, ws, dt
                )
            ), None
        fn = getattr(getattr(h, "R", None), "run_layer_bwd_three_term_prologue_rows", None)
        if fn is None:
            return None, "bundle has no R.run_layer_bwd_three_term_prologue_rows"
        return (
            lambda dn, v, y, g_a, g_b, sc, dxr, mask, eps, ws, dt: fn(
                dn, v, y, g_a, g_b, sc, dxr, mask, eps, dt, ws
            )
        ), None

    def _bundles(self):
        if self._default is None:
            self._default = (self._loaders[0](), self._loaders[1]())
        return self._default

    def _native(self, op: str) -> None:
        self.routes[op]["native"] += 1

    def _refuse(self, op: str, why: str | None) -> None:
        """The op cannot run on the arch's bundle (no entry, or the call is outside its kernel's contract): counted, then the typed refusal."""
        r = self.routes[op]
        r["refused"] += 1
        why = why or "no native kernel for this call"
        r["reasons"].add(why)
        raise BundleUnsupported(
            f"cute-rows {op}: {why} (no torch twin inside a native step)", ROWS_NOT_NATIVE
        )

    def route_summary(self) -> str:
        """One line per op: calls taken natively / refused, and the reasons for the refusals."""
        return "; ".join(
            f"{op}: native {r['native']} refused {r['refused']}"
            + (f" ({'; '.join(sorted(r['reasons']))})" if r["reasons"] else "")
            for op, r in self.routes.items()
        )

    # ---- the entries
    def _p2_contract(self, p2, out: torch.Tensor) -> str | None:
        """Why this P2 call is outside the arch kernel's contract (``R.supports_p2``, the H/A rows_last kernels: PRO 2 / 3 only, validated widths), or None. A bundle without the check (Blackwell) raises on a bad call."""
        h, _ = self._p2_holder(out)
        check = getattr(getattr(h, "R", None), "supports_p2", None)
        return check(p2, out) if check is not None else None

    def run_input_norm(self, x, g, eps, mask, xn, *, pdl=False):
        fn, why = self._resolve_p2(xn)
        p2 = (1, float(eps), x, None, None, g, None, mask, None)
        why = why or (self._p2_contract(p2, xn) if fn is not None else None)
        if fn is None or why is not None:
            self._refuse("run_input_norm", why)
        self._native("run_input_norm")
        fn(p2, xn)

    def run_residual_norms(
        self, y_br, x_res, g_a, g_b, eps, mask, v_out, xn, *, scalar=None, pdl=False
    ):
        fn, why = self._resolve_p2(xn)
        pro = 2 if scalar is None else 3
        p2 = (pro, float(eps), x_res, y_br, g_a, g_b, scalar, mask, v_out)
        why = why or (self._p2_contract(p2, xn) if fn is not None else None)
        if fn is None or why is not None:
            self._refuse("run_residual_norms", why)
        self._native("run_residual_norms")
        fn(p2, xn)

    def run_input_norm_bwd(self, dn, v, g_b, eps, mask, dt_out, *, dx_res=None, pdl=False):
        p3 = getattr(self._high_precision[1], "P", None)
        run = getattr(p3, "run_p3_in", None)  # the high_precision bwd bundle's rows module
        m, d = int(v.shape[0]), int(v.shape[1])
        why = None
        if run is None:
            why = "bundle has no P.run_p3_in"
        elif not p3.supports_p3_in(m, d):
            why = f"shape m={m} d={d} outside the kernel's contract (rows % 16, D % 128 <= 4096)"
        elif (
            mask.dtype != torch.int32
            or any(t.dtype != _F32 for t in (dn, v, dt_out, g_b))
            or (dx_res is not None and dx_res.dtype != _F32)
        ):
            why = "dtype outside the kernel's contract (fp32 operands, int32 mask)"
        if (
            why is not None
        ):  # outside the kernel's contract (rows % 16, D % 128, fp32) or no entry on this arch: refused
            self._refuse("run_input_norm_bwd", why)
        self._native("run_input_norm_bwd")
        run(dn, v, g_b, dx_res, mask, float(eps), dt_out)

    def run_residual_norms_bwd(
        self, dn, dx_res, y_br, v, g_a, g_b, eps, mask, a_out, dt_out, *, scalar=None, pdl=False
    ):  # fmt: skip
        fn, why = self._resolve_p3(a_out)
        if fn is not None and why is None:
            check = getattr(
                getattr(self._high_precision[1], "P", None), "p3_contract", None
            )  # the H/A rows kernel's contract (fp32, rows % 16, D % 128)
            why = (
                check(dn, v, y_br, g_a, g_b, scalar, dx_res, mask, a_out, dt_out)
                if check is not None and a_out.dtype == _F32
                else None
            )
        if fn is None or why is not None:
            self._refuse("run_residual_norms_bwd", why)
        self._native("run_residual_norms_bwd")
        fn(dn, v, y_br, g_a, g_b, scalar, dx_res, mask, float(eps), a_out, dt_out)


# Direct cuBLASLt bf16 GEMM: a framework-agnostic core (raw device pointers + stream, no torch) and a thin torch adapter.
#
# Vendor libraries are allowed when called directly; no torch op on the inference path, and every kernel entry is callable
# without torch so the path can be driven from JAX or a C++ AOT build.
#
# * :class:`Gemm` (core, stdlib only): ``Gemm(device).run(...)`` takes integers: the pointers of ``A`` / ``W`` / ``Out`` / workspace, the row-major
#   shapes and leading dimensions, the cuda data types and the ``cudaStream_t``. It is a 1:1 wrapper of the cuBLASLt C API
#   (``cublasLtMatmul`` with a cached descriptor / heuristic per shape), so a C++ host calls the same functions with the same arguments and a JAX
#   FFI handler passes its buffers' pointers and its stream.
# * :func:`mm` (torch adapter): ``out (=|+=) a @ w^T`` (``nt``: ``w`` is (N, K)) or ``a @ w`` (``w`` is (K, N)); bf16 operands, fp32 compute,
#   ``out`` fp32 or bf16 (rounded once), row-strided views allowed (unit last stride). It only reads ``data_ptr`` / ``stride`` / the current
#   stream and owns one 32 MiB workspace per device (allocated on the first call, before any capture).
#
# No allocation after the first call of a shape on a device and no host sync: CUDA-graph capturable once warmed up (host-pointer alpha / beta are
# read at enqueue). Row-major ``C (M, N) = A (M, K) W (N, K)^T`` is the column-major ``C' (N x M) = op(W') (N x K). A' (K x M)``.


WS_BYTES = 32 << 20
BF16, F32 = 14, 0  # cudaDataType_t (CUDA_R_16BF, CUDA_R_32F)
_COMPUTE_32F = 68  # cublasComputeType_t
_OP_N, _OP_T = 0, 1
_DESC_TRANSA, _DESC_TRANSB = 3, 4  # cublasLtMatmulDescAttributes_t
_PREF_MAX_WORKSPACE = 1  # cublasLtMatmulPreferenceAttributes_t
_HEUR_BYTES = 96  # sizeof(cublasLtMatmulHeuristicResult_t): algo (64) + workspaceSize + state + wavesCount + reserved[4]
_N_HEUR = 8

_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None
_ONE = ctypes.c_float(1.0)
_ZERO = ctypes.c_float(0.0)


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    names = ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
    for p in sys.path:  # the nvidia-cublas wheel (the soname above resolves to it once a framework has loaded cuBLAS)
        names += sorted(
            glob.glob(os.path.join(p, "nvidia", "cublas", "lib", "libcublasLt.so*")), reverse=True
        )
    err = None  # the last failure's MESSAGE: keeping the exception in this frame would make a frame <-> traceback cycle that pins the caller's stack
    for n in names:
        try:
            lib = ctypes.CDLL(n)
            break
        except OSError as e:
            err = str(e)
    else:
        raise OSError(f"cuBLASLt not found ({err})")
    vp, i32, u64, i64, sz = (
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_size_t,
    )
    sig = {
        "cublasLtCreate": [ctypes.POINTER(vp)],
        "cublasLtMatmulDescCreate": [ctypes.POINTER(vp), i32, i32],
        "cublasLtMatmulDescSetAttribute": [vp, i32, vp, sz],
        "cublasLtMatrixLayoutCreate": [ctypes.POINTER(vp), i32, u64, u64, i64],
        "cublasLtMatmulPreferenceCreate": [ctypes.POINTER(vp)],
        "cublasLtMatmulPreferenceSetAttribute": [vp, i32, vp, sz],
        "cublasLtMatmulAlgoGetHeuristic": [
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            i32,
            vp,
            ctypes.POINTER(i32),
        ],
        "cublasLtMatmul": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, sz, vp],
    }
    for name, args in sig.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, i32
    _LIB = lib
    return lib


def available() -> str | None:
    """None when cuBLASLt loads, else the reason."""
    try:
        _lib()
        return None
    except OSError as e:
        return str(e)


def _ck(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"cuBLASLt {what}: status {status}")


class Gemm:
    """The framework-agnostic core for one device: a cuBLASLt handle and a per-shape cache of (descriptor, layouts, heuristic algorithm).

    The caller makes the device current (the handle binds to it) and owns the workspace (``WS_BYTES`` bytes of device memory)."""

    def __init__(self) -> None:
        self._lib = _lib()
        self._h = ctypes.c_void_p()
        _ck(self._lib.cublasLtCreate(ctypes.byref(self._h)), "create")
        self._cache: dict[tuple, tuple] = {}

    def _layout(self, dtype: int, rows: int, cols: int, ld: int) -> ctypes.c_void_p:
        h = ctypes.c_void_p()
        _ck(
            self._lib.cublasLtMatrixLayoutCreate(ctypes.byref(h), dtype, rows, cols, ld),
            "matrix layout",
        )
        return h

    def _plan(self, key: tuple) -> tuple:
        lib = self._lib
        opa, n, m, k, ldw, lda, dt_out, ldo = key
        desc = ctypes.c_void_p()
        _ck(lib.cublasLtMatmulDescCreate(ctypes.byref(desc), _COMPUTE_32F, F32), "matmul desc")
        for attr, val in ((_DESC_TRANSA, opa), (_DESC_TRANSB, _OP_N)):
            v = ctypes.c_int32(val)
            _ck(
                lib.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(v), ctypes.sizeof(v)),
                "desc attribute",
            )
        la = self._layout(BF16, k, n, ldw) if opa == _OP_T else self._layout(BF16, n, k, ldw)
        lb = self._layout(BF16, k, m, lda)
        lc = self._layout(dt_out, n, m, ldo)
        pref = ctypes.c_void_p()
        _ck(lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "preference")
        ws = ctypes.c_uint64(WS_BYTES)
        _ck(
            lib.cublasLtMatmulPreferenceSetAttribute(
                pref, _PREF_MAX_WORKSPACE, ctypes.byref(ws), ctypes.sizeof(ws)
            ),
            "pref",
        )
        res = ctypes.create_string_buffer(_HEUR_BYTES * _N_HEUR)
        cnt = ctypes.c_int32(0)
        _ck(
            lib.cublasLtMatmulAlgoGetHeuristic(
                self._h, desc, la, lb, lc, lc, pref, _N_HEUR, res, ctypes.byref(cnt)
            ),
            "heuristic",
        )
        if cnt.value < 1:
            raise RuntimeError(f"cuBLASLt: no algorithm for {key}")
        return desc, la, lb, lc, res, pref

    def run(self, a: int, w: int, out: int, m: int, n: int, k: int, lda: int, ldw: int, ldo: int, out_dtype: int, *, nt: bool,
            accumulate: bool, workspace: int, stream: int) -> None:  # fmt: skip
        """``Out (M, N) (=|+=) A (M, K) @ op(W)``, row-major with leading dimensions ``lda`` / ``ldw`` / ``ldo`` (elements); ``nt``: ``W`` is
        (N, K) (``A @ W^T``), else (K, N). A and W bf16, ``out_dtype`` ``BF16`` | ``F32``, fp32 compute. All pointers / the stream are ints."""
        if m == 0 or n == 0:
            return
        key = (_OP_T if nt else _OP_N, n, m, k, ldw, lda, out_dtype, ldo)
        p = self._cache.get(key)
        if p is None:
            with _LOCK:
                p = self._cache.get(key)
                if p is None:
                    p = self._cache[key] = self._plan(key)
        desc, la, lb, lc, res, _ = p
        beta = _ONE if accumulate else _ZERO
        o = ctypes.c_void_p(out)
        _ck(
            self._lib.cublasLtMatmul(
                self._h,
                desc,
                ctypes.byref(_ONE),
                ctypes.c_void_p(w),
                la,
                ctypes.c_void_p(a),
                lb,
                ctypes.byref(beta),
                o,
                lc,
                o,
                lc,
                res,
                ctypes.c_void_p(workspace),
                WS_BYTES,
                ctypes.c_void_p(stream),
            ),  # fmt: skip
            "matmul",
        )


# ------------------------------------------------------------------------------------------------ torch adapter
_GEMM: dict[int, Gemm] = {}
_WS: dict[int, object] = {}


def _ld(t) -> int:
    if t.stride(-1) != 1:
        raise ValueError(f"cublaslt.mm: last stride {t.stride(-1)} (need 1)")
    return int(t.stride(0)) if t.shape[0] > 1 else int(t.shape[1])


def mm(a, w, out, *, nt: bool = True, accumulate: bool = False):
    """torch adapter of :meth:`Gemm.run`: ``out (=|+=) a @ w^T`` (``nt``) or ``a @ w``; bf16 ``a`` (M, K) / ``w``, ``out`` (M, N) fp32 or bf16."""
    import torch  # noqa: PLC0415 -- the adapter only; the core is torch-free

    if a.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError(f"cublaslt.mm: bf16 operands only, got {a.dtype} x {w.dtype}")
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"cublaslt.mm: out dtype {out.dtype}")
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(w.shape[0] if nt else w.shape[1])
    if (int(w.shape[1]) if nt else int(w.shape[0])) != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"cublaslt.mm: a {tuple(a.shape)} w {tuple(w.shape)} nt={nt} out {tuple(out.shape)}"
        )
    dev = a.device.index or 0
    g = _GEMM.get(dev)
    if g is None:
        with _LOCK:
            g = _GEMM.get(dev)
            if g is None:
                with torch.cuda.device(dev):
                    _WS[dev] = torch.empty(WS_BYTES, dtype=torch.uint8, device=f"cuda:{dev}")
                    g = _GEMM[dev] = Gemm()
    g.run(a.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k, _ld(a), _ld(w), _ld(out), BF16 if out.dtype == torch.bfloat16 else F32,
          nt=nt, accumulate=accumulate, workspace=_WS[dev].data_ptr(), stream=torch.cuda.current_stream(a.device).cuda_stream)  # fmt: skip
    return out


__all__ = [
    "available",
    "BF16",
    "BWD_GATED_ROWS",
    "CublasSpBwd",
    "F32",
    "Gemm",
    "HIGH_PRECISION_BWD",
    "HIGH_PRECISION_FWD",
    "load_bwd",
    "load_bwd_sm80",
    "load_bwd_sm90",
    "load_cublas_bwd_sm80",
    "load_cublas_bwd_sm90",
    "load_fwd",
    "load_fwd_sm80",
    "load_fwd_sm90",
    "load_high_precision",
    "load_high_precision_sm80",
    "load_high_precision_sm90",
    "load_rows_kernel",
    "MAX_ROWS",
    "mm",
    "ROWS_NOT_NATIVE",
    "SharedRows",
]

_CACHE: dict[str, Any] = {}


def _arch_key(name: str) -> str:
    """The cache key of a loader whose bundle ``import_bundle`` resolves to ``kernel/<arch>/`` of the CURRENT device: the arch is part of
    the key, so one process driving devices of different archs (sm90 + sm80) never reuses the first device's bundle."""
    return f"{name}@{arch_dir_name()}"


def load_rows_kernel() -> Any:
    """The standalone row phases: the fused three_term bundles' own row kernels (``rows_shared.SharedRows``), the ONE home."""

    with LOCK:
        key = _arch_key("rows")
        hit = _CACHE.get(key)
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            high_precision = load_high_precision()
            hit = _CACHE[key] = SharedRows(
                high_precision.fwd, high_precision.bwd, load_fwd, load_bwd
            )
        return hit


# ---- default native: the shipped small-M bf16 bundles (forward 2048 rows + the mid-M phases, backward gated to 16384 rows)
_FWD = "layer_gemm_forward"  # op names (import_bundle resolves <arch>/<op>/ for the device)
_BWD = "layer_gemm_backward"
HIGH_PRECISION_FWD = "layer_gemm_forward_high_precision"
HIGH_PRECISION_BWD = "layer_gemm_backward_high_precision"


def load_fwd() -> Any:
    with LOCK:
        key = _arch_key("fwd")
        hit = _CACHE.get(key)
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            # siblings isolated: row_phases...) are generic
            hit = import_bundle(_FWD)
            hit.name = "kernel:layer_gemm_forward"
            _CACHE[key] = hit
        return hit


def load_fwd_sm90() -> Any:
    """The Hopper (sm_90a) implementation of the same named entries: P2 prologue and epilogues fused
    ."""
    with LOCK:
        hit = _CACHE.get("fwd_sm90")
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            hit = import_bundle(op_dir(_FWD, "sm90", BUNDLES))
            hit.name = "kernel:layer_gemm_forward:sm90"
            _CACHE["fwd_sm90"] = hit
        return hit


def _load_arch(key: str, path: Any, name: str) -> Any:
    with LOCK:
        hit = _CACHE.get(key)
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            hit = import_bundle(path)
            hit.name = name
            _CACHE[key] = hit
        return hit


def _consecutive(*ts: Any) -> bool:
    """Contiguous blocks laid out back to back INSIDE ONE storage (adjacent allocations do not count: the entries view the blocks as one flat tensor)."""
    return all(
        t.is_contiguous()
        and (
            i == 0
            or (
                t.untyped_storage().data_ptr() == ts[0].untyped_storage().data_ptr()
                and t.data_ptr() == ts[i - 1].data_ptr() + ts[i - 1].numel() * t.element_size()
            )
        )
        for i, t in enumerate(ts)
    )


class _ConsecutiveCotangent:
    """The Ampere default backward entries read ``dq / dk / dv`` as consecutive head-major blocks of ONE cotangent tensor (and ``dgq / dgk`` of one
    tensor): the layout of the shim, not of production's separate head-major buffers. The layer arena allocates ``[dq; dk; dv]`` as one
    storage, which is consecutive when hq == H; for hq < H (the ``[:hq]`` slices) and other layouts this gathers once. Recorded in the bundle README."""

    def __init__(self, entries: Any, *, gather_dqkv: bool = True) -> None:
        self.e = entries
        self.gather_dqkv = gather_dqkv
        self.name = getattr(entries, "name", "kernel:bwd")

    def __getattr__(self, n: str) -> Any:
        return getattr(self.e, n)

    def run_qkv_norm_bwd(self, dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *, pdl=False):
        if not self.gather_dqkv:
            return self.e.run_qkv_norm_bwd(
                dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, pdl=pdl
            )
        if not _consecutive(dq, dk, dv):
            big = torch.cat([dq.reshape(-1), dk.reshape(-1), dv.reshape(-1)])
            n = dq.numel()
            dq, dk, dv = (big[i * n : (i + 1) * n].view(dq.shape) for i in range(3))
        if not _consecutive(dgq, dgk):
            g = torch.cat([dgq.reshape(-1), dgk.reshape(-1)])
            n = dgq.numel()
            dgq, dgk = g[:n].view(dgq.shape), g[n:].view(dgk.shape)
        return self.e.run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, pdl=pdl)

    def run_o_dv_bwd(self, dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
        """Production's dead-head layout passes the ``[:,:hq*DH]`` column slice of the full-width buffer
        (row stride H*DH): compute into a contiguous scratch and copy the slice back (one copy, only for that layout)."""
        kw = {"p3": p3} if p3 is not None else {}
        if go.is_contiguous():
            return self.e.run_o_dv_bwd(dy, w_o, w_dv, go, gd, pdl=pdl, **kw)
        tmp = torch.empty(go.shape, dtype=go.dtype, device=go.device)
        self.e.run_o_dv_bwd(dy, w_o, w_dv, tmp, gd, pdl=pdl, **kw)
        go.copy_(tmp)


def load_fwd_sm80() -> Any:
    """Ampere (sm_80) implementation of the default forward entries."""
    return _load_arch("fwd_sm80", op_dir(_FWD, "sm80", BUNDLES), "kernel:layer_gemm_forward:sm80")


def load_bwd_sm90() -> Any:
    """Hopper default backward PROLOGUES (``small_m_gemm_bwd/kernel/sm90``: ``run_p5_bf16`` / ``run_p4_bf16``; the GEMMs are cuBLASLt)."""
    return _load_arch("bwd_sm90", op_dir(_BWD, "sm90", BUNDLES), "kernel:layer_gemm_backward:sm90")


def load_bwd_sm80() -> Any:
    """Ampere default backward PROLOGUES (``small_m_gemm_bwd/kernel/sm80``: ``run_p5_bf16`` / ``run_p4_bf16``; the GEMMs are cuBLASLt)."""
    return _load_arch("bwd_sm80", op_dir(_BWD, "sm80", BUNDLES), "kernel:layer_gemm_backward:sm80")


def _load_cublas_bwd(key: str, pro: Any) -> Any:
    with LOCK:
        hit = _CACHE.get(key)
        if hit is None:
            why = available()
            if why is not None:
                raise RuntimeError(why)
            hit = _CACHE[key] = CublasSpBwd(pro(), f"cublaslt:{key}")
        return hit


def load_cublas_bwd_sm90() -> Any:
    """B4-B7 default on Hopper: the sm90 prologues + cuBLASLt (:mod:`.cublaslt_bwd`)."""
    return _load_cublas_bwd("cublas_bwd_sm90", load_bwd_sm90)


def load_cublas_bwd_sm80() -> Any:
    """B4-B7 default on Ampere: the sm80 prologues + cuBLASLt (:mod:`.cublaslt_bwd`)."""
    return _load_cublas_bwd("cublas_bwd_sm80", load_bwd_sm80)


def load_bwd() -> Any:
    with LOCK:
        key = _arch_key("bwd")
        hit = _CACHE.get(key)
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            # siblings isolated: row_phases...) are generic
            hit = import_bundle(_BWD)
            hit.name = "kernel:layer_gemm_backward"
            _CACHE[key] = hit
        return hit


class _NoRouteTyped:
    """A bundle module whose ``run_*`` entries raise the typed plan refusal ``BundleUnsupported(code="gemm_no_route")`` where the bundle
    raises its own ``NoRoute`` (a vendored bundle cannot import the contracts); every other attribute passes through."""

    def __init__(self, module: Any) -> None:
        object.__setattr__(self, "_m", module)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._m, name)
        if not (name.startswith("run_") and callable(value)):
            return value

        def call(*args: Any, **kwargs: Any) -> Any:
            try:
                return value(*args, **kwargs)
            except NotImplementedError as exc:
                if type(exc).__name__ != "NoRoute":
                    raise
                raise BundleUnsupported(str(exc), "gemm_no_route") from exc

        return call


class _ThreeTermEntries:
    """The three_term bundles behind the phase entry names: the weight is the ONE resident bf16 pack operand as given, the
    activations fp32 (three exact on-chip terms); ``save`` buffers are the caller's fp32 ``qk`` / ``gu``."""

    STRIDED_A = False

    def __init__(self, fwd: Any, bwd: Any | None) -> None:
        self.fwd, self.bwd = _NoRouteTyped(fwd), bwd
        self.name = f"kernel:three_term[{getattr(fwd, 'name', 'fwd')}]"

    def run_qkv_norm(
        self,
        x,
        w_qkv,
        g_q,
        g_k,
        hq,
        eps,
        y,
        *,
        pdl=False,
        save=None,
        scatter=False,
        p2=None,
        y_col0=0,
    ):
        """``y_col0`` > 0 (only where :meth:`qkv_window_ok`): ``y`` holds the output columns ``[y_col0, W)`` alone (C's key buffer rows)."""
        kw = {"scatter": True} if scatter else {}
        if save is not None:
            kw["save"] = save
        if p2 is not None:
            kw["p2"] = p2
        if y_col0:
            kw["y_col0"] = int(y_col0)
        self.fwd.run_qkv_norm(x, w_qkv, g_q, g_k, int(hq), float(eps), y, pdl=bool(pdl), **kw)
        return save

    def qkv_window_ok(self, m, k, n, device, scatter=False) -> bool:
        """Whether the forward bundle stores a column window of the qkv output on this shape (False: no such entry)."""
        fn = getattr(self.fwd, "qkv_window_ok", None)
        return bool(fn is not None and fn(int(m), int(k), int(n), device, bool(scatter)))

    def run_o_dv(self, o, dmom, w_o, w_dv, y, *, pdl=False):
        self.fwd.run_o_dv(o, dmom, w_o, w_dv, y, pdl=bool(pdl))

    def run_gate_up(self, x, w_gu, h, *, pdl=False, save=None, p2=None):
        kw = {"save": save} if save is not None else {}
        if p2 is not None:
            kw["p2"] = p2
        self.fwd.run_gate_up(x, w_gu, h, pdl=bool(pdl), **kw)
        return save

    def run_down(self, h, w_d, y, *, pdl=False):
        self.fwd.run_down(h, w_d, y, pdl=bool(pdl))

    def mlp_ok(self, m, d, i, save=False) -> bool:
        """Whether the forward bundle serves the gate_up + down CHAIN (``run_mlp``) on this shape (False: no such entry)."""
        fn = getattr(self.fwd, "mlp_ok", None)
        return bool(
            fn is not None
            and getattr(self.fwd, "run_mlp", None) is not None
            and fn(int(m), int(d), int(i), save=bool(save))
        )

    def run_mlp(self, w_gu, w_d, h, y, *, pdl=False, save=None, p2=None):
        self.fwd.run_mlp(w_gu, w_d, h, y, pdl=bool(pdl), save=save, p2=p2)
        return save

    def run_qkv_norm_bwd(
        self, dq, dk, dv, dgq, dgk, qk, w_qkv, g_q, g_k, hq, eps, dx, *, pdl=False
    ):
        self.bwd.run_qkv_norm_bwd(
            dq, dk, dv, dgq, dgk, qk, w_qkv, g_q, g_k, int(hq), float(eps), dx, pdl=bool(pdl)
        )

    def run_o_dv_bwd(self, dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
        kw = {"p3": p3} if p3 is not None else {}
        self.bwd.run_o_dv_bwd(dy, w_o, w_dv, go, gd, pdl=bool(pdl), **kw)

    def run_gate_up_bwd(self, dh, gu, w_gu, dx, *, pdl=False, defer_ws=None):
        """``defer_ws``: the deferred split-K partials (``gate_up_bwd_defer``); returns the consumer's ``DeferredDn`` or None."""
        kw = (
            {"defer_ws": defer_ws} if defer_ws is not None else {}
        )  # a bundle without the deferred hook does not take the kwarg
        return self.bwd.run_gate_up_bwd(dh, gu, w_gu, dx, pdl=bool(pdl), **kw)

    def gate_up_bwd_defer(self, m, n, k, *, pdl=False):
        return self.bwd.gate_up_bwd_defer(m, n, k, pdl=bool(pdl))

    def deferred_dn(self, ws, spec, direct):
        return self.bwd.deferred_dn(ws, spec, direct)

    @property
    def DeferredDn(self):  # noqa: N802 -- the bundle's class (the consumer capability probe of the runners)
        return self.bwd.DeferredDn

    def run_down_bwd(self, dy, w_d, dh, *, pdl=False, p3=None):
        kw = {"p3": p3} if p3 is not None else {}
        self.bwd.run_down_bwd(dy, w_d, dh, pdl=bool(pdl), **kw)


def load_high_precision() -> Any:
    with LOCK:
        key = _arch_key("high_precision")
        hit = _CACHE.get(key)
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            fwd = import_bundle(HIGH_PRECISION_FWD)
            fwd.name = "kernel:layer_gemm_forward_high_precision"
            bwd = import_bundle(HIGH_PRECISION_BWD)
            bwd.name = "kernel:layer_gemm_backward_high_precision"
            hit = _CACHE[key] = _ThreeTermEntries(fwd, bwd)
        return hit


def load_high_precision_sm90() -> Any:
    """The Hopper (sm_90a) forward + backward implementations of the three_term entries."""
    with LOCK:
        hit = _CACHE.get("high_precision_sm90")
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            fwd = import_bundle(op_dir(HIGH_PRECISION_FWD, "sm90", BUNDLES))
            fwd.name = "kernel:layer_gemm_forward_high_precision:sm90"
            bwd = import_bundle(op_dir(HIGH_PRECISION_BWD, "sm90", BUNDLES))
            bwd.name = "kernel:layer_gemm_backward_high_precision:sm90"
            hit = _CACHE["high_precision_sm90"] = _ThreeTermEntries(fwd, bwd)
        return hit


def load_high_precision_sm80() -> Any:
    """The Ampere (sm_80) forward + backward implementations of the three_term entries. The backward has no deferred split-K partial hook (``DeferredDn`` absent: the consumer probe says no)."""
    with LOCK:
        hit = _CACHE.get("high_precision_sm80")
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            fwd = import_bundle(op_dir(HIGH_PRECISION_FWD, "sm80", BUNDLES))
            fwd.name = "kernel:layer_gemm_forward_high_precision:sm80"
            bwd = import_bundle(op_dir(HIGH_PRECISION_BWD, "sm80", BUNDLES))
            bwd.name = "kernel:layer_gemm_backward_high_precision:sm80"
            hit = _CACHE["high_precision_sm80"] = _ConsecutiveCotangent(
                _ThreeTermEntries(fwd, bwd), gather_dqkv=False
            )
        return hit


MAX_ROWS = 131072
# The default-class backward bundle (qkv_norm / o_dv / gate_up: E4 silu_bwd + P4 swiglu_bwd + P5 head-norm backward fused) was gated by
#  And the layer above that ran the TORCH phases (``TorchGemmPhases``: a fp32 ``gu`` / ``dh`` cast,
# five elementwise passes for the swiglu backward, ~10 for the head-norm backward: 41 % of the default gradient step at 131072 rows,
#  The int32 addressing guard of the plan covers the whole layer cap (``rows x W < 2^31``
# up to MAX_ROWS), default gradient 131072 rows 2178 -> 1578 ms
# crystal, 3700 -> 2916 ms molecule, forces inside the run-to-run noise of the bf16 backward) admits it to the layer cap.
BWD_GATED_ROWS = MAX_ROWS
