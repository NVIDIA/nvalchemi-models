# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tile-sparse periodic dense route (contract v3): loaders and thin wrappers of the four bundles.

* ``_kernels/<arch>/periodic_pair_tiles_build``: the tile CSR + ``lb`` tiles + ragged band entries build (``CONTRACT_V3.md``);
* ``_kernels/<arch>/periodic_dense_attention_forward``: the dense periodic attention forward over those tables (one ``setup`` per shape, one ``run`` per layer);
* ``_kernels/<arch>/periodic_dense_attention_backward_high_precision``: the fused dense periodic backward: ``dq`` / ``dk`` / ``dv`` and the table cotangents ``dlb`` / ``dent_t`` / ``dent_b``;
* ``_kernels/<arch>/periodic_pair_tiles_build_backward``: the tables backward (the table cotangents -> ``dpos`` / ``dcell``, deterministic, no atomics).

:func:`periodic_tiles_reference.tables_bwd` (torch, fp32) stays as the reference the bundle is tested against; the release step never serves it.

The bundles import their siblings by bare name: :func:`_load` puts the arch folder on ``sys.path`` for the import and keeps the other bundles' same-named
modules out of ``sys.modules`` (as the bundles' ``kernel/arch_entry.py`` loaders do).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT, resolve_bundle_file

# Operand / output conversion of the default-class tiles backward.
#
# The arch kernels take bf16 q / k / v / do (q / k / v on one set of (head, row) strides with row stride 128, do on o's strides), fp32 o / lse
# by their strides, and write bf16 dq / dk / dv on q's strides, at the head count they are handed (HD is a run-time value of the kernels; an
# entry may fix it above a row count: ``FIXED_HEADS_ABOVE``). The release passes the consumer's views: q / k / v / do / dq / dk / dv as strided
# fp32 (or bf16) slices of the ``hd0`` real dense heads, o / lse fp32. :func:`prepare` runs the kernels at ``kernel_heads(hd0)`` heads (``hd0``
# itself for 4 / 8 / 12) and converts only what does not already meet their layout into this module's arena, real heads only (one row-kernel
# launch per operand group: q / k / v in one, do); o / lse are read in place. Heads past ``hd0`` (only where ``kernel_heads`` pads) are written
# as zeros (do = 0 there gives dP = dS = 0). :func:`finish` writes the real heads of the bf16 dq / dk / dv back into the destinations (one
# launch) when they were not written in place. Each element is a single dtype conversion (fp32 -> bf16 round-to-nearest-even, bf16 -> fp32
# exact).

HDK = 12  # the padded head count (for a head count the kernels do not run as is)
NATIVE_HEADS = (
    4,
    8,
    12,
)  # the head counts the kernels run as is (4, 8 and 12 dense heads)
DHD = 128

# Workspaces: one flat buffer per (name, device), grown to a power of two and sliced per call; a captured CUDA graph records the addresses,
# so growth moves the old buffer to ``_retired`` (bundle_state.release_retired frees it when no graph is held). The arch modules' convention.
_ARENA: dict = {}
_retired: list = []


def _head(name, numel, dtype, dev):
    key = (name, dev)
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < numel:
        if buf is not None:
            _retired.append(buf)
        buf = _ARENA[key] = torch.empty(
            (1 << max(int(numel) - 1, 1).bit_length(),), dtype=dtype, device=dev
        )
    return buf[:numel]


def _cvt(srcs, dsts, hs, h, n, ss, sd, c=DHD):
    """The strided_copy row kernel (``_kernels/<arch>/strided_copy/kernel/common/rows.py``, sp_io's ``_cvt`` moved there verbatim)."""
    from nvalchemi_models.models.chi._backends.cute.layers import strided_copy as _SC

    mod = _SC.load("rows")
    if mod is None:
        raise RuntimeError(
            f"default_views: the strided_copy row kernel is unavailable ({_SC._MOD.get('rows_error')})"
        )
    mod.cvt(srcs, dsts, hs, h, n, ss, sd, c)


def _groups(ts):
    """Consecutive tensors of equal dtype and (head, row) strides: one launch each group."""
    out = []
    for t in ts:
        if out and out[-1][0].dtype == t.dtype and out[-1][0].stride() == t.stride():
            out[-1].append(t)
        else:
            out.append([t])
    return out


def _extent(shape, stride):
    return 1 + sum((s - 1) * st for s, st in zip(shape, stride, strict=True))


def _al(*ts) -> bool:
    """16-byte aligned bases (the kernels' ``assumed_align``; host metadata only, capture-safe): else the operand takes the arena copy."""
    return all(t.data_ptr() % 16 == 0 for t in ts)


def kernel_heads(hd0: int) -> int:
    """The head count the kernels run for ``hd0`` real dense heads: ``hd0`` itself for the native counts, else 12 (zero-padded)."""
    return hd0 if hd0 in NATIVE_HEADS else HDK


def prepare(q, k, v, o, lse, do, dq, dk, dv, heads=None):
    """The kernels' operands for the caller's ``(1, 1, hd0, N, 128)`` q / k / v / dq / dk / dv, ``(1, 1, N, hd0, 128)`` o / do and
    ``(1, 1, hd0, N)`` lse views: ``(q, k, v, o, lse, do, dq, dk, dv, post)`` with ``post`` the destinations to write back through
    :func:`finish` (``None`` when the kernels wrote them in place). ``heads`` overrides :func:`kernel_heads` for an arch kernel that runs a
    fixed head count on some shapes (sm90 ``periodic_bwd_large_n``: 12 heads above 4096 rows)."""
    nl, p_, hd0, n, dh = (int(x) for x in q.shape)
    if nl * p_ != 1 or dh != DHD or hd0 > HDK:
        raise ValueError(
            f"periodic_dense_attention_backward: NL {nl} P {p_} heads {hd0} DH {dh} (one layer, one pack, <= 12 heads of 128)"
        )
    for t in (q, k, v, o, do, dq, dk, dv):
        if t.stride(4) != 1:
            raise ValueError("periodic_dense_attention_backward: the dh axis must be contiguous")
    if not (o.dtype == lse.dtype == torch.float32):
        raise ValueError("periodic_dense_attention_backward: o / lse must be fp32")
    dev, bf = q.device, torch.bfloat16
    hk = kernel_heads(hd0) if heads is None else int(heads)
    # no padded heads: an operand already in the kernels' dtype / layout (16-byte aligned base) is taken as is
    same = hk == hd0
    # q / k / v: bf16 (head, row, dh) with row stride 128, one stride for the three
    if (
        same
        and q.dtype == k.dtype == v.dtype == bf
        and q.stride(3) == DHD
        and q.stride() == k.stride() == v.stride()
        and _al(q, k, v)
    ):
        qq, kk, vv = q, k, v
    else:
        a = _head("qkv", 3 * hk * n * DHD, bf, dev).view(3, 1, 1, hk, n, DHD)
        i = 0
        for g in _groups((q, k, v)):
            _cvt(
                g,
                [a[i + j] for j in range(len(g))],
                hd0,
                hk,
                n,
                (g[0].stride(2), g[0].stride(3)),
                (n * DHD, DHD),
            )
            i += len(g)
        qq, kk, vv = a[0], a[1], a[2]
    # o / lse: fp32 read by their strides (head stride 128, dh contiguous); padded heads only: zero-padded copies
    if same and o.stride(3) == DHD and lse.stride(3) == 1 and _al(o, lse):
        oo, ll = o, lse
    else:
        oo = _head("o", n * hk * DHD, torch.float32, dev).view(1, 1, n, hk, DHD)
        ll = _head("lse", hk * n, torch.float32, dev).view(1, 1, hk, n)
        _cvt([o], [oo], hd0, hk, n, (o.stride(3), o.stride(2)), (DHD, hk * DHD))
        _cvt([lse], [ll], hd0, hk, n, (lse.stride(2), lse.stride(3)), (n, 1), c=1)
    # do: bf16 on o's strides
    if same and do.dtype == bf and do.stride() == oo.stride() and _al(do):
        dd = do
    else:
        dd = _head("do", _extent(oo.shape, oo.stride()), bf, dev).as_strided(oo.shape, oo.stride())
        _cvt([do], [dd], hd0, hk, n, (do.stride(3), do.stride(2)), (oo.stride(3), oo.stride(2)))
    # dq / dk / dv: bf16 on q's strides, written in place, else through the arena
    if (
        same
        and all(t.dtype == bf and t.stride() == qq.stride() for t in (dq, dk, dv))
        and _al(dq, dk, dv)
    ):
        return qq, kk, vv, oo, ll, dd, dq, dk, dv, None
    g = _head("dqkv", 3 * hk * n * DHD, bf, dev).view(3, 1, 1, hk, n, DHD)
    return qq, kk, vv, oo, ll, dd, g[0], g[1], g[2], (hd0, n, (dq, dk, dv), (g[0], g[1], g[2]))


def finish(post) -> None:
    """The real heads of the arena's bf16 dq / dk / dv into the caller's destinations (:func:`prepare`'s ``post``)."""
    if post is None:
        return
    hd0, n, dsts, srcs = post
    i = 0
    for g in _groups(dsts):
        _cvt(
            list(srcs[i : i + len(g)]),
            g,
            hd0,
            hd0,
            n,
            (n * DHD, DHD),
            (g[0].stride(2), g[0].stride(3)),
        )
        i += len(g)


__all__ = [
    "RT",
    "CT",
    "EMPTY",
    "BWD_MAX_ROWS_HIGH_PRECISION",
    "BWD_MAX_ROWS",
    "FWD_LMAX",
    "bwd_max_rows",
    "INT32_TILES",
    "TileTables",
    "backend_error",
    "bwd",
    "bwd_bf16",
    "tables_bwd",
    "build",
    "fwd",
    "fwd_setup",
    "FWD_CALL_HEADS",
    "fwd_takes_call_heads",
    "BWD_CALL_HEADS",
    "bwd_takes_call_heads",
    "fwd_call_heads",
    "fwd_call_heads_arch",
    "fwd_call_heads_setup",
    "load",
    "loaded_file",
    "alloc_tables",
]

RT = 128  # row tile (atoms)
CT = 32  # column tile (atoms)
EMPTY = -1.0e30  # the finite "none" sentinel of contract v3
INT32_TILES = 524_287  # kept-tile capacity bound: the kernels index a tile's 4096-entry blocks as slot * 4096 in int32 (< 2^31)
SMALL_N_MAX_ROWS = 128  # kernel/sm100/dispatch.py: N <= 128 runs periodic_bwd_six_term_small_n (contiguous o / lse / do / dq / dk / dv)
BWD_MAX_ROWS_HIGH_PRECISION = 65536  # sm100 high-precision fused backward: its dK / dV row-tile lists hold 512 row tiles (periodic_bwd_six_term_large_n.SLCAP, indexed by the absolute row tile); above it the kernel would write past its shared arrays
HA_BWD_MAX_ROWS = 32768  # the sm90 / sm80 fused backwards (their own n > 32768 refusals)
BWD_MAX_ROWS = 32768  # the default-class bf16 backward (periodic_bwd_large_n: one thread per row tile of a 256-thread CTA builds the column lists; COLLIST_CAP 272)
FWD_LMAX = 1024  # the forward's kept column tiles per row tile (kernel/sm100/periodic_presplit.LMAX): N / 32 bounds it up to 32,768 rows; above, the caller checks the tables


def bwd_max_rows(device) -> int:
    """The high-precision fused backward's row limit on ``device`` (sm100: 65,536; sm90 / sm80: 32,768)."""
    d = torch.device(device)
    if d.type == "cuda" and torch.cuda.get_device_capability(d)[0] == 10:
        return BWD_MAX_ROWS_HIGH_PRECISION
    return HA_BWD_MAX_ROWS


_BUNDLES = KERNELS_ROOT
_FILES = {
    "build": ("periodic_pair_tiles_build", "periodic_tiles_build.py"),
    "fwd": ("periodic_dense_attention_forward", "entry.py"),
    "forward_call_heads": ("periodic_dense_attention_forward", "call_heads.py"),  # sm80 / sm90 only
    "bwd": ("periodic_dense_attention_backward_high_precision", "dispatch.py"),
    "bwd_bf16": ("periodic_dense_attention_backward", "entry.py"),
    "tbwd": ("periodic_pair_tiles_build_backward", "periodic_tiles_build_bwd.py"),
}
_LOCK = threading.Lock()
_MOD: dict[str, Any] = {}
_SHIFT_HINT = torch.zeros(
    3, dtype=torch.int32
)  # the build's (CPU, ignored) ``shift_nb`` argument: the kernel enumerates the shifts itself


@torch._dynamo.disable  # host-side loader: Dynamo must not trace the bundle loads
def load(which: str) -> Any:
    """The bundle module of ``which`` ("build" / "fwd" / "bwd") or ``None`` (no CUDA device / no CuTe DSL / an architecture the bundle does not declare; :func:`backend_error` says why)."""
    with _LOCK:
        if which in _MOD or f"{which}_error" in _MOD:
            return _MOD.get(which)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            from nvalchemi_models.models.chi._kernels._operations import (
                cute_available,
                require_bundle_arch,
            )

            if not cute_available():
                raise RuntimeError("the CuTe DSL (cutlass.cute) does not import")
            bundle, fname = _FILES[which]
            path = f"{bundle}/{fname}"
            require_bundle_arch(path)
            real = resolve_bundle_file(path)
            if not real.is_file():
                raise FileNotFoundError(f"{bundle}: no kernel for this architecture")
            # the arch folder, then common/<op>/ (sources shared by the archs)
            dirs = [str(d) for d in (real.parent, _BUNDLES / "common" / bundle) if d.is_dir()]
            siblings = sorted({f[:-3] for d in dirs for f in os.listdir(d) if f.endswith(".py")})
            stash = {n: sys.modules.pop(n) for n in siblings if n in sys.modules}
            sys.path[:0] = dirs
            tag = f"_chi_periodic_tiles_{which}"
            try:
                spec = importlib.util.spec_from_file_location(tag, str(real))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[tag] = mod
                spec.loader.exec_module(mod)
            finally:
                for d in dirs:
                    sys.path.remove(d)
                for n in siblings:
                    sys.modules.pop(n, None)
                sys.modules.update(stash)
            _MOD[f"{which}_file"] = f"{real.parent.name}/{real.name}"
            _MOD[which] = mod
        except Exception as exc:  # noqa: BLE001 -- the caller keeps its fallback / refusal
            _MOD[f"{which}_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return _MOD.get(which)


def loaded_file(which: str) -> str | None:
    """``kernel/<arch>/<file>`` the bundle was loaded from (the engagement proof of the arch layout), or ``None``."""
    return _MOD.get(f"{which}_file")


def backend_error(which: str) -> str | None:
    return _MOD.get(f"{which}_error")


@dataclass
class TileTables:
    """The build's outputs of ONE layer (P = 1), destination tensors of static capacities ``cap_t`` / ``cap_e`` (``CONTRACT_V3.md``)."""

    rowptr: Tensor  # (1, TR + 1) i32
    cols: Tensor  # (1, CAPT) i32
    lb: Tensor  # (1, CAPT, 128, 32) f32
    off: Tensor  # (1, CAPT + 1) i64
    pair: Tensor  # (1, CAPE) i32
    t: Tensor  # (1, CAPE) f32
    b: Tensor  # (1, CAPE) f32
    counts: Tensor  # (1, 3) i32: [nnz, n_ent, overflow]

    @property
    def cap_t(self) -> int:
        return int(self.cols.shape[1])

    @property
    def cap_e(self) -> int:
        return int(self.pair.shape[1])

    def tensors(self) -> tuple[Tensor, ...]:
        return (self.rowptr, self.cols, self.lb, self.off, self.pair, self.t, self.b, self.counts)

    def layer_view(self) -> tuple[Tensor, ...]:
        """The tables with the ``(NL = 1, P = 1)`` leading axes the dense forward / backward take."""
        return tuple(t.unsqueeze(0) for t in self.tensors())


def alloc_tables(n: int, cap_t: int, cap_e: int, device) -> TileTables:
    if (
        cap_t > INT32_TILES
    ):  # typed, before any launch: the int32 slot * 4096 tile offsets of the build / forward / backward
        from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
            BundleUnsupported,  # lazy: release imports this module
        )

        raise BundleUnsupported(
            f"periodic tiles: a kept-tile capacity of {cap_t} exceeds the int32 tile indexing ({INT32_TILES})",
            "periodic_tiles_capacity",
        )
    tr = -(-n // RT)
    f32, i32 = torch.float32, torch.int32
    return TileTables(
        torch.empty(1, tr + 1, dtype=i32, device=device),
        torch.empty(1, cap_t, dtype=i32, device=device),
        torch.empty(1, cap_t, RT, CT, dtype=f32, device=device),
        torch.empty(1, cap_t + 1, dtype=torch.int64, device=device),
        torch.empty(1, cap_e, dtype=i32, device=device),
        torch.empty(1, cap_e, dtype=f32, device=device),
        torch.empty(1, cap_e, dtype=f32, device=device),
        torch.empty(1, 3, dtype=i32, device=device),
    )


def build(
    pos: Tensor,
    cell: Tensor,
    inv: Tensor,
    pbc: Tensor,
    amask: Tensor,
    sid: Tensor,
    prm: Tensor,
    delta: float,
    out: TileTables,
    flag: Tensor | None = None,
) -> TileTables:
    """The tile build of one layer (``prm = [c1, alpha, beta, m]`` device tensor) into ``out``; ``cell`` / ``inv`` / ``pbc`` are per-atom ``(1, N, 3, 3)`` / ``(1, N, 3)`` as the contract.

    ``flag`` (a 1-element int32 view, the captured step's deferred overflow word): an overflowed build then writes EMPTY tables (rowptr and
    ``counts[0:2]`` zero, ``counts[2]`` = 1) and adds 1 to ``flag``, in the build's own launch. Without it the true counts stay (the eager
    regrow sizes the tables from them)."""
    mod = load("build")
    if mod is None:
        raise RuntimeError(f"periodic tiles build bundle unavailable: {backend_error('build')}")
    n = int(pos.shape[1])
    mod.run(
        pos,
        cell,
        inv,
        pbc,
        amask,
        sid,
        prm,
        float(delta),
        n,
        _SHIFT_HINT,
        out.cap_t,
        out.cap_e,
        1,
        *out.tensors(),
        flag,
    )
    return out


FWD_CALL_HEADS = (
    4,
    8,
    12,
)  # the dense head counts of the shipped sizes the sm100 forward compiles for (4 / 8 / 12)


def fwd_takes_call_heads(device) -> bool:
    """Whether the installed forward runs the call's REAL dense head count (4 / 8) instead of the 12-head zero padding: sm100 / sm103 (cc 10; the
    kernel compiles HD in (4, 8, 12) from ``q.shape[2]``). Each (layer, pack, head, row tile) CTA computes one head from its own q / k / v rows,
    so a call's o / lse equal the padded call's real heads bitwise at the same live-tile slice count (the slice count follows the CTA count, so
    fewer heads may take more slices: an fp32 reassociation of the split partials). The sm90 / sm80 forward setups refuse any HD but 12."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10


def _check_fwd_heads(hd: int, device) -> None:
    if hd != 12 and not (hd in FWD_CALL_HEADS and fwd_takes_call_heads(device)):
        raise ValueError(
            f"periodic tiles forward: {hd} dense heads (the bundle runs 12; sm100 runs {FWD_CALL_HEADS})"
        )


def fwd_setup(
    n: int, cap_t: int, cap_e: int, device, *, nl: int = 1, p: int = 1, hd: int = 12, params=None
) -> Any:
    """The dense forward's per-shape state; keep it per ``(n, cap_t, cap_e, device)``.

    ``params`` (H / A only: their route reads the layer's dense c1) is a HOST ``(1, 2, 4)`` table ``[[0] * 4, [c1, alpha, beta, m]]``: a device
    table would make the setup's ``max`` a device reduction plus a sync, so it is refused."""
    if params is not None and getattr(params, "is_cuda", False):
        raise ValueError(
            "periodic tiles fwd_setup: params must be the host envelope table (a device table costs a reduction + a sync)"
        )
    _check_fwd_heads(int(hd), torch.device(device))
    mod = load("fwd")
    if mod is None:
        raise RuntimeError(f"periodic tiles forward bundle unavailable: {backend_error('fwd')}")
    ctx = {
        "axes": {"NL": nl, "P": p, "N": n, "CAPT": cap_t, "CAPE": cap_e, "HD": hd, "LAY": 2},
        "device": str(device),
        "inputs": {},
        "input_values": {},
        "outputs": {},
        "setup_inputs": {}
        if params is None
        else {
            "params": params
        },  # the H / A forwards read the layer's dense c1 at setup (their route)
    }
    return mod.setup(ctx)["state"]


def fwd_writes_strided(device) -> bool:
    """Whether the installed forward writes ``o`` / ``lse`` through the caller's strides (every arch: sm100 ``periodic_base.out_args``; sm90 ``dispatch`` variants
    (``short_envelope_wide*``, ``pipelined``, ``compact_attn*``, ``tiny_*``: ``mo.stride[0..3]`` / ``mlse``); sm80 ``fwd_common._out_ht`` (``[P, N, HT, DH]`` slice)),
    so a consumer's head slice can be passed as ``o`` / ``lse``."""
    return torch.cuda.get_device_capability(device)[0] >= 8


def fwd_writes_pad_heads(device) -> bool:
    """Whether the installed forward's strided ``o`` / ``lse`` stores honour a head slice narrower than the kernel's heads (sm100: the padded
    heads store nothing). The sm90 / sm80 stores write every head, so a 4 / 8-head slice there takes the forward's own ``od`` / ``ld`` and one copy."""
    return torch.cuda.get_device_capability(device)[0] >= 10


def fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    params: Tensor,
    tab: TileTables,
    scale: float,
    delta: float,
    state: Any,
    o: Tensor,
    lse: Tensor,
    amask: Tensor | None = None,
    sid: Tensor | None = None,
) -> None:
    """One layer's dense periodic forward (NL = 1, P = 1) over ``tab`` into ``o (1, 1, N, HD, DH)`` / ``lse (1, 1, HD, N)``; ``q / k / v (1, 1, HD, N, DH)`` may be strided views of the layer's buffers.
    HD = 12, or 4 / 8 where the forward runs the call's head count (``fwd_takes_call_heads``; ``state`` from ``fwd_setup(hd=HD)``)."""
    _check_fwd_heads(int(q.shape[2]), q.device)
    mod = load("fwd")
    if mod is None:
        raise RuntimeError(f"periodic tiles forward bundle unavailable: {backend_error('fwd')}")
    rp, cols, lb, off, pair, t, b, cnt = tab.layer_view()
    mod.run(
        q,
        k,
        v,
        None,
        None,
        amask,
        sid,
        params,
        None,
        None,
        rp,
        cols,
        lb,
        off,
        pair,
        t,
        b,
        cnt,
        float(scale),
        float(delta),
        1,
        2,
        state,
        o,
        lse,
    )


# The default-class sm80 / sm90 forward at the call's head count (``_kernels/<arch>/periodic_dense_attention_forward/call_heads.py``): the bf16 q / k / v
# of the REAL dense heads read in place (no fp32 upcast, no zero padding to 12), o32 (fp32) / o (bf16, o32 rounded) / lse written in place into the
# consumer's dense-head slices. One call for both archs: the same ``run`` signature (sm80 ignores ``params``; sm90 converts it but reads none of it,
# so the state carries a (1, 2, 4) fp32 zero tensor for it; sm90 reads ``pt_lb`` as a contiguous (1, 1, CAPT, 128, 32) TMA source and sizes its
# band-record workspace by CAPE, so the state is per (N, CAPT, CAPE, HD)). Contract: q / k / v (NL, P, HD, N, 128) bf16 by their strides (unit last
# stride, the others and the storage offset multiples of 8; k and v on one stride set), o32 / o (NL, P, N, HD, 128) on ONE stride set, lse
# (NL, P, HD, N) unit last stride; HD 1..12; N a multiple of 128 up to 32,768.
CALL_HEADS_MAX_HEADS = 12
CALL_HEADS_MAX_ROWS = 32768


def fwd_call_heads_arch(device) -> bool:
    """Whether the default-class dense forward runs :func:`fwd_call_heads` on ``device``: Ampere (sm80) and Hopper (sm90; the loader picks
    ``sm80`` | ``sm90``). The high-precision class and sm100 keep :func:`fwd` (sm100: the forward at the call's head count)."""
    d = torch.device(device)
    return d.type == "cuda" and torch.cuda.get_device_capability(d)[0] in (8, 9)


def _call_heads_shape(n: int, hd: int, cap_e: int) -> None:
    """The forward's shape preconditions, typed, before any load or launch."""
    if not 1 <= hd <= CALL_HEADS_MAX_HEADS:
        raise ValueError(
            f"periodic tiles forward at the call's head count: {hd} dense heads (the kernel compiles 1..{CALL_HEADS_MAX_HEADS})"
        )
    if n % RT or not RT <= n <= CALL_HEADS_MAX_ROWS:
        raise ValueError(
            f"periodic tiles forward at the call's head count: {n} rows (a multiple of {RT} in [{RT}, {CALL_HEADS_MAX_ROWS}])"
        )
    if cap_e >= 2**31:
        raise ValueError(
            f"periodic tiles forward at the call's head count: an entry capacity of {cap_e} (the kernel reads entry offsets as int32)"
        )


def fwd_call_heads_setup(n: int, cap_t: int, cap_e: int, device, *, hd: int) -> dict:
    """The forward's per-shape state (NL = P = 1): the column-split plan (host, from the SM count) and its workspaces (sm90: also the band
    records, sized by ``cap_e``), allocated here (never in a captured call). Input independent: keep one per ``(n, cap_t, cap_e, hd, device)``;
    the layers of a step share it (sequential calls)."""
    _call_heads_shape(int(n), int(hd), int(cap_e))
    mod = load("forward_call_heads")
    if mod is None:
        raise RuntimeError(
            f"periodic tiles forward at the call's head count: bundle unavailable: {backend_error('forward_call_heads')}"
        )
    ctx = {
        "axes": {
            "NL": 1,
            "P": 1,
            "N": int(n),
            "HD": int(hd),
            "CAPT": int(cap_t),
            "CAPE": int(cap_e),
        },
        "device": str(device),
    }
    # "params": the run's params operand (sm90 converts it, no kernel reads it: the tables carry the envelope)
    return {
        "shape": (int(n), int(cap_t), int(cap_e), int(hd)),
        "inner": mod.setup(ctx)["state"],
        "params": torch.zeros(1, 2, 4, dtype=torch.float32, device=device),
    }


def fwd_call_heads(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    tab: TileTables,
    scale: float,
    state: dict,
    o32: Tensor,
    o: Tensor,
    lse: Tensor,
    amask: Tensor,
    sid: Tensor,
) -> None:
    """One layer's default-class dense periodic forward on sm80 / sm90 (NL = P = 1) over ``tab``: ``q / k / v (1, 1, HD, N, 128)`` bf16 views (the consumer's
    dense-head slices), ``o32 (1, 1, N, HD, 128)`` fp32 and ``o`` bf16 on o32's strides, ``lse (1, 1, HD, N)`` fp32, all written in place (every element;
    padding rows exactly 0); ``amask`` / ``sid`` the ``(1, N)`` int32 rows. Every precondition raises ``ValueError`` before any launch."""
    hd, n = int(q.shape[2]), int(q.shape[3])
    _call_heads_shape(n, hd, tab.cap_e)
    if not isinstance(state, dict) or state.get("shape") != (n, tab.cap_t, tab.cap_e, hd):
        raise ValueError(
            f"periodic tiles forward at the call's head count: the state is for {state.get('shape') if isinstance(state, dict) else state!r}, the call is "
            f"(N, CAPT, CAPE, HD) = {(n, tab.cap_t, tab.cap_e, hd)}"
        )
    bf16, f32 = torch.bfloat16, torch.float32
    for name, x in (("q", q), ("k", k), ("v", v)):
        if x.dtype != bf16 or tuple(x.shape) != (1, 1, hd, n, 128):
            raise ValueError(
                f"periodic tiles forward at the call's head count: {name} {x.dtype} {tuple(x.shape)} (bf16 (1, 1, {hd}, {n}, 128))"
            )
        if x.stride(-1) != 1 or any(s % 8 for s in x.stride()[:-1]) or x.storage_offset() % 8:
            raise ValueError(
                f"periodic tiles forward at the call's head count: {name} strides {tuple(x.stride())} / offset {x.storage_offset()} (16-byte rows)"
            )
    if k.stride() != v.stride():
        raise ValueError(
            f"periodic tiles forward at the call's head count: k / v strides differ ({tuple(k.stride())} / {tuple(v.stride())})"
        )
    oshape = (1, 1, n, hd, 128)
    if (
        o32.dtype != f32
        or o.dtype != bf16
        or tuple(o32.shape) != oshape
        or tuple(o.shape) != oshape
    ):
        raise ValueError(
            f"periodic tiles forward at the call's head count: o32 {o32.dtype} / o {o.dtype} (fp32 / bf16 {oshape})"
        )
    if o32.stride() != o.stride() or o32.stride(-1) != 1 or any(s % 4 for s in o32.stride()[:-1]):
        raise ValueError(
            f"periodic tiles forward at the call's head count: o32 / o strides {tuple(o32.stride())} / {tuple(o.stride())} (one set, 16-byte rows)"
        )
    if o32.storage_offset() % 4 or o.storage_offset() % 8:
        raise ValueError(
            "periodic tiles forward at the call's head count: o32 / o views not 16-byte aligned"
        )
    if (
        lse.dtype != f32
        or tuple(lse.shape) != (1, 1, hd, n)
        or lse.stride(-1) != 1
        or lse.storage_offset() % 4
    ):
        raise ValueError(
            f"periodic tiles forward at the call's head count: lse {lse.dtype} {tuple(lse.shape)} strides {tuple(lse.stride())} (fp32 (1, 1, {hd}, {n}), unit rows)"
        )
    for name, x in (("amask", amask), ("sid", sid)):
        if x is None or x.dtype != torch.int32 or x.numel() != n or not x.is_contiguous():
            raise ValueError(
                f"periodic tiles forward at the call's head count: {name} must be the contiguous (1, {n}) int32 rows"
            )
    if not tab.lb.is_contiguous():  # sm90: one TMA descriptor over (CAPT, 128, 32) boxes
        raise ValueError(
            "periodic tiles forward at the call's head count: the tables' lb must be contiguous"
        )
    mod = load("forward_call_heads")
    if mod is None:
        raise RuntimeError(
            f"periodic tiles forward at the call's head count: bundle unavailable: {backend_error('forward_call_heads')}"
        )
    rp, cols, lb, off, pair, t, b, cnt = tab.layer_view()
    mod.run(q, k, v, None, None, amask, sid, state.get("params"), None, None, rp, cols, lb, off, pair, t, b, cnt, float(scale), None, 1, 2,
            state["inner"], o32, o, lse)  # fmt: skip


def _restage(x: Tensor, like: Tensor) -> Tensor:
    """``x`` copied onto ``like``'s exact strides."""
    from nvalchemi_models.models.chi._backends.cute.layers import strided_copy as _SC

    y = torch.empty_strided(like.shape, like.stride(), dtype=x.dtype, device=x.device)
    if x.dim() == 5 and x.shape[0] == 1:
        _SC.rows_(y[0], x[0])
    else:
        _SC.copy_(y, x)
    return y


def _contig(x: Tensor) -> Tensor:
    """``x.contiguous`` on the strided_copy kernels."""
    if x.is_contiguous():
        return x
    return _restage(x, torch.empty(x.shape, dtype=x.dtype, device=x.device))


def tables_bwd(
    pos,
    cell,
    inv,
    pbc,
    amask,
    sid,
    prm,
    delta,
    tab: TileTables,
    dlb,
    dent_t,
    dent_b,
    dpos: Tensor | None = None,
    dcell: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """The table cotangents of one layer (``dlb`` / ``dent_t`` / ``dent_b``) back to the geometry: ``dpos (1, N, 3)`` and ``dcell (1, 3, 3)`` (``periodic_tiles_build_bwd`` bundle; the inputs are the build's and its outputs ``tab``).
    The bundle ACCUMULATES into ``dpos``: pass the caller's fp32 contiguous ``(1, N, 3)`` gradient buffer (the release step's dpos rows) to add
    in place, else a zero one is made (the plain cotangent). ``dcell`` is written whole: pass a caller's fp32 contiguous ``(1, 3, 3)`` slot (the
    release step's per-layer stack, summed once per step) or a fresh one is made."""
    mod = load("tbwd")
    if mod is None:
        raise RuntimeError(f"periodic tables backward bundle unavailable: {backend_error('tbwd')}")
    n = int(pos.shape[1])
    if dpos is None:
        dpos = torch.zeros(1, n, 3, dtype=torch.float32, device=pos.device)
    elif tuple(dpos.shape) != (1, n, 3) or dpos.dtype != torch.float32 or not dpos.is_contiguous():
        raise ValueError(
            f"tables_bwd: dpos must be fp32 contiguous (1, {n}, 3), got {tuple(dpos.shape)} {dpos.dtype}"
        )
    if dcell is None:
        dcell = torch.empty(1, 3, 3, dtype=torch.float32, device=pos.device)
    elif (
        tuple(dcell.shape) != (1, 3, 3) or dcell.dtype != torch.float32 or not dcell.is_contiguous()
    ):
        raise ValueError(
            f"tables_bwd: dcell must be fp32 contiguous (1, 3, 3), got {tuple(dcell.shape)} {dcell.dtype}"
        )
    mod.run(
        pos, cell, inv, pbc, amask, sid, prm, float(delta), n, _SHIFT_HINT, tab.cap_t, tab.cap_e, 1,
        tab.rowptr, tab.cols, tab.lb, tab.off, tab.pair, tab.t, tab.b, tab.counts, dlb, dent_t, dent_b, dpos, dcell,
    )  # fmt: skip
    return dpos, dcell


def _ha_stage(q) -> bool:
    """Hopper: the sm90 fp32 tiles backward takes contiguous operands only (see ``bwd``). The sm80 one is stride-generic, so Ampere runs the views in place."""
    return q.device.type == "cuda" and torch.cuda.get_device_capability(q.device)[0] == 9


def _sm90_views_ok_after_qkv(q, k, v, o, lse, do, dq, dk, dv) -> bool:
    """Whether the sm90 fp32 tiles backward takes these operands as they are once q / k / v are restaged on dq's strides: the checks its routed impls
    make (leader / other / wgmma_5d3_st2 / tensor_core_large_n / sparse): q / k / v / dq / dk / dv on ONE stride set (dq / dk / dv contiguous,
    and q / k / v copied onto their exact stride tuple), o and do on one set with unit last stride, rows of DH (sparse: ``o.stride(-2) == DH``) and a row
    stride within 64 x 128 (leader / column), lse rows of unit stride, one dtype throughout."""
    return (
        dq.is_contiguous()
        and dk.is_contiguous()
        and dv.is_contiguous()
        and o.stride() == do.stride()
        and o.stride(-1) == 1
        and int(o.stride(-2)) == int(q.shape[-1])
        and int(o.stride(2)) <= 64 * 128
        and lse.stride(-1) == 1
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and len({x.dtype for x in (q, k, v, o, lse, do, dq, dk, dv)}) == 1
    )


BWD_CALL_HEADS = (4, 8, 12)  # the dense head counts of the shipped sizes (4 / 8 / 12)


def bwd_takes_call_heads(device) -> bool:
    """Whether the installed fp32 backward runs the call's real dense head count (4 / 8) instead of the 12-head zero padding: sm80 and sm100 / sm103
    (cc 8, cc 10). The results equal the padded call's except for fp32 reassociation: dk / dv on sm80, and dlb on sm100 for 128 < N < 2048 rows
    (the head sum is split into two parts there). The sm90 backward runs 12 heads only."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] in (8, 10)


def bwd(
    q,
    k,
    v,
    o,
    lse,
    do,
    params,
    tab: TileTables,
    scale,
    delta,
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
    amask=None,
    sid=None,
) -> None:
    """The fused dense periodic backward of one layer (NL = 1, P = 1): ``dq / dk / dv`` and the table cotangents (destination tensors)."""
    if (
        int(q.shape[0]) != 1
    ):  # the layer axis: the release step runs ONE layer per call (the pruned dispatcher has no NL > 1, N <= 512 engine)
        from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

        raise BundleUnsupported(
            f"periodic tiles backward: NL = {int(q.shape[0])} layers in one call (the route runs one layer per call)",
            "periodic_tiles_nl",
        )
    if (
        int(q.shape[3]) <= 32
    ):  # N <= 32 rows (the release rows are multiples of 128): not shipped, typed
        from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

        raise BundleUnsupported(
            f"periodic tiles backward: {int(q.shape[3])} rows (N <= 32 is not shipped; the release step pads to 128-row multiples)",
            "periodic_tiles_rows",
        )
    if (
        int(q.shape[2]) != 12
        and not (int(q.shape[2]) in BWD_CALL_HEADS and bwd_takes_call_heads(q.device))
    ):  # the sm90 dispatcher hard-codes HD = 12 (other head counts index past its buffers); sm80 / sm100 take 4 / 8 / 12 (bwd_takes_call_heads)
        raise ValueError(
            f"periodic tiles backward: {int(q.shape[2])} dense heads (the bundle runs 12)"
        )
    if int(q.shape[3]) > bwd_max_rows(
        q.device
    ):  # typed, before any launch: never a shared-memory write past the lists
        raise ValueError(
            f"periodic tiles backward: {int(q.shape[3])} rows exceed the dK / dV list capacity ({bwd_max_rows(q.device)} rows)"
        )
    mod = load("bwd")
    if mod is None:
        raise RuntimeError(f"periodic tiles backward bundle unavailable: {backend_error('bwd')}")
    rp, cols, lb, off, pair, t, b, cnt = tab.layer_view()
    # The N <= 128 engine (periodic_bwd_six_term_small_n, kernel/sm100/dispatch.py) takes only q / k / v by their strides: it reads o / lse / do and writes dq / dk / dv at
    # their CONTIGUOUS strides (periodic_bwd_six_term_large_n takes every operand by its strides). The release's 12-head fp32 path passes head-slice views of the consumer's
    # tensors (periodic_dense ``bf.views``): dF ~ F_max on the high-precision
    # pbox:8 gap cell).
    # Hopper (kernel/sm90): the fused backward needs q / k / v / dq / dk / dv on ONE stride set and o / do on another
    # (it raises "strides differ" otherwise); the 12-head high-precision release path passes the consumer's head-slice views (q / k / v
    # and dq / dk / dv with the packed row stride, o / lse / do strided):
    # the H100 high-precision step refused on the tiles route).
    outs = None
    if _ha_stage(q) and _sm90_views_ok_after_qkv(q, k, v, o, lse, do, dq, dk, dv):
        # Hopper, the release's high-precision view path: q / k / v (the packed-QKV head slices) are the only
        # operands off the bundle's stride rules, so they alone are staged, onto dq's strides; o / lse / do are read and dq / dk /
        # dv written in place by their strides (the same kernel and values as the full staging below, without its 6 other copies per layer)
        if (
            q.stride() != dq.stride()
        ):  # dq's exact strides, size-1 dims included (the bundle compares the full stride tuples; dq is
            # a head slice of the consumer's 24-head buffer: contiguous, but its leading strides are not a fresh tensor's)
            q, k, v = (_restage(x, dq) for x in (q, k, v))
    elif _ha_stage(q) and not all(x.is_contiguous() for x in (q, k, v, o, lse, do, dq, dk, dv)):
        q, k, v, o, lse, do = (_contig(x) for x in (q, k, v, o, lse, do))
        outs = (dq, dk, dv)
        dq, dk, dv = (torch.empty_like(x, memory_format=torch.contiguous_format) for x in outs)
    elif (
        int(q.shape[3]) <= SMALL_N_MAX_ROWS
        and torch.cuda.get_device_capability(q.device)[0] == 10
        and not all(x.is_contiguous() for x in (o, lse, do, dq, dk, dv))
    ):  # the periodic_bwd_six_term_small_n engine is the sm100 bundle's (dispatch.py); the sm80 backward is stride-generic (_ha_stage), so A100 runs the views in
        # place
        o, lse, do = (_contig(x) for x in (o, lse, do))
        outs = (dq, dk, dv)
        dq, dk, dv = (torch.empty_like(x, memory_format=torch.contiguous_format) for x in outs)
    mod.run(
        q,
        k,
        v,
        o,
        lse,
        do,
        None,
        None,
        amask,
        sid,
        params,
        None,
        None,
        rp,
        cols,
        lb,
        off,
        pair,
        t,
        b,
        cnt,
        float(scale),
        float(delta),
        1,
        2,
        dq,
        dk,
        dv,
        dlb,
        dent_t,
        dent_b,
    )
    if outs is not None:
        from nvalchemi_models.models.chi._backends.cute.layers import strided_copy as _SC

        for dst, g in zip(outs, (dq, dk, dv), strict=True):
            if dst.dim() == 5 and dst.shape[0] == 1:
                _SC.rows_(dst[0], g[0])
            else:
                _SC.copy_(dst, g)


def bwd_bf16(
    q,
    k,
    v,
    o,
    lse,
    do,
    params,
    tab: TileTables,
    scale,
    delta,
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
    amask=None,
    sid=None,
) -> None:
    """The default-class fused dense periodic backward (``_kernels/<arch>/periodic_dense_attention_backward``) of one layer (NL = 1, P = 1, at most
    12 dense heads): q / k / v / do / dq / dk / dv as the caller's fp32 or bf16 views (the default-class route's q / k / v hold bf16 values:
    exact), o / lse fp32. A bundle with ``TAKES_VIEWS`` converts what its kernels do not take as is (:mod:`default_views`: the strided_copy row kernel, a pass
    each way, the padded heads zeroed) and writes dq / dk / dv into the destinations, the table cotangents directly; a bundle without it
    takes bf16 operands and destinations only (anything else is a typed refusal)."""
    n = int(q.shape[3])
    if int(q.shape[0]) != 1 or int(q.shape[1]) != 1:
        from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

        raise BundleUnsupported(
            f"periodic tiles bf16 backward: NL {int(q.shape[0])} / P {int(q.shape[1])} (one layer, one pack per call)",
            "periodic_tiles_nl",
        )
    if n <= 32:
        from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

        raise BundleUnsupported(
            f"periodic tiles bf16 backward: {n} rows (the release step pads to 128-row multiples)",
            "periodic_tiles_rows",
        )
    if n > BWD_MAX_ROWS:
        raise ValueError(
            f"periodic tiles bf16 backward: {n} rows exceed the column-side list capacity ({BWD_MAX_ROWS} rows)"
        )
    mod = load("bwd_bf16")
    if mod is None:
        raise RuntimeError(
            f"periodic tiles bf16 backward bundle unavailable: {backend_error('bwd_bf16')}"
        )
    rp, cols, lb, off, pair, t, b, cnt = tab.layer_view()
    bf = torch.bfloat16
    if bwd_bf16_takes_views():
        fixed = getattr(mod, "FIXED_HEADS_ABOVE", None)
        heads = HDK if fixed is not None and n > int(fixed) else None
        q, k, v, o, lse, do, gq, gk, gv, post = prepare(
            q, k, v, o, lse, do, dq, dk, dv, heads=heads
        )
        mod.run(q, k, v, o, lse, do, None, None, amask, sid, params, None, None, rp, cols, lb, off, pair, t, b, cnt, float(scale),
                float(delta), 1, 2, gq, gk, gv, dlb, dent_t, dent_b)  # fmt: skip
        finish(post)
        return
    if q.dtype == k.dtype == v.dtype == do.dtype == dq.dtype == dk.dtype == dv.dtype == bf:
        mod.run(q, k, v, o, lse, do, None, None, amask, sid, params, None, None, rp, cols, lb, off, pair, t, b, cnt, float(scale),
                float(delta), 1, 2, dq, dk, dv, dlb, dent_t, dent_b)  # fmt: skip
        return
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

    #  a bundle without TAKES_VIEWS takes bf16 operands only
    raise BundleUnsupported(
        "periodic tiles bf16 backward: this bundle takes bf16 q / k / v / do / dq / dk / dv only (no TAKES_VIEWS); no torch cast here",
        "periodic_tiles_bf16_operands",
    )


def bwd_bf16_takes_views() -> bool:
    """Whether the loaded default-class backward takes the caller's views (fp32 / bf16, <= 12 heads; ``TAKES_VIEWS`` of its entry)."""
    mod = load("bwd_bf16")
    return bool(getattr(mod, "TAKES_VIEWS", False)) if mod is not None else False
