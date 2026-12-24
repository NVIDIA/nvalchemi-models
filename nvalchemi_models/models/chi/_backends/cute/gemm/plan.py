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

"""``plan`` / ``run`` / the implementation table of ``gemm_core``.

``plan(spec, M, pack, device)`` is host-only: it picks, for the INSTANCE (``spec.name``), the first row of its implementation
list whose predicate passes (arch, model, rows window, head geometry, int32 addressing) and whose kernels load, else the torch
row, and records which hooks run FUSED in the row and which run SPLIT (rows pre-pass, torch glue) in ``plan.notes``.
``run(plan, a, pack, side, outs, ws, pdl=)`` is destination passing: no allocation, no host sync, CUDA-graph capturable on the
native rows (the torch rows allocate temporaries)."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.gemm.pack import WeightPack
from nvalchemi_models.models.chi._backends.cute.gemm.runners import rows_pre, stats_glue
from nvalchemi_models.models.chi._backends.cute.gemm.spec import (
    CD,
    NB,
    GemmSpec,
    Precision,
    ResNorm,
    ResNormBwd,
)
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    BundleUnsupported,
    ModelSpec,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    ARCH_SM100A,
    ARCH_SM103A,
    Arch,
    Internal,
    device_arch,
    kernel_usable,
)
from nvalchemi_models.models.chi._kernels._loading import LOCK

__all__ = [
    "chain_ok",
    "run_chain",
    "GemmImpl",
    "GemmPlan",
    "RowsImpl",
    "impls_for",
    "plan",
    "register_gemm_impl",
    "register_rows_impl",
    "rows_for",
    "run",
    "unregister_gemm_impl",
]

INT32_ELEMS = 1 << 31
BLACKWELL_ARCHS = (ARCH_SM103A, ARCH_SM100A)
MAX_ROWS = 131072  # the layer cap
_BWD_STRICT = {
    "attention_output_backward",
    "mlp_down_backward",
}  # the int32 edge: ``rows x W`` must stay strictly below 2^31 there


def _takes_kw(f: Any, kw: str) -> bool:
    try:
        params = inspect.signature(f).parameters
    except (TypeError, ValueError):
        return False
    return kw in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _width(spec: GemmSpec) -> int:
    """The widest dimension of the instance's phase weights (bounds the int32 element offsets of the installed kernels)."""
    h, d, i, hl = spec.p("h", 0), spec.p("d", spec.p("N", 0)), spec.p("i", 0), spec.p("hl", 0)
    if spec.name in ("attention_qkv", "attention_qkv_backward"):
        return max(3 * h * 128 + 2 * hl * NB, d)
    if spec.name in ("attention_output", "attention_output_backward"):
        return max(d, h * 128, hl * CD)
    if spec.name in ("mlp_gate_up", "mlp_gate_up_backward"):
        return max(2 * i, d)
    if spec.name in ("mlp_down", "mlp_down_backward"):
        return max(d, i)
    return 0


@dataclass(frozen=True)
class GemmImpl:
    """One implementation row of an instance's table.

    Attributes:
        name: Row name (recorded in the plan).
        precision: The mode served (``BF16`` = default class, ``THREE_TERM`` = high_precision class, ``SIX_TERM``; ``None`` = any).
        native: A kernel (needs a native arch); False = a torch row.
        coverage: Instance ids (``"attention_qkv"`` ...) the row implements.
        loader: Returns the runner (called lazily, cached by the caller).
        fuses: Optional hooks the row fuses (``"P2"``, ``"E5"`` ...); every other optional hook of the spec runs SPLIT.
        heads / max_dims / max_rows / max_rows_default / windows: the plan-time predicate (``windows``: ``{instance: (lo, hi)}``
            rows where the row beat the row behind it in the gate A/B; an instance missing from it is never served).
        min_rows: the row floor of the whole row (every instance); below it the plan takes the next row with the reason
            recorded in ``notes`` (``kernel-three_term-high_precision``: 64, the pack-64 granule).
        enabled: False = skipped unless forced by ``only=``.
    """

    name: str
    precision: Precision | None
    native: bool
    coverage: frozenset
    loader: Callable[[], Any]
    fuses: frozenset = frozenset()
    heads: tuple[int, ...] | None = None
    max_dims: tuple[int, int] | None = None
    max_rows: dict | None = None
    max_rows_default: int | None = None
    windows: dict | None = None
    min_rows: int | None = None
    note: str = ""
    enabled: bool = True
    available: Callable[[Any], str | None] | None = (
        None  # (device) -> reason it cannot run, for rows with a runtime switch
    )
    archs: tuple[Arch, ...] | None = (
        None  # native rows: the archs the kernel was built / gated for (None = Blackwell: sm_100a, sm100)
    )

    def reason(
        self,
        spec: GemmSpec,
        rows: int,
        arch: Arch | None,
        model: ModelSpec | None,
        device: Any = None,
    ) -> str | None:
        if spec.name not in self.coverage:
            return f"{spec.name} not covered"
        if self.windows is not None:
            lo, hi = self.windows.get(spec.name, (0, 0))
            if not lo <= rows <= hi:
                return f"rows={rows} outside the measured-win window [{lo}, {hi}] of {spec.name}"
        if self.min_rows is not None and rows < self.min_rows:
            return f"rows={rows} below the {self.min_rows}-row floor of {self.name} (the pack-64 granule)"
        if self.native and arch is None:
            return "no device"
        if self.native and not kernel_usable(Internal.GEMM_CORE, arch):
            return f"no native kernel for sm_{arch[0]}{arch[1]}"
        if self.native and tuple(arch) not in (self.archs or BLACKWELL_ARCHS):
            return f"{self.name} has no kernel for sm_{arch[0]}{arch[1]}"
        if self.available is not None and (why := self.available(device)) is not None:
            return why
        limit = (self.max_rows or {}).get(spec.name, self.max_rows_default)
        if limit is not None and rows > limit:
            return f"rows={rows} above the gated limit {limit}"
        if (
            model is not None
            and self.max_dims is not None
            and (model.hidden > self.max_dims[0] or model.mlp_dim > self.max_dims[1])
        ):
            return f"hidden/mlp {model.hidden}/{model.mlp_dim} above the gated rung {self.max_dims}"
        if self.native and spec.name in (
            "attention_qkv",
            "attention_output",
            "attention_qkv_backward",
            "attention_output_backward",
        ):
            h, hl = spec.p("h"), spec.p("hl")
            if self.heads is not None and h not in self.heads:
                return f"heads={h} not in {self.heads}"
            if hl != h // 2:
                return f"head geometry HL={hl}, H={h} (the kernels: HL = H / 2, DH = 128)"
        if self.native and spec.name in (
            "attention_qkv",
            "attention_output",
            "mlp_gate_up",
            "mlp_down",
            "attention_qkv_backward",
            "attention_output_backward",
            "mlp_gate_up_backward",
            "mlp_down_backward",
        ):
            n = rows * _width(spec)
            if n >= INT32_ELEMS if spec.name in _BWD_STRICT else n > INT32_ELEMS:
                return f"rows x W = {n} past the int32 element addressing"
        return None


@dataclass(frozen=True)
class RowsImpl:
    """One split-prologue implementation row (the P2 / P3 rows pre-pass): ``name``, ``native`` and a loader of the entries."""

    name: str
    native: bool
    loader: Callable[[], Any]
    note: str = ""

    def reason(self, width: int, arch: Arch | None) -> str | None:
        if not self.native:
            return None
        if arch is None:
            return "no device"
        if not kernel_usable(Internal.ROWS, arch):
            return f"no native kernel for sm_{arch[0]}{arch[1]}"
        if width % 128 or width > 4096:
            return f"width={width}: the row kernels take a multiple of 128 up to 4096"
        return None


_TABLE: dict[str, list[GemmImpl]] = {}
_ROWS: list[RowsImpl] = []


def impls_for(instance: str) -> list[GemmImpl]:
    """The ordered implementation rows of an instance (first usable wins)."""
    return list(_TABLE.get(instance, ()))


def register_gemm_impl(instance: str | None, impl: GemmImpl, *, first: bool = True) -> None:
    """Add ``impl`` to the table of ``instance`` (``None``: every instance in ``impl.coverage``); ``first``: ahead of every
    existing row, else just ahead of the trailing torch row. A row of the same name is replaced."""
    names = [instance] if instance is not None else sorted(impl.coverage)
    with LOCK:
        for n in names:
            rows = [r for r in _TABLE.get(n, []) if r.name != impl.name]
            rows.insert(0 if first else max(len(rows) - 1, 0), impl)
            _TABLE[n] = rows


def unregister_gemm_impl(instance: str, name: str) -> None:
    """Drop the row ``name`` from ``instance``'s table (tests / A-B arms that registered a temporary row)."""
    with LOCK:
        _TABLE[instance] = [r for r in _TABLE.get(instance, []) if r.name != name]


def register_rows_impl(impl: RowsImpl, *, first: bool = True) -> None:
    with LOCK:
        _ROWS[:] = [r for r in _ROWS if r.name != impl.name]
        _ROWS.insert(0 if first else max(len(_ROWS) - 1, 0), impl)


# ------------------------------------------------------------------------------------------------------- the plan
@dataclass(frozen=True)
class GemmPlan:
    """The host-resolved plan of one instance at one row count (fixed for the life of a graph).

    Attributes:
        spec / rows: The instance and ``M``.
        impl: The chosen :class:`GemmImpl` row (``impl.name`` in the layer / head ``impls`` records).
        native: The GEMM row is a kernel.
        fused / split: Optional hooks of the spec run inside the row / around it (rows pre-pass, torch glue).
        prologue: ``"split"`` (the P2 / P3 rows pre-pass ran or runs before the GEMM) or ``"fused"``.
        ws_bytes: The row's own scratch in ``run(..., ws=)``; a split plan whose caller passes no ``outs['a_norm']`` needs
            ``extras[1]`` (the normed-A bytes) more IN FRONT of it (:attr:`ws_total`).
        notes: Why each hook / row was chosen, plus the skipped rows' reasons.
        strided_a: The row takes row-strided activations (``attention_output`` / ``attention_output_backward`` live-head slices).
        scatter_native: ``attention_qkv``: the row writes the dead-head scatter itself.
    """

    spec: GemmSpec
    rows: int
    impl: GemmImpl
    runner: Any = field(compare=False, repr=False)
    rows_impl: RowsImpl | None = None
    rows_runner: Any = field(default=None, compare=False, repr=False)
    native: bool = False
    fused: tuple[str, ...] = ()
    split: tuple[str, ...] = ()
    prologue: str = "split"
    ws_bytes: int = 0
    notes: tuple[str, ...] = ()
    strided_a: bool = False
    scatter_native: bool = False
    extras: Any = field(default=None, compare=False, repr=False)

    @property
    def name(self) -> str:
        return self.impl.name

    @property
    def ws_total(self) -> int:
        """Workspace bytes when ``outs`` carries no ``a_norm`` (the split form's normed A is then carved from ``ws``)."""
        return self.extras[1] + self.ws_bytes


def plan(
    spec: GemmSpec,
    rows: int,
    pack: WeightPack | None,
    device: torch.device | str | None = None,
    *,
    arch: Arch | str | None = "auto",
    native: bool = True,
    only: str | None = None,
    model: ModelSpec | None = None,
    prologue: str = "split",
    require_native: bool = False,
) -> GemmPlan:
    """Resolve the implementation of ``spec`` at ``rows``. Host only.

    Args:
        spec: The instance (:mod:`.instances`).
        rows: ``M`` (``M % 16 == 0``).
        pack: The weight pack the call will use (live-head variants are separate packs); ``None`` plans without sizes.
        device: The device (arch for the native predicates when ``arch="auto"``).
        arch: ``"auto"`` = the device's, ``None`` = no device (torch rows), or ``(major, minor)``.
        native: False forces the torch rows.
        only: Force a row by name (an A/B arm).
        model: The model (``max_dims`` gating of the rows).
        prologue: ``"split"`` (P2 / P3 as the rows pre-pass: the layer's data flow) or ``"fused"`` (only rows whose ``fuses``
            hold the hook; a row that does not is skipped).
        require_native: Refuse (``RuntimeError``) instead of falling back to a torch row.
    """
    if rows % 16 or rows < 16:
        raise ValueError(f"gemm_core: M={rows} must be a multiple of 16 and >= 16")
    ar = device_arch(device) if isinstance(arch, str) and arch == "auto" else arch
    skipped: list[str] = []
    want = {"P2", "P3"} & set(spec.hooks)
    for impl in list(_TABLE.get(spec.name, ())):
        if impl.precision not in (None, spec.precision) or (only is not None and impl.name != only):
            continue
        if not impl.enabled and impl.name != only:
            skipped.append(f"{impl.name}: disabled (module switch; only= forces it)")
        elif impl.native and not native:
            skipped.append(f"{impl.name}: native kernels not requested")
        elif prologue == "fused" and want - set(impl.fuses):
            skipped.append(f"{impl.name}: does not fuse {sorted(want - set(impl.fuses))}")
        elif (why := impl.reason(spec, rows, ar, model, device)) is not None:
            skipped.append(f"{impl.name}: {why}")
        else:
            try:
                runner = impl.loader()
            except Exception as e:  # noqa: BLE001 -- no DSL / no GPU: the next row
                skipped.append(f"{impl.name}: does not load ({type(e).__name__}: {str(e)[:120]})")
                continue
            pl = _finish(
                spec,
                rows,
                pack,
                impl,
                runner,
                ar,
                native,
                prologue,
                skipped,
                require_native,
                device,
            )
            check_live_head_pack(pl, pack)
            return pl
    raise RuntimeError(
        f"no gemm_core implementation of {spec.name} [{spec.precision.value}]: "
        + "; ".join(skipped)
    )


def _finish(
    spec, rows, pack, impl, runner, arch, native, prologue, skipped, require_native, device
) -> GemmPlan:
    if require_native and not impl.native:
        raise RuntimeError(f"{spec.name}: no native row ({'; '.join(skipped)})")
    hooks = set(spec.hooks)
    inherent = set(getattr(runner, "INHERENT", ())) & hooks
    fused = sorted((set(impl.fuses) & hooks) | inherent)
    notes = [f"{spec.name} <- {impl.name}" + (" (native)" if impl.native else " (torch rows)")]
    notes += [f"skipped {s}" for s in skipped]
    pro = {"P2", "P3"} & hooks
    split_pro = (
        bool(pro)
        and not getattr(runner, "FUSES_PROLOGUE", False)
        and (prologue == "split" or not pro <= set(impl.fuses))
    )
    rows_impl = rows_runner = None
    if hasattr(runner, "bind_native"):
        runner.bind_native(
            bool(native and arch is not None and kernel_usable(Internal.ROWS, arch))
        )  # arch None = no device: torch rows (a CPU reference plan on a GPU node must not get the CUDA rows kernel); the rows kernels are Blackwell-only (registry row)
    if split_pro and spec.name not in getattr(runner, "OWN_PRE_FOR", ()):
        width = next(s.width for s in spec.prologue if isinstance(s, (ResNorm, ResNormBwd)))
        rskipped: list[str] = []
        for r in list(_ROWS):  # noqa: PERF101  a snapshot: register_rows_impl may replace rows meanwhile
            if r.native and not native:
                rskipped.append(f"{r.name}: native kernels not requested")
            elif (why := r.reason(width, arch)) is not None:
                rskipped.append(f"{r.name}: {why}")
            else:
                try:
                    rows_runner, rows_impl = r.loader(), r
                    break
                except Exception as e:  # noqa: BLE001
                    rskipped.append(f"{r.name}: does not load ({type(e).__name__}: {str(e)[:100]})")
        if rows_runner is None:
            raise RuntimeError("no rows implementation: " + "; ".join(rskipped))
        notes += [f"rows skipped {s}" for s in rskipped]
    if split_pro:
        who = rows_impl.name if rows_impl else getattr(runner, "name", impl.name)
        notes.append(f"{'/'.join(sorted(pro))}: SPLIT (pre-pass: {who})")
    notes += [
        f"{h}: {'fused' if h in fused else 'SPLIT (torch glue)'}"
        for h in sorted(hooks)
        if h not in pro
    ]
    if pro and not split_pro:
        notes += [f"{h}: fused" for h in sorted(pro)]
    extras, ws_r = (None, 0)
    if hasattr(runner, "prepare"):
        extras, ws_r = runner.prepare(spec, rows, pack, device)
    a_bytes = 0
    if split_pro:
        seg = next(s for s in spec.prologue if isinstance(s, (ResNorm, ResNormBwd)))
        a_bytes = _align(rows * seg.width * (2 if spec.precision is Precision.BF16 else 4))
    sn = bool(
        spec.name == "attention_qkv"
        and spec.p("scatter")
        and impl.native
        and getattr(runner, "scatter_native", lambda: False)()
    )
    return GemmPlan(
        spec, rows, impl, runner, rows_impl, rows_runner, impl.native, tuple(fused),
        tuple(sorted(hooks - set(fused) - pro)) + (tuple(sorted(pro)) if split_pro else ()), "split" if split_pro else "fused",
        ws_r, tuple(notes), bool(getattr(runner, "STRIDED_A", False)), sn, (extras, a_bytes),
    )  # fmt: skip


def rows_for(width: int, arch: Arch | None, native: bool = True) -> tuple[RowsImpl, Any]:
    """The row-phase entries (``run_residual_norms`` / ``run_input_norm`` / ``_bwd``) for the stages the fused prologues do not
    absorb (the last layer's final residual, the layer-0 input-norm backward): the first usable :class:`RowsImpl`."""
    skipped: list[str] = []
    for r in list(_ROWS):  # noqa: PERF101  a snapshot: register_rows_impl may replace rows meanwhile
        if r.native and not native:
            skipped.append(f"{r.name}: native kernels not requested")
        elif (why := r.reason(width, arch)) is not None:
            skipped.append(f"{r.name}: {why}")
        else:
            try:
                return r, r.loader()
            except Exception as e:  # noqa: BLE001
                skipped.append(f"{r.name}: does not load ({type(e).__name__}: {str(e)[:100]})")
    raise RuntimeError("no rows implementation: " + "; ".join(skipped))


def _align(n: int) -> int:
    return -(-n // 256) * 256


def _carve(
    ws: Tensor | None, offset: int, nbytes: int, dtype: torch.dtype, shape: tuple[int, ...]
) -> Tensor:
    if ws is None or ws.numel() < offset + nbytes:
        have = None if ws is None else ws.numel()
        raise ValueError(
            f"gemm_core: workspace of {offset + nbytes} bytes required (plan.ws_bytes), got {have}"
        )
    return ws[offset : offset + nbytes].view(dtype).view(shape)


def run(
    plan: GemmPlan,
    a: Mapping[str, Tensor],
    pack: WeightPack,
    side: Mapping[str, Tensor],
    outs: Mapping[str, Tensor],
    ws: Tensor | None = None,
    *,
    pdl: bool = False,
    part: str = "all",
) -> None:
    """Run the instance (destination passing; see :meth:`GemmSpec.io` for the names).

    ``ws``: a uint8 workspace of ``plan.ws_bytes`` (split-form ``a_norm`` scratch when ``outs`` has none, the row's scratch).
    ``part``: ``"all"`` (pre-pass + GEMM + split glue), ``"pre"`` (only the split P2 / P3 pre-pass: writes ``v_out`` / ``dt_out``
    and ``a_norm``) or ``"gemm"`` (the GEMM + glue on a pre-applied ``a['a_norm']``): the layer runs the pre-pass of layer
    ``l + 1`` at the tail of layer ``l`` (its inter-layer ``xn`` data flow). A fused plan has no pre-pass.
    """
    return _run(plan, a, pack, side, outs, ws, pdl=pdl, part=part)


def chain_ok(plan6: GemmPlan, plan7: GemmPlan) -> bool:
    """Whether mlp_gate_up (gate_up) and mlp_down (down) run as the bundle's ONE chain entry (``mlp_chain``) on these plans."""
    fn = getattr(plan6.runner, "chain_ok", None)
    return bool(fn is not None and plan6.prologue == "fused" and fn(plan6, plan7))


def run_chain(
    plan6: GemmPlan,
    plan7: GemmPlan,
    a6: Mapping[str, Tensor],
    pack6: WeightPack,
    side6: Mapping[str, Tensor],
    outs6: Mapping[str, Tensor],
    pack7: WeightPack,
    outs7: Mapping[str, Tensor],
    *,
    pdl: bool = False,
) -> bool:
    """mlp_gate_up + mlp_down as one launch chain when :func:`chain_ok` (returns True), else False and NOTHING ran (the caller runs the two phases)."""
    if not chain_ok(plan6, plan7):
        return False
    plan6.runner.mlp_chain(plan6, plan7, a6, pack6, pack7, side6, outs6, outs7, bool(pdl))
    return True


def live_head_pack(spec: GemmSpec, pack: WeightPack | None) -> bool:
    """``attention_output`` / ``attention_output_backward`` with the live-head pack (``W_o`` of the ``hq < H`` list heads only): the ``o`` / ``go`` operand is then the row-strided
    ``[:, :hq DH]`` column slice of the full-width buffer, which only a ``STRIDED_A`` row takes (``layer.py`` picks that pack only when
    ``plan.strided_a``)."""
    if (
        spec.name not in ("attention_output", "attention_output_backward")
        or pack is None
        or not pack.k_segments
    ):
        return False
    hq, h = spec.p("hq"), spec.p("h")
    return hq != h and pack.k_segments[0][1] == hq * spec.p("dh")


def check_live_head_pack(plan: GemmPlan, pack: WeightPack | None) -> None:
    """Typed refusal of a live-head ``attention_output`` / ``attention_output_backward`` pack on a row that takes no row-strided activations (the contract the layer keeps)."""
    if not plan.strided_a and live_head_pack(plan.spec, pack):
        raise BundleUnsupported(
            f"{plan.spec.name}: the live-head (hq={plan.spec.p('hq')} of H={plan.spec.p('h')}) o_dv pack needs a row-strided-activation row; "
            f"{plan.impl.name} takes contiguous activations only: pass the full-width pack (layer.py does so unless plan.strided_a)",
            "o_dv_live_pack",
        )


def _run(
    plan: GemmPlan,
    a: Mapping[str, Tensor],
    pack: WeightPack,
    side: Mapping[str, Tensor],
    outs: Mapping[str, Tensor],
    ws: Tensor | None = None,
    *,
    pdl: bool = False,
    part: str = "all",
) -> None:
    spec = plan.spec
    check_live_head_pack(plan, pack)
    extras, a_bytes = plan.extras
    t_out = dict(outs)
    carved = False
    if plan.prologue == "split":
        if part in ("all", "pre"):
            if "a_norm" not in t_out:
                seg = next(s for s in spec.prologue if isinstance(s, (ResNorm, ResNormBwd)))
                dt = torch.bfloat16 if spec.precision is Precision.BF16 else torch.float32
                t_out["a_norm"] = _carve(ws, 0, a_bytes, dt, (plan.rows, seg.width))
                carved = True
            pre = getattr(plan.runner, "pre", None)
            if pre is not None:
                pre(plan, a, pack, side, t_out, pdl)
            else:
                rows_pre(plan.rows_runner, spec, a, side, t_out, pdl)
        if part == "pre":
            return
    elif part == "pre":
        return
    ga = {**a, "a_norm": t_out["a_norm"]} if "a_norm" in t_out else a
    ws_r = ws[a_bytes:] if (carved and ws is not None) else ws
    plan.runner.run(plan, ga, pack, side, t_out, ws_r, pdl)
    if "E5" not in plan.fused:
        stats_glue(spec, ga, side, t_out)
