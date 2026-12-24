# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The high-precision MLP chain wiring on CPU: layout, the prefix rewrite, the shape predicate and the release plan's ``chain_ok`` / ``run_chain`` against a fake entries object."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvalchemi_models.models.chi._backends.cute import gemm as _impls  # noqa: F401
from nvalchemi_models.models.chi._backends.cute.gemm.runners import FusedPhaseRunner
from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT
from tests.models.chi._src_text import code_only

# (``gemm.plan`` is the plan FUNCTION re-exported by the package: the module needs importlib)
P = importlib.import_module("nvalchemi_models.models.chi._backends.cute.gemm.plan")


K = KERNELS_ROOT / "sm100/layer_gemm_forward_high_precision"
WAIT = "cute.arch.griddepcontrol_wait()"  # compared as code (comments / layout ignored)


def _routed() -> set[Path]:
    """The modules the bundle can launch from: the import closure of the entry (``kernel/sm100/ENTRY``) over the bundle's sm100 and common
    directories (every import form, incl. call-time ones). Derived, so a prune that deletes a route shrinks it instead of breaking the counts."""
    dirs = (K, K.parent.parent / "common" / K.name)
    entry = K / bundle_layout.entry_row(K).split("::")[0].strip()
    seen, todo = set(), [entry]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                names = [n.module]
            else:
                continue
            todo += [
                d / f"{m.split('.')[0]}.py"
                for m in names
                for d in dirs
                if (d / f"{m.split('.')[0]}.py").exists()
            ]
    return seen


def _kernels(p: Path):
    """``(name, touches griddepcontrol, last body line)`` of every ``@cute.kernel`` in ``p``."""
    src = p.read_text()
    lines = src.splitlines()
    for fn in ast.walk(ast.parse(src)):
        if isinstance(fn, ast.FunctionDef) and any(
            "cute.kernel" in ast.unparse(d) for d in fn.decorator_list
        ):
            body = "\n".join(lines[fn.lineno - 1 : fn.end_lineno])
            yield fn.name, "griddepcontrol" in body, lines[fn.body[-1].end_lineno - 1].strip()


def _is_chain(stem: str) -> bool:
    return stem == "mlp_chain" or stem.startswith("mlp_chain_")


# chain module -> the plain module of the bundle it copies (a chain module with no plain twin is absent)
_CHAIN_COPIES = {
    "mlp_chain": "entry",
    "mlp_chain_phases": "dispatch",
    "mlp_chain_mid_m": "layer_fwd_three_term_mid_m",
}


def _pinned_base(p: Path) -> str | None:
    """The base module a THIN PIN wraps (b224 fold: ``mc_three_term_narrow`` -> ``narrow_n``, ``mlp_chain_prologue_rows`` -> ``layer_fwd_three_term_prologue_rows``): an ``mc_`` module with no
    ``@cute.kernel`` of its own whose only sibling import is ONE plain module of the bundle, else None."""
    if not _is_chain(p.stem):
        return None
    tree = ast.parse(p.read_text())
    if any(
        isinstance(f, ast.FunctionDef)
        and any("cute.kernel" in ast.unparse(d) for d in f.decorator_list)
        for f in ast.walk(tree)
    ):
        return None
    sib = {
        a.name
        for n in tree.body
        if isinstance(n, ast.Import)
        for a in n.names
        if (K / f"{a.name}.py").exists()
    }
    sib |= {
        n.module
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and n.module and (K / f"{n.module}.py").exists()
    }
    return next(iter(sib)) if len(sib) == 1 and not _is_chain(next(iter(sib))) else None


def test_chain_modules_are_prefixed_and_consistent():
    """Every chain (``mc_``) module resolves to the chain build: it imports the ``mc_`` copy of a sibling, never the bundle's plain module, with one
    exception -- a thin pin ``mc_X`` imports its own base ``X`` and calls it with a chain-build flag (``chain=True`` / ``pair=True``), so the plain
    build can never leak into the chain."""
    mc = {p.stem for p in K.glob("mlp_chain*.py")}
    routed = {p.stem for p in _routed()}
    assert "mlp_chain" in routed  # the entry routes to the chain
    assert mc <= routed, f"chain modules no route reaches (delete them): {sorted(mc - routed)}"
    plain = {p.stem for p in K.glob("*.py") if not _is_chain(p.stem)}
    for p in K.glob("mlp_chain*.py"):
        own = _pinned_base(p)
        if own is not None:
            flags = [  # the chain-build keywords of the pin's calls (not its docstring): all True, at least one
                k.value.value
                for c in ast.walk(ast.parse(p.read_text()))
                if isinstance(c, ast.Call)
                for k in c.keywords
                if k.arg in ("chain", "pair") and isinstance(k.value, ast.Constant)
            ]
            assert flags and all(v is True for v in flags), (
                f"{p.name}: a thin pin of {own} must call it with the chain build flag (got {flags})"
            )
        for line in p.read_text().splitlines():
            m = re.match(r"\s*(?:import|from)\s+(\w+)", line)
            if (
                m
                and m.group(1) in plain
                and m.group(1) in {_CHAIN_COPIES[q] for q in mc if q in _CHAIN_COPIES}
                and m.group(1) != own
            ):
                pytest.fail(
                    f"{p.name}: imports the bundle's own {m.group(1)} although an mc_ copy exists: {line.strip()}"
                )


def test_bundle_main_exposes_the_chain_entry_lazily():
    src = (K / "entry.py").read_text()
    tree = ast.parse(src)
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"run_qkv_norm", "run_o_dv", "run_gate_up", "run_down", "run_mlp", "mlp_ok"} <= names
    top_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert any("mlp_chain" in ast.dump(n) for n in top_imports), (
        "mlp_chain must be imported at module level: the loader pops the sibling modules after the load, a call-time import fails"
    )
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        assert not any(
            isinstance(n, (ast.Import, ast.ImportFrom)) and "mlp_chain" in ast.dump(n)
            for n in ast.walk(fn)
        ), fn.name


def _mlp_ok():
    src = (K / "entry.py").read_text()
    ns: dict = {}
    consts = re.search(r"^MLP_M_MIN.*$", src, re.MULTILINE).group(0)
    exec(consts, ns)  # noqa: S102
    fn = next(
        n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "mlp_ok"
    )
    exec(compile(ast.Module([fn], []), "mlp_ok", "exec"), ns)  # noqa: S102
    return ns["mlp_ok"]


@pytest.mark.parametrize(
    "m,d,i,ok",
    [
        (64, 768, 3072, True),
        (512, 2048, 8192, True),
        (384, 1280, 5120, True),
        (48, 768, 3072, False),
        (576, 768, 3072, False),
        (72, 768, 3072, False),
        (64, 8192, 3072, False),
        (64, 768, 20480, False),
        (64, 770, 3072, False),
    ],  # fmt: skip
)
def test_mlp_ok_shapes(m, d, i, ok):
    assert _mlp_ok()(m, d, i) is ok


class _E:
    def __init__(self, serves=True):
        self.calls = []
        self.serves = serves

    def mlp_ok(self, m, d, i, save=False):
        return self.serves and 64 <= m <= 512

    def run_mlp(self, *a, **k):
        self.calls.append((a, k))

    def run_qkv_norm(
        self, x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, p2=None, y_col0=0
    ):  # a "fused entry" (takes p2)
        pass

    def run_gate_up(self, x, w, h, *, pdl=False, save=None, p2=None):
        pass


def _plan(name, rows, want_save=False, width=768, n=6144, prologue="fused"):
    spec = SimpleNamespace(
        name=name,
        want_save=want_save,
        prologue=[SimpleNamespace(width=width, eps=1e-6)],
        p=lambda k: n,
    )
    return SimpleNamespace(spec=spec, rows=rows, prologue=prologue, runner=None)


@pytest.mark.parametrize(
    "serves,save,rows,ok",
    [
        (True, False, 128, True),
        (False, False, 128, False),
        (True, True, 128, False),
        (True, False, 32, False),
    ],
)
def test_chain_ok_and_run_chain(serves, save, rows, ok):
    e = _E(serves)
    r = FusedPhaseRunner(e, native=True)
    p6, p7 = _plan("mlp_gate_up", rows, want_save=save), _plan("mlp_down", rows)
    p6.runner = r
    assert P.chain_ok(p6, p7) is ok
    assert P.chain_ok(_plan("mlp_gate_up", rows, prologue="split"), p7) is False
    pack = SimpleNamespace(plane=lambda i: object())
    side = {"g_a": 1, "g_b": 2, "row_mask": 3}
    out = P.run_chain(
        p6,
        p7,
        {"x_res": 4, "y_br": 5},
        pack,
        side,
        {"h": 6, "v_out": 7},
        pack,
        {"y_mlp": 8},
        pdl=True,
    )
    assert out is ok and bool(e.calls) is ok
    if ok:
        (a, k) = e.calls[0]
        assert (
            k["pdl"] is True
            and k["p2"][0] == 2
            and k["p2"][2] == 4
            and k["p2"][8] == 7
            and a[2] == 6
            and a[3] == 8
        )


def test_mlp_chain_pdl_kernels_wait_unconditionally_at_the_end():
    """The chain's multi-warp kernels (``phase_kernel`` / ``three_term_kernel`` / ``narrow_kernel`` / ``x3p2_kernel`` / ``chain_kernel`` / ``pair_kernel``) end with an unconditional
    ``griddepcontrol_wait`` (the transitivity rule of the sm90 dbl install): a secondary that waits only under role guards can complete before its primary. The ``reduce_*`` kernels wait
    first under the bare PDL flag, ``_p2_kernel`` is the non-PDL first launch (the batch note's allow list)."""
    tail = {
        "phase_kernel",
        "three_term_kernel",
        "narrow_kernel",
        "x3p2_kernel",
        "chain_kernel",
        "pair_kernel",
    }
    # the chain's sources: the routed mc_ modules plus the bases their thin pins build (b224 fold: the pinned kernels live in the base, once)
    mc = sorted(p for p in _routed() if _is_chain(p.stem))
    chain = sorted(set(mc) | {K / f"{b}.py" for b in map(_pinned_base, mc) if b})
    found = [(p.name, name, last) for p in chain for name, _, last in _kernels(p) if name in tail]
    assert found, "the routed chain launches no multi-warp kernel: the scan is vacuous"
    for f, name, last in found:
        assert code_only(last) == code_only(WAIT), (f, name)


def test_every_pdl_kernel_of_the_bundle_ends_with_the_unconditional_wait():
    """Every module the entry routes to (the bundle's own engines AND the ``mc_`` chain, :func:`_routed`): every ``@cute.kernel`` that touches ``griddepcontrol`` ends with the unconditional
    ``griddepcontrol_wait``. Exceptions with proofs in the batch note: the
    ``reduce_*`` kernels (every thread waits first under the bare PDL flag, last launch) and ``_p2_kernel`` (the non-PDL first launch)."""
    allow = {"_p2_kernel", "reduce_kernel", "reduce_kernel_scalar", "reduce_kernel_scalar_wide", "reduce_row_major_kernel"}  # fmt: skip
    kern = [(p.name, name, pdl, last) for p in sorted(_routed()) for name, pdl, last in _kernels(p)]
    pdl = [(f, name, last) for f, name, uses, last in kern if uses and name not in allow]
    assert pdl, "no routed PDL kernel: the scan is vacuous"
    for f, name, last in pdl:
        assert code_only(last) == code_only(WAIT), (f, name)
    # the allow list names live kernels only (a pruned exception must leave the list, not linger as a blanket pass)
    assert allow <= {name for _, name, _, _ in kern}, sorted(
        allow - {name for _, name, _, _ in kern}
    )
