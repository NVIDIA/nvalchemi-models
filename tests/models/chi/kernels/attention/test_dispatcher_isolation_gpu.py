# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The high-precision and the default list-attention lines run in ONE process, in either load order, on their real kernels.

Each case is the kernel-vs-reference double backward of ``test_list_attn_double_backward_hl_gpu`` (forward, first-order gradients with
``create_graph``, backward through them, against the same call on the reference route). The bundles of both lines import a sibling
file named ``kernel``; a bare name left behind by the first load answered the second bundle's import with the first one's module. Both
orders run in a fresh process so that nothing is loaded beforehand, and the high-precision case runs on the shapes both
architectures serve (HL <= 12)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[5]  # the directory holding ``tests/``
_SHAPES = ((8, 4), (24, 12))
_BOUND = {"six_term": 1e-4, "bf16": 6e-2}


def scenario(first: str) -> None:
    """Run in a fresh process: the cases of both lines, ``first`` line first. Raises on any failure."""
    from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
    from nvalchemi_models.models.chi._backends.cute.training import double_backward as db
    from tests.models.chi.kernels.attention.test_list_attn_double_backward_hl_gpu import (
        WRT,
        _geom_inputs,
        _rel,
        _run,
        _with_lattice,
    )

    lines = ("six_term", "bf16") if first == "high_precision" else ("bf16", "six_term")
    lfa._REFERENCE = False
    lfa.set_list_floor_min(
        -23.0
    )  # the bf16 kernel contract at HL < 8: the pair-bias floor must not bind
    for line in lines:
        for h, hl in _SHAPES:
            x = _with_lattice(_geom_inputs("molecule", h, hl, 128, m=-23.0), "molecule")
            got = _run(x, line, "kernel")
            want = _run(x, line, "reference")
            rels = {
                n: _rel(got[n], want[n]) for n in WRT if got[n] is not None and want[n] is not None
            }
            assert rels, f"{line} H{h}_HL{hl}: no leaf compared"
            assert all(torch.isfinite(got[n]).all() for n in rels), (
                f"{line} H{h}_HL{hl}: non-finite kernel output"
            )
            bad = {n: r for n, r in rels.items() if r > _BOUND[line]}
            assert not bad, f"{line} H{h}_HL{hl}: kernel vs reference over {_BOUND[line]:g}: {bad}"
    names = set(sys.modules)
    # both double-backward bundles were loaded through their dispatchers (the kernels ran), and no bare sibling name is left
    assert any(n.startswith("_dbl_x6_") for n in names), (
        "the high-precision double backward did not load"
    )
    assert any(n.startswith("_list_attn_bwd_bf16") for n in names), (
        "the default first-order backward did not load"
    )
    assert any(n.startswith("_list_attn_dbl_bwd_bf16") for n in names), (
        "the default double backward did not load"
    )
    assert "kernel" not in names
    db.disable()


@pytest.mark.parametrize("first", ["high_precision", "default"])
def test_both_list_attention_lines_in_one_process(first):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(_ROOT), *(p for p in sys.path if p)]))
    mod = "tests.models.chi.kernels.attention.test_dispatcher_isolation_gpu"
    code = f"from {mod} import scenario; scenario({first!r})"
    r = subprocess.run(  # noqa: S603  fixed argv, no untrusted input
        [sys.executable, "-c", code], cwd=_ROOT, env=env, capture_output=True, text=True, timeout=1800, check=False
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
