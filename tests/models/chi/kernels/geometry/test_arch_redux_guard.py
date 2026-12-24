# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static: a bundle that declares Hopper / Ampere (``CuteSpec.extra_capabilities``) never calls the f32 ``warp_redux_sync`` (the f32 warp-reduction fmin / fmax, which has no Hopper or Ampere form) outside a function that also branches on the architecture (``NO_REDUX_F32`` / ``_scalar()``, a shuffle-butterfly fallback)."""

from __future__ import annotations

import ast

import pytest

from nvalchemi_models.models.chi._kernels import _operations as registry
from nvalchemi_models.models.chi._kernels._layout import op_dir

GUARDS = ("NO_REDUX_F32", "_scalar(")
# A ratchet (like tests/test_release_rules.py): known unguarded files; empty since the list_images nbl_impl / wide_sublist_impl fix.
KNOWN_VIOLATIONS: dict[str, str] = {}


def _declared():
    return sorted(
        name
        for name, spec in registry.CUTE_SPECS.items()
        if getattr(spec, "extra_capabilities", ())
    )


def _unguarded(path):
    src = path.read_text()
    tree = ast.parse(src)
    bad = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        body = ast.get_source_segment(src, fn) or ""
        for call in [n for n in ast.walk(fn) if isinstance(n, ast.Call)]:
            f = call.func
            if not (isinstance(f, ast.Attribute) and f.attr == "warp_redux_sync"):
                continue
            ops = [a.value for a in call.args[1:] if isinstance(a, ast.Constant)]
            if any(o in ("fmin", "fmax") for o in ops) and not any(g in body for g in GUARDS):
                bad.append(f"{path.name}:{call.lineno} in {fn.name}")
    return sorted(set(bad))


@pytest.mark.parametrize("bundle", _declared())
def test_declared_bundle_has_no_unguarded_f32_redux(bundle):
    spec = registry.CUTE_SPECS[bundle]
    assert (9, 0) in spec.extra_capabilities or (8, 0) in spec.extra_capabilities
    bad = []
    for p in sorted(
        [*op_dir(spec.subdir, "common").glob("*.py"), *op_dir(spec.subdir, "sm100").glob("*.py")]
    ):
        if f"{bundle}/{p.name}" in KNOWN_VIOLATIONS:
            continue
        bad += _unguarded(p)
    assert not bad, (
        f"{bundle} declares sm90 / sm80 but calls warp_redux_sync fmin / fmax unguarded: {bad}"
    )
