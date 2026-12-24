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

"""Release rules for ``src/chi``: the CuTe DSL is the only kernel line."""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "nvalchemi_models" / "models"
PKG = SRC / "chi"
CUTE = PKG / "_kernels"


def _is_kernel_source(path: Path) -> bool:
    """A file of a kernel source set: ``_kernels/<arch or common>/<op>/...`` (the loader and backend modules sit higher)."""
    try:
        parts = path.relative_to(CUTE).parts
    except ValueError:
        return False
    return len(parts) >= 3


NVCC_REGISTRY = PKG / "_kernels" / "_operations.py"

RULES = {
    "warp": "imports warp",
    "nvalchemiops": "imports nvalchemiops (its Warp kernels)",
    "triton": "imports triton (hand-written / imported Triton; Inductor's own is allowed)",
    "cpp_extension": "uses torch.utils.cpp_extension (the nvcc JIT build)",
    "warp_module": "imports one of chi's own warp_* modules",
    "nvcc_kernel": "names the nvcc kernel line: KernelSpec, or a spec name of its registry (kernel('<name>'), ...)",
    "native_source": "a .cu / .cpp / header file under src/chi",
    "round_suffix": "a string literal ending in a round suffix (_r<N>): spec, bundle and field names lose it",
    "importer": "imports warp / nvalchemiops at runtime (the importer check)",
}

# The ratchet: today's offenders, as (rule, where). ``where`` is a repo-relative file, a directory prefix ending in
# "/" (covers every file under it), or for "importer" the importing module. Remove an entry in the commit that
# removes its offender; an entry that matches nothing fails the test.
KNOWN_VIOLATIONS: frozenset[tuple[str, str]] = frozenset()

NATIVE_SUFFIXES = frozenset({".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hpp"})
ROUND_SUFFIX = re.compile(r"_r[0-9]+$")
IMPORT_CALLS = frozenset({"import_module", "__import__"})


def _rel(path: Path) -> str:
    rel = path.relative_to(REPO).as_posix()
    return rel + "/" if path.is_dir() else rel


def nvcc_spec_names() -> frozenset[str]:
    """The names of the nvcc ``KernelSpec`` registry (first argument of each ``KernelSpec(...)``); empty once the
    registry is gone."""
    if not NVCC_REGISTRY.exists():
        return frozenset()
    names = set()
    for node in ast.walk(ast.parse(NVCC_REGISTRY.read_text())):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "KernelSpec"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.add(node.args[0].value)
    return frozenset(names)


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _imported_names(node: ast.AST) -> list[str]:
    """Dotted names an import statement / literal import call reaches; relative names keep their leading dots."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = "." * node.level + (node.module or "")
        sep = "" if base.endswith(".") else "."
        return [base] + [f"{base}{sep}{alias.name}" for alias in node.names]
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        arg = node.args[0]
        if name in IMPORT_CALLS and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return [arg.value]
    return []


def _import_rules(name: str) -> set[str]:
    parts = name.lstrip(".").split(".")
    rules = set()
    if not name.startswith("."):
        if parts[0] in ("warp", "nvalchemiops", "triton"):
            rules.add(parts[0])
        if name.startswith("torch.utils.cpp_extension"):
            rules.add("cpp_extension")
    if (name.startswith(".") or parts[0] == "chi") and any(p.startswith("warp_") for p in parts):
        rules.add("warp_module")
    return rules


def _string_rules(value: str, nvcc_names: frozenset[str]) -> set[str]:
    rules = set()
    if ROUND_SUFFIX.search(value):
        rules.add("round_suffix")
    if value in nvcc_names:
        rules.add("nvcc_kernel")
    return rules


def scan_source(path: Path, nvcc_names: frozenset[str]) -> set[str]:
    """The rules one Python file breaks."""
    tree = ast.parse(path.read_text(), filename=str(path))
    # Docstrings and other bare string statements are prose, not names the code uses.
    prose = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    rules = set()
    for node in ast.walk(tree):
        for name in _imported_names(node):
            rules |= _import_rules(name)
        if isinstance(node, ast.Attribute) and (_dotted(node) or "").startswith(
            "torch.utils.cpp_extension"
        ):
            rules.add("cpp_extension")
        elif isinstance(node, ast.Name) and node.id == "KernelSpec":
            rules.add("nvcc_kernel")
        elif isinstance(node, ast.ClassDef) and node.name == "KernelSpec":
            rules.add("nvcc_kernel")
        elif (
            isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose
        ):
            rules |= _string_rules(node.value, nvcc_names)
    return rules


def scan_tree() -> set[tuple[str, str]]:
    """Every ``(rule, where)`` violation of the static scan."""
    nvcc_names = nvcc_spec_names()
    found = set()
    for path in sorted(PKG.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.suffix in NATIVE_SUFFIXES:
            found.add(("native_source", _rel(path)))
        elif path.suffix == ".py" and not _is_kernel_source(path):
            found |= {(rule, _rel(path)) for rule in scan_source(path, nvcc_names)}
    return found


def _check_ratchet(found: set[tuple[str, str]], known: set[tuple[str, str]]) -> None:
    def covers(entry: tuple[str, str], hit: tuple[str, str]) -> bool:
        return entry[0] == hit[0] and (
            entry[1] == hit[1] or (entry[1].endswith("/") and hit[1].startswith(entry[1]))
        )

    new = sorted(hit for hit in found if not any(covers(entry, hit) for entry in known))
    stale = sorted(entry for entry in known if not any(covers(entry, hit) for hit in found))
    msg = []
    if new:
        msg.append(
            "release-rule violations not in KNOWN_VIOLATIONS (fix them; do not list new ones):"
        )
        msg += [f"  ({rule!r}, {where!r}),  # {RULES[rule]}" for rule, where in new]
    if stale:
        msg.append(
            "KNOWN_VIOLATIONS entries that no longer match anything (remove them, the ratchet only shrinks):"
        )
        msg += [f"  ({rule!r}, {where!r})," for rule, where in stale]
    assert not msg, "\n".join(msg)


def test_known_violations_name_real_rules():
    assert {rule for rule, _ in KNOWN_VIOLATIONS} <= set(RULES)
    for rule, where in KNOWN_VIOLATIONS:
        if rule != "importer":
            assert not where.startswith("/") and (REPO / where).exists(), (rule, where)


def test_static_release_rules():
    _check_ratchet(scan_tree(), {entry for entry in KNOWN_VIOLATIONS if entry[0] != "importer"})


KERNEL_PKG = PKG / "_kernels"


def _absolute_imports(path: Path) -> list[str]:
    """Every absolute module name a Python file imports (statements and literal ``import_module`` calls)."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        out += [n for n in _imported_names(node) if not n.startswith(".")]
    return out


# The one upward edge of the kernel package today (the route report's reference allowance); a new one fails.
KERNEL_PKG_KNOWN_UPWARD = frozenset(
    {
        (
            "_kernels/_operations.py",
            "nvalchemi_models.models.chi._backends.cute.planning.route_report",
        )
    }
)


def test_kernel_package_is_extractable():
    """``nvalchemi_models.models.chi._kernels`` (the loader, registry and backend contract; the kernel sources under ``<arch>/<op>/`` import only their
    siblings and the DSL) imports from the family only itself and the attention constants it shares with the model
    (``_layers.attention.cutoff`` / ``gate_clamp``): never the optimized execution, the serving code or the model."""
    allowed = (
        "nvalchemi_models.models.chi._kernels",
        "nvalchemi_models.models.chi._layers.attention.cutoff",
        "nvalchemi_models.models.chi._layers.attention.gate_clamp",
    )
    bad, seen = [], set()
    for path in sorted(KERNEL_PKG.rglob("*.py")):
        if _is_kernel_source(path):
            continue
        for name in _absolute_imports(path):
            if not name.startswith("nvalchemi_models.models.chi."):
                continue
            rel = path.relative_to(PKG).as_posix()
            if any(name == p or name.startswith(p + ".") for p in allowed):
                continue
            if any(
                rel == r and (name == m or m.startswith(name + ".") or name.startswith(m))
                for r, m in KERNEL_PKG_KNOWN_UPWARD
            ):
                seen.add(rel)
                continue
            bad.append(f"{_rel(path)}: {name}")
    assert not bad, (
        "nvalchemi_models.models.chi._kernels may import from the family only itself and _layers.attention.cutoff / gate_clamp:\n"
        + "\n".join(bad)
    )
    stale = sorted({r for r, _ in KERNEL_PKG_KNOWN_UPWARD} - seen)
    assert not stale, f"KERNEL_PKG_KNOWN_UPWARD lists an edge that no longer exists: {stale}"


def test_scan_catches_each_rule(tmp_path):
    """The scanner itself: one offending line per rule, and the prose / relative-import forms it must ignore."""
    src = tmp_path / "offender.py"
    src.write_text(
        '"""Docstring prose: import warp, list_attn_fwd_bf16_r7."""\n'
        "import warp as wp\n"
        "from nvalchemiops.warp_dispatch import register_overloads\n"
        "import triton.language as tl\n"
        "from torch.utils.cpp_extension import load\n"
        "from .warp_lattice import LatticeGeom\n"
        "spec = KernelSpec('x', 'y', ())\n"
        "mod = importlib.import_module('warp.context')\n"
        "name = 'list_attn_fwd_bf16_r7'\n"
        "nv = kernel('hg_attn_fwd_bf16')\n"
    )
    assert scan_source(src, frozenset({"hg_attn_fwd_bf16"})) == set(RULES) - {
        "native_source",
        "importer",
    }
    clean = tmp_path / "clean.py"
    clean.write_text(
        '"""Mentions warp_pbc and x_r3 in prose only."""\n'
        "from . import lattice_geom\n"
        "from nvalchemi_models.models.chi._kernels._operations import kernel\n"
        "import torch._inductor.config\n"
        "torch._inductor.config.triton.cudagraphs = False\n"
        "x = 'list_attn_fwd_bf16'\n"
        "'''A bare string statement: list_attn_old_fwd.'''\n"
    )
    assert scan_source(clean, frozenset({"hg_attn_fwd_bf16"})) == set()
