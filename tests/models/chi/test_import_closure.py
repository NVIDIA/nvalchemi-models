# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The import closure of the model and its canonical (torch) execution: nothing in it needs the optimized packages.

* Static: no module of the family outside ``_backends`` / ``_kernels`` imports ``_backends``, ``_kernels``, ``cutlass``,
  ``cuda.bindings`` or the CuTe DSL, at module level or inside a function, except ``model.py``'s one optional optimized entry, which
  must sit inside a function, in a ``try`` that catches ``ModuleNotFoundError``.
* Dynamic, in a fresh CPU process: with those packages blocked by a ``sys.meta_path`` finder that raises ``ModuleNotFoundError``,
  a tiny model (direct heads; gradient heads with stress) runs a forward, a save / load round trip and ``select_preset``, and
  ``prepare_execution(model, mode="optimized")`` raises ``ValueError`` (the typed refusal off CUDA); no blocked module is imported.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

# tests/models/chi/<this file> -> the repository root
REPO = Path(__file__).resolve().parents[3]
FAMILY = REPO / "nvalchemi_models" / "models" / "chi"
PKG = "nvalchemi_models.models.chi"

BLOCKED = (
    f"{PKG}._backends",
    f"{PKG}._kernels",
    f"{PKG}._cute",
    "cutlass",
    "cuda.bindings",
    "nvidia_cutlass_dsl",
)
OPTIONAL_PACKAGES = ("_backends", "_kernels", "_cute")
OPTIONAL_ENTRY = ("model.py", f"{PKG}._backends.cute.activation")


def _blocked(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in BLOCKED)


def _model_files() -> list[Path]:
    out = []
    for p in sorted(FAMILY.rglob("*.py")):
        rel = p.relative_to(FAMILY).parts
        if rel[0] in OPTIONAL_PACKAGES or "__pycache__" in rel:
            continue
        out.append(p)
    return out


def _imports(path: Path):
    """(node, dotted names, enclosing function or None, enclosing try nodes) of every import in ``path``."""
    tree = ast.parse(path.read_text())
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    pkg = (
        path.relative_to(REPO).with_suffix("").parts[:-1]
        if path.name != "__init__.py"
        else path.relative_to(REPO).parts[:-1]
    )
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                base = ".".join([*pkg[: len(pkg) - n.level + 1], *([base] if base else [])])
            names = [base, *(f"{base}.{a.name}" for a in n.names)]
        elif (
            isinstance(n, ast.Call)
            and isinstance(n.func, (ast.Attribute, ast.Name))
            and (n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id)
            in ("import_module", "__import__", "find_spec")
            and n.args
            and isinstance(n.args[0], ast.Constant)
        ):
            names = [str(n.args[0].value)]
        else:
            continue
        chain, p = [], n
        while p in parents:
            p = parents[p]
            chain.append(p)
        fn = next(
            (c for c in chain if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))), None
        )
        tries = [
            c for c in chain if isinstance(c, ast.Try) and any(n in ast.walk(b) for b in c.body)
        ]
        yield n, names, fn, tries


def test_model_imports_no_optimized_package():
    files = _model_files()
    assert (FAMILY / "model.py") in files and len(files) > 20, (
        "the scan found no model files: the layout changed"
    )
    bad, entries = [], []
    for path in files:
        for node, names, fn, tries in _imports(path):
            hit = [m for m in names if _blocked(m)]
            if not hit:
                continue
            rel = path.relative_to(REPO).as_posix()
            catches = any(
                h.type is not None and "ModuleNotFoundError" in ast.unparse(h.type)
                for t in tries
                for h in t.handlers
            )
            if (
                path == FAMILY / OPTIONAL_ENTRY[0]
                and any(m.startswith(OPTIONAL_ENTRY[1]) for m in hit)
                and fn is not None
                and catches
            ):
                entries.append(f"{rel}:{node.lineno}")
                continue
            bad.append(f"{rel}:{node.lineno}: {'in ' + fn.name if fn else 'module level'}: {hit}")
    assert not bad, "the model imports an optimized package:\n" + "\n".join(bad)
    assert len(entries) == 1, (
        f"model.py must hold exactly one guarded optional entry, found {entries}"
    )


_SCRIPT = textwrap.dedent(
    r'''
    import importlib.abc
    import sys

    BLOCKED = {blocked!r}
    TMP = {tmp!r}


    def _blocked(name):
        return any(name == p or name.startswith(p + ".") for p in BLOCKED)


    class _Blocker(importlib.abc.MetaPathFinder):
        """Raise (never return None): no later finder may supply a blocked module; ``exc.name`` is what the absent-package checks read."""

        def find_spec(self, fullname, path=None, target=None):
            if _blocked(fullname):
                raise ModuleNotFoundError(f"No module named {{fullname!r}} (blocked)", name=fullname)
            return None


    PRELOADED = {{m for m in sys.modules if _blocked(m)}}  # loaded by the interpreter's own startup (site hooks), before anything here ran
    sys.meta_path.insert(0, _Blocker())

    import torch

    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from nvalchemi_models.models.chi.model import ChiModel
    from tests.models.chi._batches import stack_systems
    from tests.models.chi._systems import builder_args, make_system
    from tests.models.chi._v3_builders import base_cfg, heads_spec, v3_cfg

    PRESETS = {{
        "mol": {{"slot": "energy", "datasets": ["test_ds"], "domain": "molecule", "charge_spin": False, "variant": None,
                 "embedding_group": None, "dispersion": "none", "theory": "pbe"}},
    }}


    def settings(grad):
        args = builder_args(n_atoms=8, hidden=64, intermediate=128, layers=1, num_heads=8, grad_force=grad)
        heads = heads_spec(grad)
        if grad:
            for slot in heads["ef_stack"]["slots"]:
                slot["stress_task"] = "stress"
        cfg = {{**base_cfg(), **v3_cfg(args), "direct_forces": not grad, "heads": heads}}
        cfg.update(embed_cutoff_caps=[6.0, 12.0], head_cutoff_caps=[6.0, 12.0], head_group_cutoff_init=[5.0, 11.0])
        return ChiSettings(**cfg)


    def inputs():
        systems = [
            make_system(builder_args(n_atoms=8, mode="molecule", seed=1, no_morton=True), "cpu"),
            make_system(builder_args(n_atoms=6, mode="crystal", seed=2, no_morton=True), "cpu"),
        ]
        b = stack_systems(systems)
        n = int(b["batch_ptr"].numel()) - 1
        return {{
            "atomic_numbers": b["atomic_numbers"].to(torch.int32),
            "positions": b["positions"].to(torch.float32),
            "batch_idx": b["batch_idx"].to(torch.int32),
            "batch_ptr": b["batch_ptr"].to(torch.int32),
            "cell": b["cell"].reshape(n, 3, 3).to(torch.float32),
            "pbc": b["pbc"].reshape(n, 3).to(torch.bool),
        }}


    inp = inputs()
    for grad in (False, True):
        tag = "gradient" if grad else "direct"
        torch.manual_seed(11)
        model = ChiModel(settings(grad).replace(presets=PRESETS).construction, serving=ChiServing(high_precision=True), device="cpu")
        model = model.eval()
        model.select_preset("mol")
        assert model.served_preset == "mol", tag
        out = model(inp)
        assert torch.isfinite(out["energy"]).all() and torch.isfinite(out["forces"]).all(), tag
        assert out["forces"].shape == inp["positions"].shape, tag
        if grad:
            # the crystal (system 1) has a stress; the molecule's row is the convention's fill value
            if "stress" in out:
                assert out["stress"].shape[0] == 2 and torch.isfinite(out["stress"][1]).all(), (tag, sorted(out))
        path = f"{{TMP}}/chi_{{tag}}.safetensors"
        model.save_checkpoint(path)
        back = ChiModel.from_checkpoint(path, device="cpu")
        back.select_preset("mol")
        again = back(inp)
        assert torch.equal(again["energy"], out["energy"]) and torch.equal(again["forces"], out["forces"]), tag
        try:
            prepare_execution(model, mode="optimized")
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{tag}}: prepare_execution(mode='optimized') served on CPU with the optimized packages blocked")

    leaked = sorted(m for m in sys.modules if _blocked(m) and m not in PRELOADED)
    assert not leaked, leaked
    print("IMPORT_CLOSURE_OK")
    '''
)


def test_canonical_entry_points_run_with_the_optimized_packages_blocked(tmp_path):
    script = _SCRIPT.format(blocked=BLOCKED, tmp=str(tmp_path))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["CUDA_VISIBLE_DEVICES"] = ""  # the CPU contract (ValueError) whatever the machine has
    proc = subprocess.run(  # noqa: S603  (this interpreter, a script built here)
        [sys.executable, "-c", script],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0 and "IMPORT_CLOSURE_OK" in proc.stdout, (
        f"rc {proc.returncode}\nstdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-8000:]}"
    )
