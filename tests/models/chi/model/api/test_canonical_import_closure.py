# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The canonical execution's import closure: with every optimized package BLOCKED (a ``sys.meta_path`` finder at the front that raises
``ModuleNotFoundError`` for ``chi._cute``, ``chi._backends``, ``chi._kernels``, ``cutlass`` and ``cuda.bindings``), a fresh process builds a
tiny Chi model, calls it, runs ``make_predictor``, saves and restores it, serves a preset, and gets the typed refusal from
``prepare_execution(mode="optimized")``; no blocked module is imported. The same script without the blocker (the packages present where
installed) must give BITWISE the same outputs: the canonical run does not depend on the optimized packages being installed."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

# tests/models/chi/model/<this file> -> the repository root
REPO = Path(__file__).resolve().parents[5]

BLOCKED = (
    "nvalchemi_models.models.chi._backends",
    "nvalchemi_models.models.chi._kernels",
    "cutlass",
    "cuda.bindings",
)

_SCRIPT = textwrap.dedent(
    r'''
    import importlib.abc
    import sys

    BLOCKED = {blocked!r}
    BLOCK = {block!r}
    DEVICE = {device!r}
    OUT = {out!r}
    TMP = {tmp!r}


    def _blocked(name):
        return any(name == p or name.startswith(p + ".") for p in BLOCKED) or name.startswith("cutlass")


    class _Blocker(importlib.abc.MetaPathFinder):
        """Raise (never return None): no later finder may supply a blocked module; ``exc.name`` is what the absent-package checks read."""

        def find_spec(self, fullname, path=None, target=None):
            if _blocked(fullname):
                raise ModuleNotFoundError(f"No module named {{fullname!r}} (blocked)", name=fullname)
            return None


    if BLOCK:
        sys.meta_path.insert(0, _Blocker())

    import torch

    if DEVICE == "cuda":
        # the plain torch backward accumulates with CUDA atomics when no kernel package serves the gathers: the order (not the
        # value) varies call to call; deterministic algorithms make "the same outputs, bit for bit" a property of the code, not the
        # scheduler, in both the blocked and the present run
        torch.use_deterministic_algorithms(True, warn_only=True)

    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from nvalchemi_models.models.chi.model import ChiModel
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.potentials import PotentialRequest
    from tests.models.chi._batches import stack_systems
    from tests.models.chi._systems import builder_args, make_system
    from tests.models.chi._v3_builders import base_cfg, heads_spec, v3_cfg


    def settings(grad):
        # a tiny v3 list model (one layer, 8 heads); no_morton: the Morton sort is a kernel-package helper
        args = builder_args(n_atoms=12, hidden=64, intermediate=128, layers=1, num_heads=8, grad_force=grad)
        cfg = {{**base_cfg(), **v3_cfg(args), "direct_forces": not grad, "heads": heads_spec(grad)}}
        # 12 A groups (the tests' caps): a 9-atom crystal stays well inside the 1024-image list capacity
        cfg.update(embed_cutoff_caps=[6.0, 12.0], head_cutoff_caps=[6.0, 12.0], head_group_cutoff_init=[5.0, 11.0])
        return ChiSettings(**cfg)


    def inputs(device):
        systems = [
            make_system(builder_args(n_atoms=12, mode="molecule", seed=1, no_morton=True), "cpu"),
            make_system(builder_args(n_atoms=9, mode="crystal", seed=2, no_morton=True), "cpu"),
        ]
        b = stack_systems(systems)
        n = int(b["batch_ptr"].numel()) - 1
        out = {{
            "atomic_numbers": b["atomic_numbers"].to(torch.int32),
            "positions": b["positions"].to(torch.float32),
            "batch_idx": b["batch_idx"].to(torch.int32),
            "batch_ptr": b["batch_ptr"].to(torch.int32),
            "cell": b["cell"].reshape(n, 3, 3).to(torch.float32),
            "pbc": b["pbc"].reshape(n, 3).to(torch.bool),
        }}
        return {{k: v.to(device) for k, v in out.items()}}


    def build(construction, seed):
        torch.manual_seed(seed)  # the weights are drawn on the CPU (the same draw on every device), then moved
        return ChiModel(construction, serving=ChiServing(high_precision=True), device="cpu").eval().to(DEVICE)


    results = {{}}
    inp = inputs(DEVICE)
    for grad in (False, True):
        tag = "gradient" if grad else "direct"
        model = build(settings(grad).construction, seed=11)
        out = model(inp)
        assert torch.isfinite(out["energy"]).all() and torch.isfinite(out["forces"]).all(), tag
        assert out["energy"].dtype == torch.float64 and out["forces"].shape == inp["positions"].shape, tag
        pred = model.make_predictor(inp, PotentialRequest(("energy", "forces")))
        got = pred(inp)
        assert torch.equal(got["energy"], out["energy"]) and torch.equal(got["forces"], out["forces"]), tag
        path = f"{{TMP}}/chi_{{tag}}.safetensors"
        model.save_checkpoint(path)
        back = ChiModel.from_checkpoint(path, device=DEVICE)
        again = back(inp)
        assert torch.equal(again["energy"], out["energy"]) and torch.equal(again["forces"], out["forces"]), tag
        try:
            prepare_execution(model, mode="optimized")
        except (ValueError, RuntimeError) as exc:
            want = ValueError if torch.device(DEVICE).type != "cuda" else RuntimeError
            if BLOCK:  # the package present may serve (or refuse) the device: only the blocked run's type is the contract
                assert type(exc) is want, (tag, type(exc), exc)
        else:
            assert not BLOCK, "prepare_execution(mode='optimized') served with the optimized packages blocked"
        results[f"{{tag}}.energy"] = out["energy"].cpu()
        results[f"{{tag}}.forces"] = out["forces"].cpu()

    # presets: a molecule preset of the direct model, selected by name, saved and restored with the selection
    presets = {{
        "mol": {{"slot": "energy", "datasets": ["test_ds"], "domain": "molecule", "charge_spin": False, "variant": None,
                 "embedding_group": None, "dispersion": "none", "theory": "pbe"}},
    }}
    model = build(settings(False).replace(presets=presets).construction, seed=11)
    model.select_preset("mol")
    mol = {{k: v for k, v in inputs(DEVICE).items()}}
    ptr = mol["batch_ptr"]
    n0 = int(ptr[1])
    mol = {{
        "atomic_numbers": mol["atomic_numbers"][:n0], "positions": mol["positions"][:n0],
        "batch_idx": mol["batch_idx"][:n0], "batch_ptr": ptr[:2].clone(), "cell": mol["cell"][:1], "pbc": mol["pbc"][:1],
    }}
    out = model(mol)
    assert torch.isfinite(out["energy"]).all()
    path = f"{{TMP}}/chi_preset.safetensors"
    model.save_checkpoint(path)
    back = ChiModel.from_checkpoint(path, device=DEVICE)
    assert back.served_preset == "mol"
    assert torch.equal(back(mol)["energy"], out["energy"])
    results["preset.energy"] = out["energy"].cpu()
    results["preset.forces"] = out["forces"].cpu()

    torch.save(results, OUT)
    leaked = sorted(m for m in sys.modules if _blocked(m))
    if BLOCK:
        assert not leaked, leaked
    print("CLOSURE_OK", "blocked" if BLOCK else "present", DEVICE, len(results))
    '''
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _run(tmp_path: Path, device: str, block: bool) -> dict[str, torch.Tensor]:
    tag = "blocked" if block else "present"
    out = tmp_path / f"{tag}.pt"
    work = tmp_path / tag
    work.mkdir()
    script = _SCRIPT.format(
        blocked=BLOCKED, block=block, device=device, out=str(out), tmp=str(work)
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.setdefault(
        "CUBLAS_WORKSPACE_CONFIG", ":4096:8"
    )  # cuBLAS's condition for deterministic GEMMs
    proc = subprocess.run(  # noqa: S603  (this interpreter, a script built here)
        [sys.executable, "-c", script],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert proc.returncode == 0 and f"CLOSURE_OK {tag} {device}" in proc.stdout, (
        f"{tag} run failed (rc {proc.returncode})\nstdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-8000:]}"
    )
    return torch.load(out)


@pytest.mark.parametrize("device", DEVICES)
def test_canonical_execution_runs_with_the_optimized_packages_blocked(tmp_path, device):
    """Blocked: every canonical entry point runs and imports nothing optimized; present: the same outputs, bit for bit."""
    blocked = _run(tmp_path, device, block=True)
    present = _run(tmp_path, device, block=False)
    assert sorted(blocked) == sorted(present)
    diff = [k for k in blocked if not torch.equal(blocked[k], present[k])]
    assert not diff, (
        f"the canonical outputs depend on the optimized packages being installed: {diff}"
    )
