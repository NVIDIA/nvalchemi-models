# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU: two models with different ``attn_cutoff_delta`` in ONE process, called alternately, each give their own fresh-process result.

The taper width reaches the list-attention bundles as a module attribute the model's kernel switches set per call (no process
environment): the forward bundles build the params tail from it on every call, the bf16 window backward (Blackwell) bakes it at
compile time in a module copy keyed on the value. A width leaking from one model into the other (a stale tail, a compiled copy of
the other width) moves the energies by O(1e-3..1). Each model is first run alone in a fresh process (the reference, with its own
run-to-run floor), then both are built here and called A, B, A, B, ..."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[6]
DELTAS = (
    0.5,
    1.5,
)  # A: the shipped width, B: another one (the forward bundles take any width > 0; a width close to 0.5 moves the
# default-class energy by less than its bf16 resolution on this system, so B is far from A)


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


def _water_cluster(n_waters: int = 24, seed: int = 0):
    from tests.models.chi._batches import stack_systems, system_data
    from tests.models.chi._release_fakes import chi_inputs

    g = torch.Generator().manual_seed(seed)
    centres = torch.rand(n_waters, 3, generator=g) * 9.0
    pos = []
    for c in centres:
        pos += [c, c + torch.tensor([0.96, 0.0, 0.0]), c + torch.tensor([-0.24, 0.93, 0.0])]
    z = torch.tensor([8, 1, 1] * n_waters)
    n = len(z)
    data = system_data(
        positions=torch.stack(pos).float(),
        atomic_numbers=z,
        cell=torch.zeros(1, 3, 3),
        pbc=torch.zeros(1, 3, dtype=torch.bool),
        charge=torch.zeros(1, 1),
        spin=torch.ones(1, 1),
        energy=torch.zeros(1, 1),
        forces=torch.zeros(n, 3),
    )
    return chi_inputs(stack_systems([data], device="cuda"))


def _build(delta: float, grad: bool, high_precision: bool):
    """The canonical (torch) random-weight ChiModel (seed 0: the same weights for every width) at ``attn_cutoff_delta = delta``."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(
        n_atoms=72,
        mode="molecule",
        grad_force=grad,
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    cfg = {
        **base_cfg(),
        **v3_cfg(args),
        **SHIPPED_EMBED_DIMS,
        "direct_forces": not grad,
        "heads": heads_spec(grad),
        "attn_cutoff_delta": float(delta),
    }
    torch.manual_seed(0)
    return ChiModel(
        ChiSettings(**cfg).construction,
        serving=ChiServing(high_precision=high_precision),
        device="cuda",
    ).eval()


def _model(delta: float, grad: bool, high_precision: bool):
    """The optimized execution of the model ``_build`` returns."""
    from tests.models.chi._optimized import optimized

    return optimized(_build(delta, grad, high_precision))[0]


def _call(execution, batch) -> tuple[torch.Tensor, torch.Tensor]:
    out = execution(batch)
    return out["energy"].reshape(-1).double().cpu().clone(), out["forces"].double().reshape(
        -1, 3
    ).cpu().clone()


def fresh_main(delta: float, grad: bool, high_precision: bool, out: str) -> None:
    """The reference (run in a fresh process): this model alone, warmed to its replay, then two calls (the run-to-run floor)."""
    execution, batch = _model(delta, grad, high_precision), _water_cluster()
    for _ in range(4):  # eager, capture at the second call, replays
        _call(execution, batch)
    a, b = _call(execution, batch), _call(execution, batch)
    torch.save({"e": a[0], "f": a[1], "e2": b[0], "f2": b[1]}, out)


def _fresh(delta: float, grad: bool, high_precision: bool, tmp_path: Path) -> dict:
    out = tmp_path / f"fresh_{delta}.pt"
    code = (
        f"import sys; sys.path[:0] = [{str(REPO)!r}]\n"
        "from tests.models.chi.backends.cute.runtime.test_two_taper_widths_gpu import fresh_main\n"
        f"fresh_main({delta!r}, {grad!r}, {high_precision!r}, {str(out)!r})\n"
    )
    proc = subprocess.run(  # noqa: S603  fixed argv: this test's own entry
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=1800, cwd=REPO
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return torch.load(out)


# The default class's process floor for forces (eV/A): its gradient forces are reproducible to the class precision, not bitwise (energy
# bitwise); the same bar as test_release_two_runtimes_gpu.F_PROCESS
F_PROCESS = 2e-2


def _tol(ref: dict, key: str) -> float:
    """0 when the fresh run repeats bitwise (then the alternating calls must match bitwise), else 10 x its own floor."""
    floor = (ref[key] - ref[key + "2"]).abs().max().item()
    return 0.0 if floor == 0.0 else 10.0 * floor + 1e-6


def _kernel_backward_takes_any_width() -> bool:
    """The gradient head's list-attention backward with a width other than 0.5: the bf16 line on Blackwell (window kernels,
    one compiled copy per width) and on A100 (runtime tail); the Hopper bf16 and every six_term backward are built for 0.5 only."""
    return torch.cuda.get_device_capability()[0] in (8, 10)


@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize(
    ("grad", "high_precision"),
    [(False, False), (False, True), (True, False)],
    ids=["direct-default", "direct-high_precision", "gradient-default"],
)
@pytest.mark.parametrize(
    "deltas", [DELTAS, DELTAS[::-1]], ids=["narrow-built-last", "wide-built-last"]
)
def test_two_taper_widths_alternate_in_one_process(grad, high_precision, deltas, tmp_path):
    if grad and not _kernel_backward_takes_any_width():
        pytest.skip("the list-attention backward of this GPU is built for the taper width 0.5 only")
    refs = [_fresh(d, grad, high_precision, tmp_path) for d in deltas]
    # the widths matter on this system: the two models (same weights) differ by far more than either one's floor
    gap = (refs[0]["e"] - refs[1]["e"]).abs().max().item()
    assert gap > 100 * max(_tol(r, "e") for r in refs) + 1e-9, (
        f"the taper width does not move the energy ({gap})"
    )

    from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode

    models = [
        _model(d, grad, high_precision) for d in deltas
    ]  # B is built last: the process width is B's now
    batch = _water_cluster()
    for _ in range(4):  # warm both (eager, capture, replays), interleaved from the first call
        for m in models:
            _call(m, batch)
    for step in range(6):  # A, B, A, B, ...
        i = step % 2
        e, f = _call(models[i], batch)
        r = refs[i]
        de, df = (e - r["e"]).abs().max().item(), (f - r["f"]).abs().max().item()
        assert de <= _tol(r, "e"), (
            f"model {i} (delta {deltas[i]}) step {step}: energy off its fresh run by {de}"
        )
        # forces: the default-class gradient forces are not reproducible call to call (energy bitwise, forces up to ~1e-2 eV/A on this
        # cluster from one replay to the next, alone in a process): two fresh calls can agree by chance, so their spread is no bar.
        # The default class gets its process floor (F_PROCESS, the same bar as the two-runtimes test); the others keep 10 x their floor
        f_bar = max(_tol(r, "f"), F_PROCESS) if grad and not high_precision else _tol(r, "f")
        assert df <= f_bar, (
            f"model {i} (delta {deltas[i]}) step {step}: forces off its fresh run by {df} (bar {f_bar:.3g})"
        )
    assert (
        cutoff_mode.attn_cutoff_delta() == deltas[-1]
    )  # each call restored the process width after itself


@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize(
    ("grad", "high_precision"),
    [(False, False), (False, True), (True, False)],
    ids=["direct-default", "direct-high_precision", "gradient-default"],
)
@pytest.mark.parametrize(
    "deltas", [DELTAS, DELTAS[::-1]], ids=["narrow-built-last", "wide-built-last"]
)
def test_two_taper_widths_keep_their_own_canonical_energy(grad, high_precision, deltas):
    """Building a second model (another taper width) in the process must not change the first model's canonical (torch) result.

    Each model's canonical energy is computed alone first (the first model before the second exists), then the two are called
    alternately; every call must reproduce that model's alone value bitwise (the canonical energy repeats exactly call to call),
    and the two widths must give different energies. Energy only; the optimized execution is checked by the test above."""
    batch = _water_cluster()
    with torch.no_grad():
        first = _build(deltas[0], grad, high_precision)
        alone = [_canonical_energy(first, batch)]
        models = [
            first,
            _build(deltas[1], grad, high_precision),
        ]  # the second build sets the process width
        alone.append(_canonical_energy(models[1], batch))
        assert not torch.equal(alone[0], alone[1]), (
            "the taper width does not move the canonical energy"
        )
        for step in range(6):  # A, B, A, B, ...
            i = step % 2
            e = _canonical_energy(models[i], batch)
            assert torch.equal(e, alone[i]), (
                f"model {i} (delta {deltas[i]}) step {step}: canonical energy moved by "
                f"{(e - alone[i]).abs().max().item()} after the other model was built"
            )


def _canonical_energy(model, batch) -> torch.Tensor:
    """The model's plain (canonical torch) call, energy only."""
    return model(batch)["energy"].reshape(-1).double().cpu().clone()
