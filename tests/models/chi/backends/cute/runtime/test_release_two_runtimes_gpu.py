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

"""Two release runtimes in ONE process, built with different kernel switches (the two precision classes)."""

from __future__ import annotations

import time

import pytest
import torch


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))


_STATE: dict = {}


def _network():
    """A random-weight gradient model at the shipped embedding dims and a release width; every build carries the first build's
    weights (the two runtimes differ by their precision class only)."""
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(
        n_atoms=N_ATOMS,
        mode="molecule",
        grad_force=True,
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    cfg = {**base_cfg(), **v3_cfg(args), **SHIPPED_EMBED_DIMS, "direct_forces": False, "heads": heads_spec(True)}  # fmt: skip
    model = ChiForAtomisticsBase(ChiSettings(**cfg))
    if "state" not in _STATE:
        _STATE["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(_STATE["state"], strict=True)
    return model.to("cuda").eval()


def _runtime(cls: str):
    from nvalchemi_models.models.chi._backends.cute import load_release

    return load_release(model=_network(), high_precision=cls == "high_precision", device="cuda")


def _molecule(rt):
    from tests.models.chi._systems import (
        builder_args,
        make_system,
        pack_systems,
    )

    names = list(rt.facts.dataset_names)
    name = next((n for n in names if n.startswith("omol")), names[0])
    args = builder_args(n_atoms=N_ATOMS, mode="molecule", seed=3, dataset_name=name, dataset_id=names.index(name), structure="sc", jitter=0.05)  # fmt: skip
    return pack_systems(make_system(args, rt.device), args.n_padded, dataset_name=name).to(
        rt.device
    )


def _out(res):
    return (
        res.energy.detach().double().cpu().clone(),
        res.forces.detach().double().cpu().clone(),
    )  # outputs may alias: clone


def _de_df(a, b) -> tuple[float, float]:
    return float((a[0] - b[0]).abs().max()), float((a[1] - b[1]).abs().max())


# The floor's own ceiling: forces eV/A,
# energy eV per atom, the high-precision precision bars (5e-5 eV/A, 5e-6 eV/atom). The default class has no ceiling: its energy must be
# bitwise call to call instead, which a switch leak cannot pass.
CEILING = {"high_precision": {"f": 5e-5, "e_atom": 5e-6}}
# Energy (both classes): bitwise up to fp64 summation order.
# A switch / linear leak moves it by ~1e-3 eV (~1e-7 relative, the package gate's r2SCAN cells), five orders above this bound.
E_REL = 1e-12
N_ATOMS = 64
# Default-class forces are reproducible to the class precision, not bitwise: the same call lands on a different (internally
# repeatable) force state from one process to the next, and building a second runtime can move the first one the same way.
# Measured on B300 (this test, 10 fresh processes each, energy bitwise in every run): A's forces moved after B by up to
# 1.84e-3 eV/A (torch path) / 7.18e-3 eV/A (release path) here and 6.5e-4 / 7.0e-3 eV/A on the reference package; two processes
# of the same tree differ by up to 2.1e-3 eV/A on the released checkpoints' small-molecule cells. The bar is that floor with
# margin; a leak still shows in the energy, which stays bitwise.
F_PROCESS = 2e-2


WARMUP, ALONE = (
    2,
    7,
)  # call 1 eager, call 2 starts the runtime's own graph capture; then 6 floor draws (the auto-cell rule's repeats)


@pytest.mark.parametrize("cls", ["default", "high_precision"])
def test_two_runtimes_with_different_switches_interleave_within_the_same_tree_floor(
    cls, record_property
):
    from nvalchemi_models.models.chi._backends.cute import switches

    rt_a = _runtime(cls)
    batch = _molecule(rt_a)
    calls = {"release": rt_a.predict, "torch": rt_a.predict_torch}
    alone, floor = {}, {}  # floor[path] = (dE, dF): A-alone spread after the warm-up
    e_tol = {
        "release": 0.0,
        "torch": 0.0,
    }  # the energy's fp64 summation-order allowance (both classes)
    per_call = {}
    for path, fn in calls.items():
        every = [_out(fn(batch)) for _ in range(WARMUP + ALONE)]
        per_call[path] = [
            _de_df(d, every[0]) for d in every
        ]  # each call vs call 1 (the observation: are calls 3+ stable?)
        record_property(
            f"alone_{path}", {"cls": cls, "per_call_dE_dF_vs_call1": per_call[path]}
        )  # kept on a failing assert too
        draws = every[WARMUP:]
        alone[path] = draws[0]
        floor[path] = tuple(max(_de_df(d, draws[0])[i] for d in draws[1:]) for i in (0, 1))
        # every class: the energy's fp64 summation order
        e_tol[path] = E_REL * float(draws[0][0].abs().max())
        if cls == "default":
            assert floor[path][0] <= e_tol[path], (
                f"A alone on {path}: the default-class energy moved by {floor[path][0]:.3g} eV between identical calls after the warm-up, "
                f"above fp64 summation order ({E_REL:g} |E| = {e_tol[path]:.3g} eV); the interleave bar needs a bitwise energy"
            )
        else:
            cap = CEILING[cls]
            assert floor[path][1] <= cap["f"] and floor[path][0] <= cap["e_atom"] * N_ATOMS, (
                f"A alone on {path}: call-to-call spread dE {floor[path][0]:.3g} eV / dF {floor[path][1]:.3g} eV/A after the warm-up is above "
                f"the class ceiling ({cap['e_atom'] * N_ATOMS:.3g} eV, {cap['f']:.3g} eV/A): the route itself is broken, the interleave bar "
                "would be vacuous"
            )
    rt_b = _runtime("default" if cls == "high_precision" else "high_precision")
    snap_a, snap_b = switches.bound(rt_a.model.config), switches.bound(rt_b.model.config)
    assert switches.diff(snap_a, snap_b), (
        "the two runtimes must differ in a switch for the test to mean anything"
    )
    batch_b = _molecule(rt_b)
    worst = {"release": (0.0, 0.0), "torch": (0.0, 0.0)}
    for who in ("A", "B", "A", "B", "A"):
        rt, b = (rt_a, batch) if who == "A" else (rt_b, batch_b)
        outs = {"release": _out(rt.predict(b)), "torch": _out(rt.predict_torch(b))}
        if who == "A":
            for path, o in outs.items():
                d = _de_df(o, alone[path])
                worst[path] = (max(worst[path][0], d[0]), max(worst[path][1], d[1]))
    for path in calls:
        for i, what in ((0, "energy (eV)"), (1, "forces (eV/A)")):
            bar = max(
                2.0 * floor[path][i],
                e_tol[path] if i == 0 else (F_PROCESS if cls == "default" else 0.0),
            )
            assert worst[path][i] <= bar, (
                f"A's {path} {what} moved by {worst[path][i]:.3g} after B was built / called; A's own same-tree floor is "
                f"{floor[path][i]:.3g} (bar = {bar:.3g}{', bitwise' if bar == 0 else ''})"
            )
    assert switches.diff(snap_b) == {}, (
        "the process must be back on the last model built (B) after the calls"
    )
    # the scope's host cost per call vs the bare compare (no torch op either way; the zops / wrapper-op pins cover the op count)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        with switches.use(snap_a):
            pass
    t_use = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for _ in range(n):
        switches.diff(snap_a)
    t_cmp = (time.perf_counter() - t0) / n
    record_property(
        "interleave",
        {"cls": cls, "worst": worst, "floor": floor, "per_call_dE_dF_vs_call1": per_call},
    )
    record_property("switch_scope_cost", {"cls": cls, "use_us": round(t_use * 1e6, 2), "compare_us": round(t_cmp * 1e6, 2),
                                          "diff_a_b": {k: list(v) for k, v in switches.diff(snap_a, snap_b).items()}})  # fmt: skip
