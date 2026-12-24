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

"""Each optimized runtime computes the numerics of ITS precision class, whichever class was built first in the process.

The kernel switches are process-global and the optimized load binds them per model. A runtime that binds another model's (or a stale)
list-attention line still runs and still returns finite numbers, so only a numerics check against each class's canonical result shows it.
Per system (a 64-atom molecule on the dense head group, a 108-atom periodic fcc crystal on the plain lattice route) and per build order:

* the bound switch snapshot of each runtime names its class's list-attention line (``six_term`` for high precision, ``bf16`` for default);
* the canonical result is the class-rounded one (``canonical_weights="class"``: the decoder weights as the optimized bf16 layer pack holds them);
* the high-precision runtime's optimized execution matches the canonical high-precision result (``OptimizedRuntime.predict_torch``, canonical execution of that
  runtime) within the high-precision bar, alone and again after the other class's runtime was built and called (interleaved);
* the default runtime's optimized execution is OUTSIDE that bar against the canonical high-precision result by at least :data:`DISCRIMINATES`x
  (the case discriminates: a default runtime that silently ran the high-precision line, or the reverse, fails one of the two checks), and
  after the interleave it still reproduces its own first result within the default class's same-tree floor.

The high-precision bar is the class's precision bar shared with ``test_release_two_runtimes_gpu`` (``CEILING``): 5e-6 eV / atom on the
energy and 5e-5 on the forces, applied here in the kernels' normalised form (the max force error over ``max(1, max |F_ref|)`` eV / A,
as the release embedding / layer bars are stated). The default floor is that file's ``E_REL`` (energy bitwise up to fp64 summation
order) (forces: :data:`F_PROCESS_NORM`, measured here).

Discrimination: the case is NOT scaled (no weight amplification). The default line rounds the attention and GEMM operands to bf16 (unit
roundoff 2^-8), five orders above the fp32-class operands of the high-precision line, and the random-weight gradient model at a release
width does not cancel that error on either system; the discrimination assertion fails with the measured ratio if that ever stops
holding, and the case must then be scaled until it discriminates.
"""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.backends.cute.runtime.test_release_two_runtimes_gpu import (
    CEILING,
    E_REL,
    WARMUP,
)


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))

# The default class's gradient forces are not reproducible replay to replay (atomic accumulation order in the double-backward kernels): measured
# on this model, the max |dF| of a repeat call against the first is 6.7e-4 (molecule) and 6.4e-4 (crystal) of max(1, max |F|); the energy is
# bitwise. The process floor is stated in that normalised form (3x the measured spread, half the default class's own 4e-3..6e-3 distance from
# the canonical result), not as an absolute eV/A.
F_PROCESS_NORM = 2e-3
HP = CEILING["high_precision"]  # {"f": 5e-5 (normalised), "e_atom": 5e-6 eV / atom}
DISCRIMINATES = (
    2.0  # the default result must sit at least this factor outside the high-precision bar
)
LINE = {"high_precision": "six_term", "default": "bf16"}  # the list-attention line each class binds
# system -> (atoms, builder mode, structure, elements): the molecule runs the dense head group, the crystal the plain periodic lattice route
SYSTEMS = {
    "molecule": (64, "molecule", "random", None),
    "crystal": (108, "crystal", "fcc", "13,14,26,29"),
}
_STATE: dict = {}


def _args(system: str, **kw):
    from tests.models.chi._systems import builder_args

    n, mode, structure, elements = SYSTEMS[system]
    return builder_args(n_atoms=n, mode=mode, structure=structure, elements=elements, **kw)


def _network(system: str):
    """A random-weight gradient model at the shipped embedding dims and a release width (768 / 3072, 2 layers, 8 heads); every build of a
    system's model carries the first build's weights, so the two runtimes differ by their precision class only. The molecule's model keeps
    the dense head group on, the crystal's masks it off for its periodic dataset (the production layout)."""
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = _args(system, grad_force=True, hidden=768, intermediate=3072, layers=2, num_heads=8)
    cfg = {**base_cfg(), **v3_cfg(args), **SHIPPED_EMBED_DIMS, "direct_forces": False, "heads": heads_spec(True)}  # fmt: skip
    model = ChiForAtomisticsBase(ChiSettings(**cfg))
    if system not in _STATE:
        _STATE[system] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(_STATE[system], strict=True)
    return model.to("cuda").eval()


def _runtime(system: str, cls: str, canonical_weights: str = "class"):
    from nvalchemi_models.models.chi._backends.cute import load_release

    # canonical_weights="class" (the default, passed explicitly here): the canonical run (predict_torch) computes the function the optimized pack
    # computes, the decoder weights rounded to bf16 (the optimized layer pack is bf16 in BOTH classes). With "stored" the random model keeps its
    # fp32 weights and the canonical result is a different function: that alone puts the high-precision runtime 5e-3 (relative force rms) off,
    # 1000x the bar (pinned by test_stored_canonical_weights_differ_...); the shipped checkpoints, whose layer weights are bf16 values, do not show it.
    return load_release(
        model=_network(system),
        high_precision=cls == "high_precision",
        device="cuda",
        canonical_weights=canonical_weights,
    )


def _batch(rt, system: str):
    from tests.models.chi._systems import make_system, pack_systems

    names = list(rt.facts.dataset_names)
    name = next((n for n in names if n.startswith("omol")), names[0])
    args = _args(system, seed=3, dataset_name=name, dataset_id=names.index(name), jitter=0.05)
    return pack_systems(make_system(args, rt.device), args.n_padded, dataset_name=name).to(
        rt.device
    )


def _out(res):
    return (
        res.energy.detach().double().cpu().clone(),
        res.forces.detach().double().cpu().clone(),
    )  # outputs may alias: clone


def _release(rt, batch):
    res = rt.predict(batch)
    assert res.path == "release", (
        f"the optimized runtime must serve the call on optimized execution, ran {res.path!r}"
    )
    return _out(res)


def _gap(got, ref, n: int) -> dict:
    """Energy error per atom (eV / atom) and the max force error normalised as the class bar is (over ``max(1, max |F_ref|)``), each also as a
    fraction of the high-precision bar (``ratio``: > 1 is outside it)."""
    de = float((got[0] - ref[0]).abs().max()) / n
    df = float((got[1] - ref[1]).abs().max()) / max(1.0, float(ref[1].abs().max()))
    return {"e_atom": de, "f_norm": df, "ratio": max(de / HP["e_atom"], df / HP["f"])}


def _check_hp(got, canon_hp, n: int, when: str) -> None:
    g = _gap(got, canon_hp, n)
    assert g["e_atom"] <= HP["e_atom"] and g["f_norm"] <= HP["f"], (
        f"{when}: the high-precision runtime is {g['e_atom']:.3g} eV/atom / {g['f_norm']:.3g} (normalised force) off the canonical "
        f"high-precision result, above the class bar ({HP['e_atom']:g} eV/atom, {HP['f']:g}): it does not compute its class"
    )


def _check_default(got, canon_hp, n: int, when: str) -> None:
    g = _gap(got, canon_hp, n)
    assert g["ratio"] >= DISCRIMINATES, (
        f"{when}: the default runtime is only {g['ratio']:.3g}x the high-precision bar away from the canonical high-precision result "
        f"({g['e_atom']:.3g} eV/atom, {g['f_norm']:.3g} normalised force; need >= {DISCRIMINATES:g}x): either it ran the high-precision "
        "line or this case no longer discriminates the classes (then scale the case until it does)"
    )


@pytest.mark.parametrize("system", list(SYSTEMS))
@pytest.mark.parametrize("first", ["high_precision", "default"], ids=["hp_first", "default_first"])
def test_each_optimized_runtime_computes_the_numerics_of_its_own_class(
    system, first, record_property
):
    from nvalchemi_models.models.chi._backends.cute import switches

    second = "default" if first == "high_precision" else "high_precision"
    n = SYSTEMS[system][0]
    rts, batches, canon, alone = {}, {}, {}, {}
    for cls in (first, second):
        rt = _runtime(system, cls)
        snap = switches.bound(rt.model.config)
        assert snap is not None, f"{cls}: the optimized load bound no switch snapshot"
        assert snap["kernel_precision"] == LINE[cls], (
            f"{cls} runtime (built {'first' if cls == first else 'second'}) bound the {snap['kernel_precision']!r} list-attention line, "
            f"its class's is {LINE[cls]!r}"
        )
        rts[cls], batches[cls] = rt, _batch(rt, system)
        canon[cls] = _out(rt.predict_torch(batches[cls]))
        for _ in range(
            WARMUP
        ):  # call 1 eager, call 2 starts the runtime's graph capture: the floor is read after them
            _release(rt, batches[cls])
        alone[cls] = _release(rt, batches[cls])
    record_property(
        "alone",
        {
            "system": system,
            "first": first,
            "hp_vs_canon_hp": _gap(alone["high_precision"], canon["high_precision"], n),
            "default_vs_canon_hp": _gap(alone["default"], canon["high_precision"], n),
            "default_vs_canon_default": _gap(alone["default"], canon["default"], n),
            "canon_default_vs_canon_hp": _gap(canon["default"], canon["high_precision"], n),
        },
    )  # kept on a failing assert too
    # each runtime alone (the first one before the second existed, the second right after its build)
    _check_hp(alone["high_precision"], canon["high_precision"], n, f"{system} alone")
    _check_default(alone["default"], canon["high_precision"], n, f"{system} alone")
    # interleaved: both runtimes alive, called in turn, each call checked against its own class
    worst = {"high_precision": 0.0, "default": (0.0, 0.0)}
    for i, cls in enumerate(("high_precision", "default") * 2):
        got = _release(rts[cls], batches[cls])
        when = f"{system} interleaved call {i} ({first} built first)"
        if cls == "high_precision":
            _check_hp(got, canon["high_precision"], n, when)
            worst[cls] = max(worst[cls], _gap(got, canon["high_precision"], n)["ratio"])
            continue
        _check_default(got, canon["high_precision"], n, when)
        de = float((got[0] - alone["default"][0]).abs().max())
        dfo = float((got[1] - alone["default"][1]).abs().max()) / max(
            1.0, float(alone["default"][1].abs().max())
        )
        worst[cls] = (max(worst[cls][0], de), max(worst[cls][1], dfo))
        e_tol = E_REL * float(alone["default"][0].abs().max())
        assert de <= e_tol and dfo <= F_PROCESS_NORM, (
            f"{when}: the default runtime moved off its own first result by {de:.3g} eV / {dfo:.3g} (normalised force) after the high-precision runtime "
            f"was built / called (floor: {e_tol:.3g} eV, bitwise up to fp64 summation order; {F_PROCESS_NORM:g} normalised force)"
        )
    for cls, rt in rts.items():
        assert switches.bound(rt.model.config)["kernel_precision"] == LINE[cls], (
            f"{cls}: the bound list-attention line changed after the interleave"
        )
    record_property(
        "interleaved",
        {"hp_ratio": worst["high_precision"], "default_dE_dF_vs_alone": worst["default"]},
    )


@pytest.mark.parametrize("system", list(SYSTEMS))
def test_stored_canonical_weights_differ_from_the_optimized_pack_by_more_than_the_bar(
    system, record_property
):
    """The contract the class-rounded canonical result rests on, kept as a test so nobody weakens the main one to make it pass: the optimized
    execution's decoder pack is bf16, so on a model whose layer weights are NOT bf16-representable (this random fp32 one) the canonical run on the
    STORED fp32 weights is a different function and sits ABOVE the high-precision bar from the optimized result, while the canonical run on the
    class-rounded weights (``canonical_weights="class"``, the main test) sits inside it. Each runtime gets its own model copy: ``class`` rounds
    the caller's weights in place."""
    n = SYSTEMS[system][0]
    rt = _runtime(system, "high_precision", canonical_weights="stored")
    batch = _batch(rt, system)
    canon_stored = _out(rt.predict_torch(batch))
    for _ in range(WARMUP):
        _release(rt, batch)
    g = _gap(_release(rt, batch), canon_stored, n)
    record_property("stored_vs_optimized", {"system": system, **g})
    assert g["ratio"] > 1.0, (
        f"{system}: the optimized high-precision result is only {g['ratio']:.3g}x the bar from the canonical result on STORED fp32 weights "
        f"({g['e_atom']:.3g} eV/atom, {g['f_norm']:.3g} normalised force): the stored-vs-bf16-pack contract no longer shows on this model, "
        "so the class-rounded canonical result is no longer needed (or the model's layer weights became bf16-representable)"
    )
