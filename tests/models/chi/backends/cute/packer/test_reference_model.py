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
"""The torch reference run of the native model (``nvalchemi_models.models.chi.model``): a plain ``ChiModel`` call == the reference module == canonical execution (the release packer's reference run fed the packer's own conventions), bitwise on CPU; and a process that BLOCKS the kernel seam, the kernel package, transformers and warp builds, loads and runs the model."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

pytest.importorskip("nvalchemi_models.registry")  # the HOST package (see test_native_model)

from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch
from nvalchemi_models.models.chi.checkpoint import ChiConstruction, ChiServing
from nvalchemi_models.models.chi.model import (
    ChiModel,  # noqa: E402
    ReferenceServing,  # noqa: E402
)
from tests.models.chi.model.inputs.test_native_model import (  # noqa: E402
    _inputs,
    _native,
    _reference_out,
    _tiny,
)

REPO = Path(__file__).resolve().parents[6]
BLOCKED = (
    "nvalchemi_models.models.chi._kernels",
    "transformers",
    "warp",
)


@pytest.mark.parametrize("gradient", [False, True])
def test_reference_module_equals_native_model_and_path_1(gradient):
    model = _tiny(gradient=gradient, stress=gradient)
    native = _native(model)
    inp = _inputs(spin=[0, 2], charge=[0, 1])
    out = native(inp)
    again = native(inp)
    for k in out:
        assert torch.equal(again[k], out[k]), ("repeat", k, (again[k] - out[k]).abs().max())
    # the reference module on the same prepared mapping (the model's own tensor-batch conversion)
    served = native._served_model(reference=True)
    ref = ReferenceServing(
        served, high_precision=native.serving.high_precision, preset=native._preset
    )
    direct = ref.run(native._tensor_batch(inp), stress="stress" in native.spec.outputs)
    assert list(direct) == list(out)
    for k in out:
        assert torch.equal(direct[k], out[k]), (k, (direct[k] - out[k]).abs().max())
    # canonical execution fed the packer's conventions (multiplicity spin) on the same weights (the class-rounded function)
    wrapped = _reference_out(
        model, inp, spin_mult=[1, 3], charge=[0, 1], stress="stress" in native.spec.outputs
    )
    for k in out:
        assert torch.equal(out[k], wrapped[k]), (
            "canonical execution",
            k,
            (out[k] - wrapped[k]).abs().max(),
        )


def test_reference_runs_in_the_callers_atom_order():
    """No spatial sort: permuting the atoms of a system permutes the forces and keeps the energy (fp32 sums may differ in the last
    bit, so the tolerance is the class's, not bitwise) and the packer never reorders inside the packed batch."""
    native = _native(_tiny())
    inp = _inputs(counts=(5,), periodic=(False,))
    out = native(inp)
    perm = torch.randperm(5, generator=torch.Generator().manual_seed(3))
    inp2 = dict(inp)
    inp2["atomic_numbers"] = inp["atomic_numbers"][perm].contiguous()
    inp2["positions"] = inp["positions"][perm].contiguous()
    out2 = native(inp2)
    torch.testing.assert_close(out2["energy"], out["energy"], rtol=0, atol=1e-5)
    torch.testing.assert_close(out2["forces"], out["forces"][perm], rtol=0, atol=1e-4)
    tb = native._tensor_batch(inp)
    assert isinstance(tb, TensorBatch)


_PROBE = textwrap.dedent(
    """
    import sys

    class _Block:
        names = {blocked!r}

        def find_spec(self, name, path=None, target=None):
            if any(name == n or name.startswith(n + ".") for n in self.names):
                raise ModuleNotFoundError("No module named " + repr(name) + " (blocked)", name=name)
            return None

    sys.meta_path.insert(0, _Block())
    sys.path.insert(0, {repo!r})
    import torch
    from nvalchemi_models.models.chi.model import ChiModel

    native = ChiModel.from_checkpoint({ckpt!r}, device={device!r})
    inp = {{k: v.to({device!r}) for k, v in torch.load({inp!r}).items()}}
    out = native(inp)
    torch.save({{k: v.cpu() for k, v in out.items()}}, {out!r})
    bad = sorted(m for m in sys.modules if any(m == n or m.startswith(n + ".") for n in _Block.names))
    print("LOADED_BLOCKED", bad)
    """
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reference_builds_loads_and_runs_with_the_kernels_blocked(tmp_path, device):
    """The reference run imports no kernel seam / kernel package / transformers / warp (a fresh interpreter whose import system refuses
    them): the checkpoint loads, the model runs, and the outputs equal this process's bitwise."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    native = _native(_tiny())
    inp = _inputs(spin=[0, 2], charge=[0, 1])
    ckpt, inp_path, out_path = tmp_path / "m.safetensors", tmp_path / "in.pt", tmp_path / "out.pt"
    native.save_checkpoint(ckpt)
    # the in-process reference on the SAME device (the reference is kernel-free: kernels blocked or not, the outputs are the same)
    here = ChiModel.from_checkpoint(ckpt, device=device)
    want = {k: v.cpu() for k, v in here({k: v.to(device) for k, v in inp.items()}).items()}
    torch.save(inp, inp_path)
    code = _PROBE.format(
        blocked=BLOCKED,
        repo=str(REPO),
        ckpt=str(ckpt),
        inp=str(inp_path),
        out=str(out_path),
        device=device,
    )
    run = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, cwd=REPO
    )  # noqa: S603
    assert run.returncode == 0, run.stderr[-3000:]
    assert "LOADED_BLOCKED []" in run.stdout, run.stdout[-500:]
    got = torch.load(out_path)
    assert list(got) == list(want)
    for k in want:
        if device == "cpu":
            assert torch.equal(got[k], want[k]), k  # CPU runs are bitwise reproducible
        else:
            # CUDA reference runs are not bitwise repeatable run to run (stock torch scatter atomics): the bound is 10x the measured relative
            # repeat spread of the shipped exports
            torch.testing.assert_close(
                got[k], want[k], rtol=6e-5, atol=1e-5, msg=lambda m, k=k: f"{k}: {m}"
            )


def test_spin_2s_becomes_multiplicity_in_exactly_one_place():
    import inspect

    import nvalchemi_models.models.chi.model as m

    src = inspect.getsource(m)
    assert src.count("(spin.to(torch.float32) + 1.0)") == 1  # the one conversion, in _tensor_batch
    native = _native(_tiny())
    inp = _inputs(spin=[0, 2], charge=[0, 1])
    tb = native._tensor_batch(inp)
    assert tb.spin.flatten().tolist() == [1.0, 3.0]


#   Reference in the caller's order vs the spatially sorted
# canonical execution (the order the kernel path's packer gives a system above SORT_MIN_ATOMS), random 2 A-spacing cells, 3 seeds): small @ 300 / 512 / 2048 atoms and teacher @ 300 atoms. Worst case: max |dE| / atom
# 2.7e-6 eV (teacher; small 1.2e-6), dF rms 1.2e-4 eV/A and dF max 2.4e-3 eV/A against a force rms of 22 - 73 eV/A: relative to the force rms
# dF rms 1.7e-6 - 4.4e-6, dF max 2.7e-5 - 6.8e-5. The same measurement on the tiny test model (force rms 0.7 eV/A): dE / atom <= 1.9e-8, dF rms
# 5e-7 relative, dF max 2.7e-6 relative, so the bars below (relative to the force rms, set at 2.3x / 1.5x the shipped worst case) hold the tiny
# model with a 20x / 37x margin; the energy bar (1e-5 eV / atom) is 3.7x the shipped worst case.
_BAR_E_PER_ATOM = 1e-5
_BAR_F_RMS_REL = 1e-5
_BAR_F_MAX_REL = 1e-4


@pytest.mark.parametrize("n", [300, 512])
def test_reference_above_the_sort_threshold_matches_path_1_to_fp32_reordering(n):
    """Above ``SORT_MIN_ATOMS`` the kernel path's packer spatially sorts the atoms; the native reference keeps the caller's order. Path 1
    on the Hilbert-sorted atoms against the caller-order reference: the same function, fp32 summation order differs: within the measured
    bars (not bitwise); the caller-order run is bitwise repeatable."""
    from nvalchemi_models.models.chi._backends.cute.spatial_sort import (
        SORT_MIN_ATOMS,
        hilbert_system_order,
    )

    assert n > SORT_MIN_ATOMS
    model = _tiny()
    native = _native(model)
    inp = _inputs(counts=(n,), periodic=(False,))
    inp["positions"] = inp["positions"] * (
        n ** (1 / 3) * 2.0 / 3.0
    )  # ~2 A spacing: below the list capacity
    out = native(inp)
    again = native(inp)
    for k in out:
        assert torch.equal(again[k], out[k]), k
    order = hilbert_system_order(inp["positions"], inp["batch_idx"].long(), inp["cell"], inp["pbc"])
    sorted_inp = {
        **inp,
        "atomic_numbers": inp["atomic_numbers"][order],
        "positions": inp["positions"][order],
    }
    wrapped = dict(_reference_out(model, sorted_inp, spin_mult=[1], charge=None))
    forces = torch.empty_like(wrapped["forces"])
    forces[order] = wrapped["forces"]  # back to the caller's order
    wrapped["forces"] = forces
    de = (out["energy"] - wrapped["energy"]).abs().max().item() / n
    df = (out["forces"] - wrapped["forces"]).double()
    f_rms = wrapped["forces"].double().pow(2).mean().sqrt().item()
    assert de < _BAR_E_PER_ATOM, de
    assert df.pow(2).mean().sqrt().item() < _BAR_F_RMS_REL * f_rms
    assert df.abs().max().item() < _BAR_F_MAX_REL * f_rms


def test_optimized_execution_on_cpu_is_a_typed_refusal_not_a_silent_reference():
    """The kernel path runs only through ``prepare_execution(model, mode="optimized")``: on CPU it refuses with a typed ``ValueError``;
    there is no fallback to the reference (the plain call is the explicit reference run, and works on CPU)."""
    from nvalchemi_models.execution import prepare_execution

    model = _tiny()
    rec = ChiConstruction(model=model.config.construction, serving=ChiServing())
    native = ChiModel.from_construction(rec, device="cpu")
    native.potential.load_state_dict(model.state_dict(), strict=True)
    native.eval()
    with pytest.raises(ValueError, match="require a CUDA device"):
        prepare_execution(native, mode="optimized")
    assert (
        native._reference is None
    )  # nothing was served by the reference module by the refused preparation
    out = native(_inputs(spin=[0, 2], charge=[0, 1]))  # the plain call: the canonical reference run
    assert list(out) == ["energy", "forces"]


@pytest.mark.parametrize("gradient", [False, True])
def test_serving_image_sum_reaches_the_reference_run(gradient):
    """``ChiServing(dense_periodic="image_sum")`` on a model recorded ``plain``: the canonical call runs the exact image sum (the served
    copy is built under the serving's mode; the construction record is frozen, so it is never assigned), bitwise the model recorded
    ``image_sum``."""
    model = _tiny(gradient=gradient, stress=gradient)
    inp = _inputs(counts=(6,), periodic=(True,))
    served = _native(model, dense_periodic="image_sum")
    assert served.potential.config.dense_periodic == "plain"  # the record is untouched
    out = served(inp)
    rec = ChiConstruction(
        model=model.config.construction.model_copy(update={"dense_periodic": "image_sum"}),
        serving=ChiServing(high_precision=True),
    )
    recorded = ChiModel.from_construction(rec, device="cpu")
    recorded.potential.load_state_dict(model.state_dict(), strict=True)
    want = recorded.eval()(inp)
    for k in out:
        assert torch.equal(out[k], want[k]), (k, (out[k] - want[k]).abs().max())
    # the reference copy the canonical call ran is built under the serving's mode (the tiny model takes no list-kernel route, so the
    # image sum does not change its numbers here; the dense image sum itself is covered by test_dense_periodic_image_sum*.py)
    assert served._served_model(reference=True).config.dense_periodic == "image_sum"
