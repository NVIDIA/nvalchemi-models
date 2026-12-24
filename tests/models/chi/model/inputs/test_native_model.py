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
"""The nvalchemi-models native family (``nvalchemi_models.models.chi.model`` / ``nvalchemi_models.models.chi.checkpoint``) on CPU, with the
canonical torch reference run (a plain ``model(inputs)`` call): the spec, the structural refusals, the cast guard, the checkpoint round
trip through their codec, the 2S spin convention, the outputs against the release packer's reference run fed the packer's own
conventions on the same weights, the stress sign and the typed refusal off CUDA."""

from __future__ import annotations

import pytest
import torch

nvm = pytest.importorskip(
    "nvalchemi_models.registry"
)  # the HOST package (a namespace ``nvalchemi_models`` of a re-rooted export is not)

from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch  # noqa: E402
from nvalchemi_models.models.chi.checkpoint import ChiConstruction, ChiServing  # noqa: E402
from nvalchemi_models.models.chi.model import (  # noqa: E402
    ChiModel,
    make_spec,
    registered_model_type,
)
from nvalchemi_models.registry import load_model, save_model  # noqa: E402
from nvalchemi_models.specs import DirectOutput  # noqa: E402
from tests.models.chi.conftest import (  # noqa: E402
    make_tiny_atomistics,
    make_tiny_gradient_heads,
    make_tiny_stacked_heads,
    set_seed,
)

_CAPS = {"head_cutoff_caps": [6.0, 12.0], "embed_cutoff_caps": [6.0, 12.0]}


def _inference_options() -> dict:
    """The run-time options a ChiModel builds this (non-v3) construction with (``model.INFERENCE_RUNTIME``): the torch network a test
    compares the native model with must compute with the same ones."""
    from nvalchemi_models.models.chi.model import INFERENCE_RUNTIME

    return {"lattice_max_neighbors": INFERENCE_RUNTIME.lattice_max_neighbors}


def _tiny(gradient: bool = False, stress: bool = False):
    set_seed(0)
    if gradient:
        return make_tiny_atomistics(
            make_tiny_gradient_heads(with_stress=stress),
            direct_forces=False,
            **_CAPS,
            **_inference_options(),
        ).eval()
    return make_tiny_atomistics(make_tiny_stacked_heads(), **_CAPS, **_inference_options()).eval()


def _native(model, **serving) -> ChiModel:
    rec = ChiConstruction(
        model=model.config.construction,
        serving=ChiServing(**{"high_precision": True, **serving}),
    )
    native = ChiModel.from_construction(rec, device="cpu")
    native.potential.load_state_dict(model.state_dict(), strict=True)
    return native.eval()


def _inputs(
    counts=(3, 4), periodic=(True, False), *, spin=None, charge=None, seed=1
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n = sum(counts)
    ptr = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
    cell = torch.stack(
        [torch.eye(3) * (5.0 + i) if p else torch.zeros(3, 3) for i, p in enumerate(periodic)]
    )
    out = {
        "atomic_numbers": torch.randint(1, 9, (n,), generator=g, dtype=torch.int32),
        "batch_idx": torch.repeat_interleave(
            torch.arange(len(counts), dtype=torch.int32), torch.tensor(counts)
        ),
        "batch_ptr": ptr,
        "positions": torch.rand(n, 3, generator=g) * 3.0,
        "cell": cell.float(),
        "pbc": torch.tensor([[p] * 3 for p in periodic], dtype=torch.bool),
    }
    if spin is not None:
        out["spin"] = torch.tensor(spin, dtype=torch.int32)
    if charge is not None:
        out["charge"] = torch.tensor(charge, dtype=torch.int32)
    return out


def _reference_out(model, inputs, *, spin_mult=None, charge=None, stress=False):
    """The release packer's reference run (canonical execution) on the same weights, fed the packer's conventions directly (long indices, the spin
    MULTIPLICITY, ``[B, 1]`` system fields). ``ReferenceServing`` rounds the decoder weights to the class's bf16 values in place
    (``canonical_weights='class'``, the function the native reference run serves): callers pass a model they do not use afterwards."""
    from nvalchemi_models.models.chi.model import ReferenceServing

    ref = ReferenceServing(model, high_precision=True, preset=None)
    f = {
        "positions": inputs["positions"],
        "atomic_numbers": inputs["atomic_numbers"].long(),
        "batch_idx": inputs["batch_idx"].long(),
        "batch_ptr": inputs["batch_ptr"],
        "cell": inputs["cell"],
        "pbc": inputs["pbc"],
    }
    if spin_mult is not None:
        f["spin"] = torch.tensor(spin_mult, dtype=torch.float32).reshape(-1, 1)
    if charge is not None:
        f["charge"] = torch.tensor(charge, dtype=torch.float32).reshape(-1, 1)
    return ref.run(TensorBatch(f), stress=stress)


# ------------------------------------------------------------------------------------------------ spec / protocol


@pytest.mark.parametrize("stress", [False, True])
def test_spec_is_graph_free_with_direct_outputs(stress):
    model = _tiny(gradient=stress, stress=stress)
    spec = make_spec(model.config.construction)
    assert spec.neighbors == ()
    assert spec.required_inputs == {
        "atomic_numbers",
        "batch_idx",
        "batch_ptr",
        "positions",
        "cell",
        "pbc",
    }
    assert spec.optional_inputs == {"charge", "spin", "dataset_index"}
    assert set(spec.outputs) == ({"energy", "forces", "stress"} if stress else {"energy", "forces"})
    assert all(isinstance(o, DirectOutput) for o in spec.outputs.values())
    assert spec.outputs["energy"].tensor.native_dtype == torch.float64
    assert spec.tensors["spin"].quantity == "twice_spin"


def test_protocol_members_and_registration():
    native = _native(_tiny())
    for name in (
        "config",
        "device",
        "validate_inputs",
        "spec",
        "canonical_derivatives",
        "canonical_transforms",
    ):
        getattr(native, name)
    assert native.device == torch.device("cpu") and native.validate_inputs is False
    d = native.canonical_derivatives
    assert d.forward and not d.input_adjoints and not d.parameter_gradients
    assert not native.canonical_transforms.compilation and not native.canonical_transforms.halo
    rec = native.export_construction()
    assert (
        isinstance(rec, ChiConstruction)
        and rec.model is native.config
        and rec.serving == native.serving
    )
    from nvalchemi_models.registry import _model_type_registration

    reg = _model_type_registration(registered_model_type())
    assert reg.model_class is ChiModel and reg.construction_type is ChiConstruction


def test_structural_refusals():
    native = _native(_tiny())
    good = _inputs()
    with pytest.raises(ValueError, match="missing required keys"):
        native({k: v for k, v in good.items() if k != "cell"})
    with pytest.raises(ValueError, match="undeclared keys"):
        native({**good, "velocities": good["positions"]})
    with pytest.raises(ValueError, match="atomic_numbers must be int32"):
        native({**good, "atomic_numbers": good["atomic_numbers"].long()})
    with pytest.raises(ValueError, match="spin must be int32"):
        native({**good, "spin": torch.zeros(2)})
    with pytest.raises(ValueError, match="halo"):
        native(good, halo=object())
    strict = ChiModel.from_construction(
        native.export_construction(), device="cpu", validate_inputs=True
    )
    bad = dict(good)
    bad["batch_idx"] = good["batch_idx"].flip(0).contiguous()
    with pytest.raises(ValueError, match="batch_idx"):
        strict(bad)


def test_dtype_casts_are_refused_and_moves_drop_the_runtime():
    native = _native(_tiny())
    native(_inputs())
    assert native._reference is not None and native._reference.runtime is not None
    for cast in (
        lambda m: m.double(),
        lambda m: m.float(),
        lambda m: m.half(),
        lambda m: m.to(torch.float32),
    ):
        with pytest.raises(TypeError, match="dtype casts"):
            cast(native)
    native.to("cpu")
    assert native._reference is None  # derived state: rebuilt on the next call
    native.potential.load_state_dict(native.potential.state_dict())
    native(_inputs())
    native.load_state_dict(native.state_dict())
    assert native._reference is None


# ------------------------------------------------------------------------------------------------ outputs


@pytest.mark.parametrize("gradient", [False, True])
def test_reference_outputs_equal_the_packer_reference_and_spin_is_2s(gradient):
    model = _tiny(gradient=gradient)
    native = _native(model)
    inp = _inputs(spin=[0, 2], charge=[0, 1])
    out = native(inp)
    ref = _reference_out(
        model, inp, spin_mult=[1, 3], charge=[0, 1]
    )  # 2S 0 / 2 = multiplicity 1 / 3
    assert list(out) == ["energy", "forces"]
    assert out["energy"].dtype == torch.float64 and out["energy"].shape == (2, 1)
    assert out["forces"].dtype == torch.float32 and out["forces"].shape == (7, 3)
    for k in out:
        assert torch.equal(out[k], ref[k]), k
    omitted = native(_inputs(charge=[0, 1]))  # spin omitted = closed shell (2S = 0)
    zero = native(_inputs(spin=[0, 0], charge=[0, 1]))
    for k in omitted:
        assert torch.equal(omitted[k], zero[k]), k
    other = native(_inputs(spin=[2, 2], charge=[0, 1]))
    assert not torch.equal(other["energy"][0], out["energy"][0])  # the spin input reaches the model


def test_positions_only_calls_reuse_the_packed_structure():
    native = _native(_tiny())
    inp = _inputs(spin=[0, 0])
    native(inp)
    key = native._reference._cache["key"]
    inp["positions"].add_(0.01)
    native(inp)
    assert native._reference._cache["key"] == key
    inp["atomic_numbers"][0] = 8 if int(inp["atomic_numbers"][0]) != 8 else 6
    native(inp)
    assert native._reference._cache["key"] == key + 1


def test_stress_sign_is_tensile_positive_dE_dstrain_over_v():
    """sigma_ii = (1/V) dE/d(eps_ii) per axis (positions and cell strained together; ASE / their tensile-positive sign). The first call
    passes the caller's own tensors: a later call must not write into them (the packer once aliased the caller's cell)."""
    model = _tiny(gradient=True, stress=True)
    native = _native(model)
    base = _inputs(counts=(5,), periodic=(True,))
    v = float(torch.det(base["cell"][0]))
    sigma = native(base)["stress"][0].double()

    def energy(axis: int, eps: float) -> float:
        f = torch.eye(3, dtype=torch.float64)
        f[axis, axis] += eps
        pos = (base["positions"].double() @ f.T).float()
        cell = (base["cell"][0].double() @ f.T).float()[None]
        return float(native({**base, "positions": pos, "cell": cell})["energy"][0, 0])

    h = 1e-3
    for i in range(3):
        want = (energy(i, h) - energy(i, -h)) / (2 * h) / v
        got = float(sigma[i, i])
        assert abs(got - want) <= 2e-2 * abs(want) + 1e-5, (i, got, want)


def test_optimized_execution_off_cuda_is_a_typed_refusal():
    from nvalchemi_models.execution import prepare_execution

    native = _native(_tiny())
    with pytest.raises(ValueError, match="require a CUDA device"):
        prepare_execution(native, mode="optimized")
    out = native(_inputs())  # the plain call is the canonical reference run, on any device
    assert list(out) == ["energy", "forces"]


# ------------------------------------------------------------------------------------------------ checkpoints


def test_save_load_round_trip_through_their_codec(tmp_path):
    native = _native(_tiny(gradient=True))
    path = tmp_path / "chi.safetensors"
    save_model(native, path)
    back = load_model(path, device="cpu")
    assert type(back) is ChiModel and not back.training
    assert back.config == native.config
    a, b = native.state_dict(), back.state_dict()
    assert list(a) == list(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
    pa = dict(back.potential.named_parameters(remove_duplicate=False))
    emb = {
        k.split(".embed_group_envelopes.", 1)[1]: v
        for k, v in pa.items()
        if ".embed_group_envelopes." in k
    }
    disp = {
        k.split(".disp_basis.group_envelopes.", 1)[1]: v
        for k, v in pa.items()
        if ".disp_basis.group_envelopes." in k
    }
    assert emb and set(emb) == set(
        disp
    )  # the shared envelope module: one object under both names after the load
    assert all(emb[s] is disp[s] for s in emb)
    inp = _inputs(spin=[0, 0])
    for k, v in native(inp).items():
        assert torch.equal(back(inp)[k], v), k
