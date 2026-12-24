# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense route's front end without per-call torch: the route decision and the step's sid once per structure (and never stale under a reused key), the outputs through the release output kernels and the caller positions through one gather launch, all bitwise the torch chain they replace."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime


class _Stub:
    """The runtime pieces under test, on a stand-in whose ``_periodic_dense_ok`` counts its calls."""

    _host_fp = staticmethod(OptimizedRuntime._host_fp)
    _pd_struct_fp = OptimizedRuntime._pd_struct_fp
    _periodic_dense_route = OptimizedRuntime._periodic_dense_route
    _pd_sid = OptimizedRuntime._pd_sid

    def __init__(self, answer=True):
        self.calls, self.answer = 0, answer

    def _periodic_dense_ok(self, batch):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _batch(n=6, live=4):
    am = torch.zeros(1, n)
    am[0, :live] = 1.0
    return SimpleNamespace(
        pbc=torch.ones(1, 3, dtype=torch.bool),
        dataset_id=torch.zeros(1, dtype=torch.long),
        sample_mask=torch.ones(1, dtype=torch.bool),
        atom_mask=am,
    )


def test_route_decision_is_taken_once_per_structure_key():
    rt, b = _Stub(), _batch()
    assert rt._periodic_dense_route(b, 7) and rt._periodic_dense_route(b, 7)
    assert rt.calls == 1
    assert rt._periodic_dense_route(b, 8) and rt.calls == 2  # a new key (a repack) re-decides


def test_route_decision_without_a_key_is_taken_every_call():
    rt, b = _Stub(), _batch()
    rt._periodic_dense_route(b, None)
    rt._periodic_dense_route(b, None)
    assert rt.calls == 2


@pytest.mark.parametrize(
    "edit", ["pbc_inplace", "dataset_reassigned", "dataset_inplace", "sample_mask", "atom_mask"]
)
def test_a_reused_key_with_changed_route_fields_re_decides_instead_of_serving_a_stale_route(edit):
    """The SAME key object with a changed pbc / dataset id / sample mask must not serve the cached decision.
    The key's contract (predict: the key changes whenever anything but pos / cell changes) makes it impossible for the packer; a caller that
    breaks it is caught by the host fingerprint (an in-place edit bumps ``_version``, a re-assignment changes ``data_ptr``)."""
    rt, b = _Stub(answer=True), _batch()
    assert rt._periodic_dense_route(b, "k") is True
    rt.answer = False  # what the changed structure really decides
    if edit == "pbc_inplace":
        b.pbc[0, 0] = False
    elif edit == "dataset_reassigned":
        b.dataset_id = torch.ones(1, dtype=torch.long)
    elif edit == "dataset_inplace":
        b.dataset_id.fill_(1)
    elif edit == "sample_mask":
        b.sample_mask[0] = False
    else:
        b.atom_mask[0, 0] = 0.0
    assert rt._periodic_dense_route(b, "k") is False and rt.calls == 2


def test_a_refusal_is_never_cached():
    rt, b = _Stub(answer=RuntimeError("refused")), _batch()
    for _ in range(2):
        with pytest.raises(RuntimeError):
            rt._periodic_dense_route(b, 3)
    assert rt.calls == 2


def test_sid_is_built_once_per_structure_and_follows_the_atom_mask():
    rt, b = _Stub(), _batch(n=6, live=4)
    s1 = rt._pd_sid(b, 5)
    assert s1.dtype == torch.int32 and s1.tolist() == [0, 0, 0, 0, -1, -1]
    assert rt._pd_sid(b, 5) is s1  # the same tensor: no per-call where / cast
    b.atom_mask[0, 4] = 1.0  # an in-place edit under the same key
    assert rt._pd_sid(b, 5).tolist() == [0, 0, 0, 0, 0, -1]
    assert rt._pd_sid(b, None) is not rt._pd_sid(b, None)  # no key: per call


def _kernels():
    from nvalchemi_models.models.chi._kernels._operations import cute_available

    if not (torch.cuda.is_available() and cute_available()):
        pytest.skip("needs CUDA and the CuTe DSL (the geometry_prep / strided_copy bundles)")
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    R, why = kernel_package()
    if R is None:
        pytest.skip(why)
    return R


class _OutStub:
    """``_pd_outputs`` / ``_owned`` / ``_owned_index`` on a stand-in runtime (slot table: dataset d -> slot d % K)."""

    _owned = OptimizedRuntime._owned
    _owned_index = OptimizedRuntime._owned_index
    _pd_outputs = OptimizedRuntime._pd_outputs

    def __init__(self, gradient, k, dev):
        self.gradient, self.spec, self._k, self._dev = (
            gradient,
            SimpleNamespace(head_slots=k),
            k,
            dev,
        )

    def _slot_table(self):
        return torch.arange(4, device=self._dev) % self._k


@pytest.mark.parametrize("gradient", [True, False])
@pytest.mark.parametrize("md", [True, False])
@pytest.mark.parametrize("stress_3x3", [True, False])
def test_pd_outputs_are_bitwise_the_torch_chain(gradient, md, stress_3x3):
    """The periodic dense step's results through geom_glue.finish (md_io) / geom_glue.owned (no md_io) are bitwise ``_owned`` + the
    packer's ``forces[f2p]`` gather + ``voigt_to_matrix``."""
    from nvalchemi_models.models.chi._serving.packer import voigt_to_matrix

    R = _kernels()
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(3)
    k, n, live = 3, 40, 33
    am = torch.zeros(1, n, device=dev)
    am[0, :live] = 1.0
    batch = SimpleNamespace(
        dataset_id=torch.tensor([2], device=dev),
        sample_id=torch.where(am.bool(), 0, -1).long(),
        atom_mask=am,
    )
    rt = _OutStub(gradient, k, dev)
    forces = torch.randn((1, n, 3) if gradient else (1, n, k, 3), generator=g).to(dev)
    energy = torch.randn(1, k, generator=g, dtype=torch.float64).to(dev)
    stress = torch.randn(1, 6, generator=g).to(dev) if gradient else None
    out = SimpleNamespace(energy=energy, stress=stress)
    e0, f0, s0 = rt._owned(batch, energy, forces, stress, per_slot_forces=not gradient)
    perm = torch.randperm(live, generator=g).to(dev)  # the caller order -> packed rows
    f2p = perm.long()
    md_io = None
    if md:
        md_io = {"f2p": f2p, "forces_out": torch.empty(live, 3, device=dev),
                 "energy_out": torch.empty(1, dtype=torch.float64, device=dev)}  # fmt: skip
    e, f, s = rt._pd_outputs(R, batch, out, forces, md_io, stress_3x3)
    assert torch.equal(e[:1], e0[:1])
    if md:
        assert f is md_io["forces_out"] and torch.equal(f, f0.reshape(-1, 3)[f2p])
    else:
        assert torch.equal(f.reshape(-1, 3)[:live], f0.reshape(-1, 3)[:live])
    if gradient:
        want = voigt_to_matrix(s0) if stress_3x3 else s0
        assert torch.equal(s, want)


def test_non_release_position_gather_is_bitwise_the_index_put():
    """``_non_release``: the caller's rows into the packed positions by ONE strided_copy.gather_rows_ launch, bitwise the index_put it replaces
    (padding rows untouched)."""
    _kernels()
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(5)
    n, t = 48, 41
    f2p = torch.randperm(n, generator=g)[:t].to(dev)
    p2f = torch.full((n,), -1, dtype=torch.int32, device=dev)
    p2f[f2p] = torch.arange(t, dtype=torch.int32, device=dev)
    src = torch.randn(t, 3, generator=g).to(dev)
    base = torch.randn(1, n, 3, generator=g).to(dev)
    want = base.clone()
    want.view(-1, 3)[f2p] = src
    got = SimpleNamespace(pos=base.clone())
    seen = []
    OptimizedRuntime._non_release(
        got, {"f2p": f2p, "src_map": p2f, "src_pos": src}, lambda b: seen.append(b)
    )
    assert seen == [got] and torch.equal(got.pos, want)


# ---- the session key: the runtime's structure key replaces the session's per-call host hash; a changed system under the
# packer is a new key, and a reused key over an edited tensor never matches the old captured step's key
class _KeyStub:
    _host_fp = staticmethod(OptimizedRuntime._host_fp)
    _pd_struct_fp = OptimizedRuntime._pd_struct_fp
    _pd_session_key = OptimizedRuntime._pd_session_key


def _dev():
    if not torch.cuda.is_available():
        pytest.skip("the session-key tests run on CUDA tensors")
    return torch.device("cuda")


def _kbatch(dev):
    b = _batch()
    for k in ("pbc", "dataset_id", "sample_mask", "atom_mask"):
        setattr(b, k, getattr(b, k).to(dev))
    b.atomic_numbers = torch.tensor([[8, 1, 1, 8, 0, 0]], device=dev)
    b.charge = torch.zeros(1, device=dev)
    b.spin = torch.ones(1, device=dev)
    return b


@pytest.mark.parametrize("field", ["z", "dataset_id", "sid", "pbc", "charge", "spin"])
def test_session_key_changes_when_a_session_key_field_is_edited_under_the_same_structure_key(field):
    dev = _dev()
    rt, b = _KeyStub(), _kbatch(dev)
    k0 = rt._pd_session_key(b, 11)
    assert k0 == rt._pd_session_key(
        b, 11
    )  # unchanged system: the captured step's key, no device read
    if field == "z":
        b.atomic_numbers[0, 0] = 6
    elif field == "dataset_id":
        b.dataset_id.fill_(1)
    elif field == "sid":
        b.atom_mask[0, 5] = 1.0  # the sid follows the atom mask
    elif field == "pbc":
        b.pbc[0, 2] = False
    elif field == "charge":
        b.charge.fill_(1.0)
    else:
        b.spin.fill_(2.0)
    assert rt._pd_session_key(b, 11) != k0


def test_session_key_survives_a_repack_of_the_same_system_under_the_same_structure_key():
    """A caller that repacks the same system every call (new tensors, same contents, same ``structure_key``) keeps its session key, so the
    session captures from the structure's 2nd call;
    a changed system under that key still gets a new one."""
    rt = _KeyStub()
    k0 = rt._pd_session_key(_kbatch(torch.device("cpu")), "A")
    assert rt._pd_session_key(_kbatch(torch.device("cpu")), "A") == k0
    b = _kbatch(torch.device("cpu"))
    b.atomic_numbers[0, 1] = 6
    assert rt._pd_session_key(b, "A") != k0


def test_session_key_of_a_revisited_structure_under_a_new_structure_key_is_its_old_key():
    """The release packer bumps its key on every repack, so a caller alternating structures (p2, L, p2...) revisits a
    structure under a NEW key; the session key is the content, so the revisit replays the captured step. Another system under the new key does not."""
    rt = _KeyStub()
    k2 = rt._pd_session_key(_kbatch(torch.device("cpu")), 2)
    other = _kbatch(torch.device("cpu"))
    other.atomic_numbers = torch.tensor([[8, 1, 1, 8, 1, 0]])
    k3 = rt._pd_session_key(other, 3)
    assert k3 != k2
    assert rt._pd_session_key(_kbatch(torch.device("cpu")), 4) == k2


def test_no_structure_key_leaves_the_session_hashing():
    rt, b = _KeyStub(), _batch()
    b.atomic_numbers, b.charge, b.spin = torch.ones(1, 6, dtype=torch.long), None, None
    assert rt._pd_session_key(b, None) is None


def test_every_session_key_field_is_a_packer_structure_field():
    """The packer's structure signature (a change repacks = a new key) covers every field the session's host hash did: z, sample
    membership (-> sid), pbc, charge, spin and the (routed) dataset ids."""
    import inspect

    from nvalchemi_models.models.chi._backends.cute.packer import InputPacker

    src = inspect.getsource(InputPacker._signature)
    for name in ("atomic_numbers", "batch_idx", "pbc", "charge", "spin", "dataset_id"):
        assert f'"{name}"' in src, name


def _periodic_inputs(counts):
    from tests.models.chi._release_fakes import chi_inputs
    from tests.models.chi.data import make_batch

    inp = chi_inputs(make_batch(counts, dataset_ids=(0,) * len(counts)))
    b = len(counts)
    inp.update(
        cell=torch.diag_embed(torch.full((b, 3), 9.0)),
        pbc=torch.ones(b, 3, dtype=torch.bool),
        charge=torch.zeros(b, dtype=torch.int32),
        spin=torch.zeros(b, dtype=torch.int32),
    )
    return inp


@pytest.mark.parametrize("field", ["z", "sid", "pbc", "charge", "spin"])
def test_native_model_gives_a_new_structure_key_when_a_session_key_field_changes(field):
    """Under the native model the structure key is the packer's ``_pack_count``: every field the session's host hash covered is a
    structure field, so changing it repacks (a new key; the old captured step is never replayed for it)."""
    from tests.models.chi._release_fakes import _model, _native

    # the packer's key is device-independent; the tiny reference model lives on the CPU
    native = _native(_model())
    inp = _periodic_inputs((5, 6))
    native(inp)
    k0 = native._reference._cache["key"]
    native(inp)
    assert native._reference._cache["key"] == k0  # unchanged: same key
    if field == "z":
        inp["atomic_numbers"][0] = 6
    elif field == "sid":
        inp = _periodic_inputs((6, 6))  # another sample membership
    elif field == "pbc":
        inp["pbc"][0, 2] = False
    elif field == "charge":
        inp["charge"].fill_(1)
    else:
        inp["spin"].fill_(2)
    native(inp)
    assert native._reference._cache["key"] != k0
