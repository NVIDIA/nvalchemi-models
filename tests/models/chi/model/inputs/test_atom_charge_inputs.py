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

"""The optional per-atom charge / spin inputs: absent -> today's broadcast of the system totals, bitwise; present -> each atom's own value replaces the broadcast in ``geometry.preprocess``; packing carries them as node fields (``data.spin_override`` applies to the per-atom spin too)."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._inputs.packing import pack_batch


def _system(n: int, charge: float, spin: float, seed: int = 0):
    from tests.models.chi._systems import builder_args, make_system

    args = builder_args(
        hidden=64, intermediate=128, layers=2, n_atoms=n, mode="molecule", seed=seed
    )
    args.charge, args.spin = charge, spin
    return make_system(args, torch.device("cpu"))


def _pack(samples, n_padded: int = 128, spin_override=None):
    from tests.models.chi._batches import stack_systems

    return pack_batch(
        stack_systems(samples),
        max_atoms_per_pack=n_padded,
        fixed_num_packs=1,
        max_num_samples=len(samples),
        dataset_id_to_name={0: "test_ds"},
        spin_override=spin_override,
    )


def _model():
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import base_cfg, heads_spec, v3_cfg

    args = builder_args(hidden=64, intermediate=128, layers=2, n_padded=128, mode="molecule")
    torch.manual_seed(0)
    cfg = ChiSettings(**{**base_cfg(), **v3_cfg(args), "heads": heads_spec(False)})
    return ChiForAtomisticsBase(cfg).eval()


def _energy(model, batch) -> torch.Tensor:
    with torch.no_grad():
        return model(batch)["energy"]["energy"].detach().clone()


def test_absent_fields_pack_to_none_and_stay_out_of_keys():
    b = _pack([_system(20, 1.0, 2.0)])
    assert b.atom_charge is None and b.atom_spin is None
    assert "atom_charge" not in b.keys() and "atom_spin" not in b.keys()


def test_present_fields_pack_per_atom_with_zero_padding_and_spin_override():
    a, c = _system(20, 1.0, 2.0, seed=0), _system(30, 0.0, 1.0, seed=1)
    for d, q, s in (
        (a, [1.0] * 10 + [0.0] * 10, [2.0] * 10 + [1.0] * 10),
        (c, [0.0] * 30, [1.0] * 30),
    ):
        d["atom_charge"], d["atom_spin"] = (
            torch.tensor(q),
            torch.tensor(s),
        )  # per-atom fields of the system
    b = _pack([a, c])
    assert b.atom_charge.shape == (1, 128) and b.atom_charge.dtype == torch.float32
    m = b.atom_mask[0]
    assert torch.equal(b.atom_charge[0][~m], torch.zeros(int((~m).sum())))
    by_sample = {int(i): b.atom_charge[0][(b.sample_id[0] == i) & m] for i in (0, 1)}
    assert (
        sorted(by_sample[0].tolist()) == sorted([1.0] * 10 + [0.0] * 10)
        and by_sample[1].abs().sum() == 0
    )
    o = _pack(
        [a, c], spin_override={0: 3.0}
    )  # dataset 0 (both samples): every atom fed the override, as the totals
    assert torch.equal(o.atom_spin[0][m], torch.full((int(m.sum()),), 3.0)) and torch.equal(
        o.spin[:2], torch.tensor([3.0, 3.0])
    )


def test_uniform_per_atom_input_is_bitwise_the_broadcast_and_a_split_changes_the_energy():
    model = _model()
    base = _pack([_system(40, 1.0, 2.0)])
    e0 = _energy(model, base)
    n = int(base.atom_mask.sum())
    uni = _pack([_system(40, 1.0, 2.0)])
    uni.atom_charge = torch.where(uni.atom_mask, 1.0, 0.0)
    uni.atom_spin = torch.where(uni.atom_mask, 2.0, 0.0)
    assert torch.equal(_energy(model, uni), e0), (
        "the uniform per-atom label must be bitwise today's broadcast"
    )
    split = _pack([_system(40, 1.0, 2.0)])
    q = torch.zeros_like(split.atom_mask, dtype=torch.float32)
    q[0, : n // 2] = 1.0  # half the atoms carry the charge, the rest are neutral
    split.atom_charge = q
    assert not torch.equal(_energy(model, split), e0)
