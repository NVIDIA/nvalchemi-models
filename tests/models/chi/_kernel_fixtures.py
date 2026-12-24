# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures of the list-attention kernel tests."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode
from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod
from nvalchemi_models.models.chi._layers.attention import state as las

# ------------------------------------------------------------------------------------- list attention stand-ins
FWD, BWD, DBL = (
    "list_attention_forward",
    "list_attention_backward",
    "list_attention_double_backward",
)


def _ref_call(x20, s, row0):
    (
        q,
        k,
        v,
        disp,
        dist,
        col,
        gq,
        gk,
        pos,
        amask,
        sid,
        prm,
        hm,
        scale,
        lc,
        cub,
        _wg,
        _wp,
        trp,
        tcs,
    ) = x20
    return ref_mod.rect_list_attention_reference(
        q[s], k[s], v[s], disp[s], dist[s], col[s], gq[s], gk[s], pos[s], amask[s], sid[s], prm, hm[s], scale, lc, cub,
        trp[s], tcs[s], row0, delta=cutoff_mode.attn_cutoff_delta(),
    )  # fmt: skip


class RefKernels:
    """``kernel`` stand-in (patched into the first-order module and the double-backward training module) whose three ops
    compute their contracts with ``list_attention_reference`` (pack by pack, double autograd for the double backward --
    written independently of the wrapper's own reference mode)."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, name, device=None):
        kern = self
        impl = {FWD: kern._fwd, BWD: kern._bwd, DBL: kern._dbl}[name]

        class _K:
            def run(self, *args):
                kern.calls.append(name)
                impl(*args)

        return _K()

    @staticmethod
    def _fwd(*a):
        x20, row0, (o, o32, D, lse) = a[:20], a[20], a[22:26]  # a[21] = gen_code (never read)
        with torch.no_grad():
            got = _ref_call(x20, slice(None), row0)
        for dst, src in ((o, got[0]), (o32, got[0]), (D, got[1]), (lse, got[2])):
            dst.copy_(src)

    DIFF = (
        0,
        1,
        2,
        3,
        6,
        7,
        8,
    )  # q, k, v, nbr_disp, gq, gk, pos: the per-pack differentiable inputs

    @classmethod
    def _first(cls, x20, b, row0, go, dD, create_graph=False):
        """Pack ``b``'s first-order gradients ``(q, k, v, nbr_disp, gq, gk, pos, params)`` of ``<o, go> + <D, dD>``."""
        s = slice(b, b + 1)
        lv = {i: x20[i][s].detach().clone().requires_grad_(True) for i in cls.DIFF}
        par = x20[11].detach().clone().requires_grad_(True)
        y = [
            lv[i] if i in lv else par if i == 11 else t[s] if torch.is_tensor(t) else t
            for i, t in enumerate(x20)
        ]
        o, D, _ = ref_mod.rect_list_attention_reference(
            *y[:16], y[18], y[19], row0, delta=cutoff_mode.attn_cutoff_delta()
        )
        l1 = (o * go).sum() + (D * dD).sum()
        wrt = [lv[i] for i in cls.DIFF] + [par]
        g = torch.autograd.grad(l1, wrt, create_graph=create_graph, allow_unused=True)
        g = [torch.zeros_like(t) if gi is None else gi for gi, t in zip(g, wrt, strict=True)]
        return s, wrt[:7], par, g

    @classmethod
    def _bwd(cls, *a):
        x20, row0, (_o32, _lse, go, dD), outs = a[:20], a[20], a[21:25], a[25:33]
        dq, dk, dv, dgq, dgk, dparams, d_nd, dpos = outs
        for b in range(int(x20[0].shape[0])):
            with torch.enable_grad():
                s, _lv, _par, g = cls._first(x20, b, row0, go[b : b + 1], dD[b : b + 1])
            for dst, src in zip((dq, dk, dv, d_nd, dgq, dgk, dpos), g[:7], strict=True):
                dst[s] = src
            dparams[b] = g[7][:, :3]
        if not x20[16]:
            d_nd.zero_()
            dpos.zero_()

    @classmethod
    def _dbl(cls, *a):
        x20, row0, (_o32, _lse, go, dD), dd, g2 = a[:20], a[20], a[21:25], a[25:33], a[33:43]
        dd_q, dd_k, dd_v, dd_gq, dd_gk, dd_par, dd_nd, dd_pos = dd
        for b in range(int(x20[0].shape[0])):
            s = slice(b, b + 1)
            with torch.enable_grad():
                go_l = go[s].detach().clone().requires_grad_(True)
                dD_l = dD[s].detach().clone().requires_grad_(True)
                _, lv, par, g = cls._first(x20, b, row0, go_l, dD_l, create_graph=True)
                l2 = sum(
                    (gi * c[s]).sum()
                    for gi, c in zip(
                        g[:7], (dd_q, dd_k, dd_v, dd_nd, dd_gq, dd_gk, dd_pos), strict=True
                    )
                )
                l2 = l2 + (g[7][:, :3] * dd_par[b]).sum()
                out = torch.autograd.grad(l2, [*lv, par, go_l, dD_l], allow_unused=True)
            out = [
                torch.zeros_like(t) if o is None else o
                for o, t in zip(out, [*lv, par, go_l, dD_l], strict=True)
            ]
            d_q, d_k, d_v, d_nd, d_gq, d_gk, d_pos, d_par, d_go, d_dD = out
            g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_par, g2_nd, g2_pos, g2_go, g2_dD = g2
            for dst, src in ((g2_q, d_q), (g2_k, d_k), (g2_v, d_v), (g2_gq, d_gq), (g2_gk, d_gk), (g2_nd, d_nd),
                             (g2_pos, d_pos), (g2_go, d_go), (g2_dD, d_dD)):  # fmt: skip
                dst[s] = src
            g2_par[b] = d_par[:, :3]


# ----------------------------------------------------------------------------------------------- the v3 list test model


def list_model_cfg(n_pad: int, grad: bool, dense_on: bool) -> dict:
    """The v3 list model at test width (24 x 128 heads, 12 + 12 groups at 6 / 12 A caps, hidden 32, two layers) on the
    fused list path (``list_attn``, contract); direct heads, or the gradient head with ``grad``; the dense group
    masked off unless ``dense_on``."""
    stats = {"test_ds": {"mean": 0.0, "std": 1.0}}
    norm = {"transform": "linear", "default_dataset": "test_ds", "dataset_stats": stats}
    slot = {"energy_task": "energy", "forces_task": "forces", "energy_normalizer": norm}
    slot["forces_normalizer"] = None if grad else dict(norm)
    kind = "stacked_gradient_energy_force" if grad else "stacked_direct_energy_force"
    return {
        "max_num_elements": 20, "learnable_cutoff_init": 6.0, "num_datasets_for_embedding": 1,
        "regress_forces": True, "regress_stress": False, "direct_forces": not grad, "dataset_list": ["test_ds"],
        "rms_norm_eps": 1e-6, "use_compile": False, "head_intermediate_scale": 2.0,
        "lattice_max_neighbors": 1024, "linear_bias_min_value": -23.0,
        "disp_rbf_count": 8,
        "embed_cutoff_caps": [6.0, 12.0],
        "embed_group_rbf_radius_scale": 0.8, "envelope_cutoff_max": 6.0,
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 24,
        "head_dim": 128, "attn_radial_gate": 4, "attn_radial_gate_lmax": 3,
        "attn_radial_gate_clamp": 10.0, "attn_dir_value": True, "attn_dir_value_lmax": 3,
        "attn_dir_value_cubic_scale": 1.0 / 36.0, "head_cutoff_caps": [6.0, 12.0], "head_group_sizes": [12, 12],
        "head_group_cutoff_init": [5.0, 11.0],
        "max_atoms_per_pack": n_pad,
        **({} if dense_on else {"head_group_datasets": {"test_ds": [0]}}),
        "heads": {"ef_stack": {"kind": kind, "slots": [slot]}},
    }  # fmt: skip


def list_model_batch(n: int, n_pad: int, mode: str):
    """One Morton-sorted crystal or molecule (random box) of ``n`` atoms as one ``n_pad`` pack, positions / cell fp64."""
    from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm
    from nvalchemi_models.models.chi._inputs.packing import pack_batch
    from tests.models.chi._batches import stack_systems, system_data

    g = torch.Generator().manual_seed(1)
    if mode == "crystal":
        side = (n / 0.08) ** (1 / 3)
        pos = torch.rand(n, 3, generator=g, dtype=torch.float64) * side
        cell, pbc = torch.eye(3, dtype=torch.float64) * side, True
    else:
        pos = (
            torch.rand(n, 3, generator=g, dtype=torch.float64) * torch.tensor([14.0, 8.0, 8.0])
            + 50.0
        )
        cell, pbc = torch.eye(3, dtype=torch.float64) * 200.0, False
    z = torch.randint(1, 19, (n,), generator=g)
    perm = morton_perm(pos.float())
    pos, z = pos[perm], z[perm]
    d = system_data(
        positions=pos.float(), atomic_numbers=z, cell=cell.float().unsqueeze(0), pbc=torch.full((1, 3), pbc),
        charge=torch.zeros(1, 1), spin=torch.zeros(1, 1), energy=torch.zeros(1, 1), forces=torch.zeros(n, 3),
        dataset_id=torch.zeros(1, 1, dtype=torch.long),
    )  # fmt: skip
    b = pack_batch(
        stack_systems([d]), max_atoms_per_pack=n_pad, fixed_num_packs=1, max_num_samples=1,
        dataset_id_to_name={0: "test_ds"},
    )  # fmt: skip
    b.pos, b.cell = b.pos.double(), b.cell.double()
    return b


def elongated_molecule(n: int, seed: int, dims=(70.0, 20.0, 20.0)):
    from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm

    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=g) * torch.tensor(dims) + 50.0
    return pos[morton_perm(pos)]


def elongated_batch(n: int, n_padded: int, mode: str):
    """:func:`list_model_batch` with the elongated :func:`elongated_molecule` (several row tiles apart: the rectangular tile CSR of
    the row-chunked recompute)."""
    from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm
    from nvalchemi_models.models.chi._inputs.packing import pack_batch
    from tests.models.chi._batches import stack_systems, system_data

    g = torch.Generator().manual_seed(1)
    if mode == "crystal":
        side = (n / 0.08) ** (1 / 3)
        pos = torch.rand(n, 3, generator=g, dtype=torch.float64) * side
        cell, pbc = torch.eye(3, dtype=torch.float64) * side, True
    else:
        pos = elongated_molecule(n, seed=2).double()
        cell, pbc = torch.eye(3, dtype=torch.float64) * 400.0, False
    z = torch.randint(1, 19, (n,), generator=g)
    perm = morton_perm(pos.float())
    pos, z = pos[perm], z[perm]
    d = system_data(
        positions=pos.float(), atomic_numbers=z, cell=cell.float().unsqueeze(0), pbc=torch.full((1, 3), pbc),
        charge=torch.zeros(1, 1), spin=torch.zeros(1, 1), energy=torch.zeros(1, 1), forces=torch.zeros(n, 3),
        dataset_id=torch.zeros(1, 1, dtype=torch.long),
    )  # fmt: skip
    b = pack_batch(
        stack_systems([d]), max_atoms_per_pack=n_padded, fixed_num_packs=1, max_num_samples=1,
        dataset_id_to_name={0: "test_ds"},
    )  # fmt: skip
    b.pos, b.cell = b.pos.double(), b.cell.double()
    return b


def train_grads(model, batch, seed: int = 7):
    """One training-style step: energy + force loss, backward -> every parameter's gradient (fp64)."""
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = model(batch)
        e, f = out["energy"]["energy"], out["forces"]["forces"]
        w = torch.randn(f.shape, generator=torch.Generator().manual_seed(seed), dtype=f.dtype)
        loss = (e * e).sum() + (f * w).sum() + 0.5 * (f * f).sum()
        loss.backward()
    return (
        e.detach(),
        f.detach(),
        {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None},
    )


# ------------------------------------------------------------------------------------- row-chunked layer checkpointing


def setup_list_reference(arith: str):
    """``fp64`` / ``fp32``: exact-parity arithmetic (no bf16 operand rounding, key side in the model dtype); ``prod``:
    fp32 with the kernels' bf16 operand rounding and the bf16 key side."""
    from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

    ref_mod.set_operand_rounding(arith == "prod")
    las.set_keyside_dtype({"fp64": torch.float64, "fp32": torch.float32}.get(arith))


def chunked_model(n_pad: int, dense_on: bool, fp64: bool, list_slots=None):
    """The gradient-head :func:`list_model_cfg` model (inference, live gate / readout weights), optionally fp64."""
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings

    torch.manual_seed(0)
    cfg = list_model_cfg(n_pad, True, dense_on)
    if list_slots is not None:
        cfg["list_slots"] = list_slots
    model = ChiForAtomisticsBase(ChiSettings(**cfg)).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.rad_q.weight.normal_(std=0.1)
            layer.self_attn.rad_k.weight.normal_(std=0.1)
            layer.self_attn.dir_value_proj_weight.normal_(std=0.05)
    model.requires_grad_(False)
    return model.double() if fp64 else model


def chunked_batch(n: int, n_pad: int, mode: str, fp64: bool):
    b = elongated_batch(n, n_pad, mode)
    if not fp64:
        b.pos, b.cell = b.pos.float(), b.cell.float()
    return b


def run_chunked(model, batch, row_chunks: int, ckpt: bool = True):
    """One gradient-force forward (one rank) with per-layer checkpointing, the recompute in ``row_chunks`` row chunks."""
    model.model.enable_layer_checkpointing(ckpt, row_chunks=row_chunks)
    with torch.enable_grad():
        out = model(batch)
    model.model.enable_layer_checkpointing(False)
    return out["energy"]["energy"].detach(), out["forces"]["forces"].detach()
