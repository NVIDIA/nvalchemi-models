# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fold a native :class:`SevenNetModel` into the CuTe engine's weight bundle.

The bundle is a ``spec`` dictionary (irrep layouts, tensor-product paths, gate
layout, radial constants) and a ``tensors`` dictionary of fp64 CPU tensors. Every
value is read from the live model: equivariant linears are read off by pushing
identity inputs through them (and checked to be ``W ⊗ I``), tensor-product
coefficients come from the cuEquivariance descriptor in fp64, and the radial
MLP's normalization constants, the tensor-product path normalization and the
message denominator are folded into the last radial-MLP matrix. Each folded
piece is checked numerically against the module it replaces.

Feature layout ("ir dict"): for each irrep type, in order of first appearance,
one block ``[N, 2l+1, K]`` holding all channels of that type.
"""

from __future__ import annotations

import math

import cuequivariance as cue
import cuequivariance_torch as cuet
import torch

from nvalchemi_models.nn._cueq.irreps import cue_irreps

__all__ = ("UnsupportedSevenNetConfig", "fold_sevennet", "unsupported_reason")

_DT = torch.float64
_NUM_ELEMENTS = 119
_CHANNEL_TILE = 32  # the convolution kernels map 32 channels of one irrep to a warp


_MAX_NODE_DEGREE = 3


class UnsupportedSevenNetConfig(ValueError):
    """Raised when a SevenNet configuration has no CuTe engine route."""


def _ir_str(irrep) -> str:
    return f"{irrep.ell}{'e' if irrep.p == 1 else 'o'}"


def _blocks(irreps):
    """``[(mul, ir_str, ell, flat_offset)]`` for a (possibly non-simplified) Irreps."""
    out, off = [], 0
    for mul, irrep in irreps.items:
        out.append((mul, _ir_str(irrep), irrep.ell, off))
        off += mul * (2 * irrep.ell + 1)
    return out


def _ir_layout(irreps):
    """Ordered ``{ir: K}`` and the per-block channel offset within its ir group."""
    k_of, chan_off = {}, []
    for mul, s, _, _ in _blocks(irreps):
        chan_off.append(k_of.get(s, 0))
        k_of[s] = k_of.get(s, 0) + mul
    return k_of, chan_off


def _dense_to_ir_weights(m, irreps_in, irreps_out, name):
    """Flat ``[Din, Dout]`` matrix to ``{ir: [K_in, K_out]}``, checking the ``W ⊗ I`` structure."""
    k_in, c_in = _ir_layout(irreps_in)
    k_out, c_out = _ir_layout(irreps_out)
    w = {s: torch.zeros(k_in[s], k_out[s], dtype=m.dtype) for s in k_out if s in k_in}
    recon = torch.zeros_like(m)
    for (mi, si, li, oi), ci in zip(_blocks(irreps_in), c_in, strict=True):
        for (mo, so, _, oo), co in zip(_blocks(irreps_out), c_out, strict=True):
            if si != so:
                continue
            d = 2 * li + 1
            sub = m[oi : oi + mi * d, oo : oo + mo * d].reshape(mi, d, mo, d)
            blk = sub[:, 0, :, 0]
            w[si][ci : ci + mi, co : co + mo] = blk
            recon[oi : oi + mi * d, oo : oo + mo * d] = torch.einsum(
                "uv,ab->uavb", blk, torch.eye(d, dtype=m.dtype)
            ).reshape(mi * d, mo * d)
    err = (recon - m).abs().max().item()
    scale = max(m.abs().max().item(), 1.0)
    if err > 1e-6 * scale:
        raise UnsupportedSevenNetConfig(f"{name} is not a block-diagonal W x I map ({err:.2e})")
    return w


@torch.no_grad()
def _linear_dense(module, din, device, *args):
    eye = torch.eye(din, dtype=torch.float32, device=device)
    return module(eye, *args).to(_DT).cpu()


@torch.no_grad()
def _species_dense(module, din, dout, species, device):
    """Per-species dense matrices of a species-conditioned linear, a few species per call."""
    eye = torch.eye(din, dtype=torch.float32, device=device)
    step = max(1, (64 << 20) // (4 * din * max(din, dout)))
    mats = []
    for i in range(0, species.shape[0], step):
        group = species[i : i + step]
        out = module(eye.repeat(group.shape[0], 1), group.repeat_interleave(din))
        mats.extend(out.to(_DT).cpu().view(group.shape[0], din, dout).unbind(0))
    return mats


def _sh_polynomials(lmax: int):
    """Exact homogeneous-polynomial fit of the model's component-normalized SH."""
    sh = cuet.SphericalHarmonics(list(range(lmax + 1)), normalize=True, method="naive")
    gen = torch.Generator().manual_seed(0)
    v = torch.randn(4000, 3, generator=gen, dtype=_DT)
    v = v / v.norm(dim=1, keepdim=True)
    with torch.no_grad():
        y = sh.to(_DT)(v).to(_DT)
    out, off = [], 0
    for ell in range(lmax + 1):
        exps = [(a, b, ell - a - b) for a in range(ell + 1) for b in range(ell + 1 - a)]
        basis = torch.stack([v[:, 0] ** a * v[:, 1] ** b * v[:, 2] ** c for a, b, c in exps], 1)
        target = y[:, off : off + 2 * ell + 1]
        coef = torch.linalg.lstsq(basis, target).solution.T
        # the fit is exact up to rounding; snap it so repeated folds give bit-identical constants
        coef = torch.round(coef * 1e12) / 1e12
        res = (basis @ coef.T - target).abs().max().item()
        if res > 1e-10:
            raise UnsupportedSevenNetConfig(f"spherical harmonics l={ell} fit residual {res:.2e}")
        out.append((torch.tensor(exps, dtype=torch.int64), coef))
        off += 2 * ell + 1
    return out


def unsupported_reason(config) -> str | None:
    """Return why ``config`` has no CuTe engine route, or ``None`` when it has one."""
    if config.lmax_edge not in (2, 3):
        return "the CuTe route requires lmax_edge 2 or 3"
    if config.num_radial_basis != 8:
        return "the CuTe route requires 8 radial basis functions"
    if config.cutoff_function.kind not in ("xplor", "polynomial"):
        return "the CuTe route requires the XPLOR or polynomial cutoff"
    if config.energy_scale_layout not in ("scalar", "atomic_number"):
        return "the CuTe route requires a task-independent energy scale"
    if max(config.atomic_numbers) >= _NUM_ELEMENTS:
        return "the CuTe route supports atomic numbers below 119"
    if config.train_denominator:
        return "the CuTe route requires a fixed message denominator"
    from nvalchemi_models.nn._o3.irreps import Irreps

    stages = (
        [Irreps.parse(irreps) for irreps in config.manual_irreps]
        if config.manual_irreps
        else [Irreps.parse(f"{config.hidden_channels}x0e"), Irreps.parse(config.hidden_irreps)]
    )
    if any(mul % _CHANNEL_TILE for irreps in stages for mul, _ in irreps.items):
        return f"the CuTe route requires irrep multiplicities divisible by {_CHANNEL_TILE}"
    # The stage layouts the kernels are built for: scalar features in and out of the stack (the
    # readout folds scalars only), and node irreps up to degree 3 (the convolution accumulators
    # hold seven components per irrep).
    if any(irrep.ell != 0 for _, irrep in stages[-1].items if config.manual_irreps) or any(
        irrep.ell != 0 for _, irrep in stages[0].items
    ):
        return "the CuTe route requires scalar-only first and last interaction stages"
    if any(irrep.ell > _MAX_NODE_DEGREE for irreps in stages for _, irrep in irreps.items):
        return f"the CuTe route supports node irreps up to degree {_MAX_NODE_DEGREE}"
    return None


def _tp_paths(conv, group):
    """Tensor-product paths of one interaction from the cuEquivariance descriptor.

    Returns ``[(path_dict, coefficients[d1, d2, d3])]`` with flat weight offsets.
    """
    desc = cue.descriptors.channelwise_tensor_product(
        cue_irreps(group, conv.irreps_in1),
        cue_irreps(group, conv.irreps_in2),
        cue_irreps(group, conv.irreps_out),
    )
    ops = desc.polynomial.operations
    if len(ops) != 1:
        raise UnsupportedSevenNetConfig("unexpected tensor-product descriptor")
    _, stp = ops[0]
    w_seg, in1_seg, in2_seg, out_seg = stp.operands
    w_off = [0]
    for seg in w_seg.segments:
        w_off.append(w_off[-1] + math.prod(seg))
    if w_off[-1] != conv.weight_numel:
        raise UnsupportedSevenNetConfig("tensor-product weight layout mismatch")
    in1_blocks = _blocks(conv.irreps_in1)
    in1_chan = _ir_layout(conv.irreps_in1)[1]
    out_blocks = _blocks(conv.irreps_out)
    out_chan = _ir_layout(conv.irreps_out)[1]
    sh_l = [irrep.ell for _, irrep in conv.irreps_in2.items]
    if len(in1_blocks) != in1_seg.num_segments or len(out_blocks) != out_seg.num_segments:
        raise UnsupportedSevenNetConfig("tensor-product segment layout mismatch")
    paths = []
    for path in stp.paths:
        iw, i1, i2, i3 = path.indices
        mul, s1, l1, _ = in1_blocks[i1]
        mo, s3, l3, _ = out_blocks[i3]
        if mo != mul or math.prod(w_seg.segments[iw]) != mul:
            raise UnsupportedSevenNetConfig("tensor product is not channel-wise")
        coef = torch.as_tensor(path.coefficients, dtype=_DT).reshape(
            2 * l1 + 1, 2 * sh_l[i2] + 1, 2 * l3 + 1
        )
        paths.append(
            (
                {
                    "in": s1,
                    "in_off": in1_chan[i1],
                    "mul": mul,
                    "l1": l1,
                    "l2": sh_l[i2],
                    "out": s3,
                    "out_off": out_chan[i3],
                    "l3": l3,
                    "w_off": w_off[iw],
                },
                coef,
            )
        )
    return paths


@torch.no_grad()
def _check_tp(conv, paths, device):
    """Compare the extracted paths with the cuEquivariance convolution on random inputs."""
    gen = torch.Generator(device="cpu").manual_seed(1)
    d_in, d_sh, n_w = conv.irreps_in1.dim, conv.irreps_in2.dim, conv.weight_numel
    x = torch.randn(2, d_in, generator=gen, dtype=_DT)
    y = torch.randn(1, d_sh, generator=gen, dtype=_DT)
    w = torch.randn(1, n_w, generator=gen, dtype=_DT)
    edge_index = torch.tensor([[0], [1]], dtype=torch.int32, device=device)
    got = (
        conv(x.float().to(device), y.float().to(device), w.float().to(device), edge_index)[1]
        .to(_DT)
        .cpu()
    )
    blocks_in = {s: off for _, s, _, off in _blocks(conv.irreps_in1)}
    k_in, _ = _ir_layout(conv.irreps_in1)
    want = torch.zeros(conv.irreps_out.dim, dtype=_DT)
    out_pos = {}
    for (mul, s, ell, off), c in zip(
        _blocks(conv.irreps_out), _ir_layout(conv.irreps_out)[1], strict=True
    ):
        out_pos.setdefault(s, []).append((c, mul, ell, off))
    sh_off, off = [], 0
    for _, irrep in conv.irreps_in2.items:
        sh_off.append(off)
        off += 2 * irrep.ell + 1
    for p, coef in paths:
        l1, l2, l3, mul = p["l1"], p["l2"], p["l3"], p["mul"]
        x1 = x[0, blocks_in[p["in"]] :].narrow(0, 0, k_in[p["in"]] * (2 * l1 + 1))
        x1 = x1.reshape(k_in[p["in"]], 2 * l1 + 1)[p["in_off"] : p["in_off"] + mul]
        y2 = y[0, sh_off[l2] : sh_off[l2] + 2 * l2 + 1]
        ww = w[0, p["w_off"] : p["w_off"] + mul]
        msg = torch.einsum("ijk,ui,j,u->uk", coef, x1, y2, ww)
        for c, m, ell, o in out_pos[p["out"]]:
            if c == p["out_off"] and m == mul:
                want[o : o + mul * (2 * l3 + 1)] += msg.reshape(-1)
                break
        else:
            raise UnsupportedSevenNetConfig("tensor-product output block not found")
    err = (got - want).abs().max().item()
    if err > 1e-4 * max(want.abs().max().item(), 1.0):
        raise UnsupportedSevenNetConfig(f"tensor-product extraction mismatch ({err:.2e})")


@torch.no_grad()
def fold_sevennet(model, state=None) -> dict:
    """Return ``{"spec": ..., "tensors": ...}`` for a supported native SevenNet model.

    Parameters
    ----------
    model : SevenNetModel
        Native model providing the structure (and, by default, the parameter values).
    state : mapping of str to torch.Tensor or None, optional
        Parameter and buffer values by ``named_parameters``/``named_buffers`` name,
        used in place of the model's own tensors for the duration of the fold.

    Returns
    -------
    dict
        Engine spec and fp64 CPU tensors.

    Raises
    ------
    UnsupportedSevenNetConfig
        If the configuration or a module's structure has no CuTe engine route.
    """
    if state is None:
        return _fold(model)
    return torch.func.functional_call(
        _FoldCall(model), {f"model.{k}": v for k, v in state.items()}, (), strict=False
    )


class _FoldCall(torch.nn.Module):
    """Run the fold under ``torch.func.functional_call`` so every module and parameter
    access inside it sees the supplied state."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self):
        return _fold(self.model)


def _fold(model) -> dict:
    config = model.config
    reason = unsupported_reason(config)
    if reason is not None:
        raise UnsupportedSevenNetConfig(reason)
    device = next(model.parameters()).device
    group = model.cueq_config.group
    tasks = tuple(config.task_names) or ("default",)
    n_modal = len(tasks)
    multimodal = config.is_multimodal
    tensors: dict[str, torch.Tensor] = {}
    spec: dict = {
        "modal_map": {name: i for i, name in enumerate(tasks)},
        "n_species": _NUM_ELEMENTS,
        "layers": [],
    }

    # ---- edge embedding: Bessel x XPLOR, spherical harmonics ----
    basis = model.radial_embedding.basis
    spec["cutoff"] = float(config.cutoff)
    spec["cutoff_kind"] = config.cutoff_function.kind
    spec["cutoff_order"] = int(config.cutoff_function.order)
    spec["cutoff_on"] = (
        float(config.cutoff_function.onset) if config.cutoff_function.kind == "xplor" else None
    )
    spec["bessel_prefactor"] = float(basis.prefactor)
    tensors["bessel_coeffs"] = basis.frequencies.detach().to(_DT).cpu()
    _check_radial(model.radial_embedding, spec, tensors["bessel_coeffs"], device)
    spec["lmax"] = config.lmax_edge
    for ell, (exps, coef) in enumerate(_sh_polynomials(config.lmax_edge)):
        tensors[f"sh{ell}_exps"] = exps
        tensors[f"sh{ell}_coef"] = coef

    # ---- species embedding (by atomic number) ----
    numbers = [int(z) for z in config.atomic_numbers if int(z) > 0]  # 0 is a padding row
    species = model.species_lookup(torch.tensor(numbers, dtype=torch.int32, device=device))
    rows = model.node_embedding(species).to(_DT).cpu()
    x0 = torch.zeros(_NUM_ELEMENTS, rows.shape[1], dtype=_DT)
    x0[numbers] = rows
    tensors["x0_table"] = x0

    for t, block in enumerate(model.interactions):
        layer: dict = {}
        lin1, lin2, conv, gate = (
            block.self_interaction_1,
            block.self_interaction_2,
            block.convolution,
            block.gate,
        )
        irreps_x = block.self_connection_intro.irreps_in
        irreps_y = gate.irreps_in
        layer["x"] = _ir_layout(irreps_x)[0]
        layer["x1"] = _ir_layout(lin1.irreps_out)[0]
        layer["y"] = _ir_layout(irreps_y)[0]
        if layer["x1"] != layer["x"]:
            raise UnsupportedSevenNetConfig("self-interaction 1 must keep the node irreps")

        # Lin1, task rows as a per-task bias on 0e
        w = _dense_to_ir_weights(
            _linear_dense(lin1, lin1.irreps_in.dim, device),
            lin1.irreps_in,
            lin1.irreps_out,
            f"lin1_{t}",
        )
        for s, wt in w.items():
            if s == "0e":
                k = layer["x"]["0e"]
                tensors[f"L{t}.lin1.0e"] = wt[:k]
                tensors[f"L{t}.lin1.bias"] = _task_rows(
                    wt[k:], n_modal, block.use_modal_self_inter_intro
                )
            else:
                tensors[f"L{t}.lin1.{s}"] = wt

        # self-connection, by atomic number
        sci = block.self_connection_intro
        din = irreps_x.dim
        per_z: dict[str, list] = {}
        if block.is_species_self_connection:
            mats = _species_dense(sci, din, irreps_y.dim, species, device)
        else:
            mats = [_linear_dense(sci, din, device)] * len(numbers)
        for z, mz in zip(numbers, mats, strict=True):
            for s, wt in _dense_to_ir_weights(mz, irreps_x, irreps_y, f"sc_{t}_{z}").items():
                per_z.setdefault(s, {})[z] = wt
        for s, by_z in per_z.items():
            first = next(iter(by_z.values()))
            table = torch.zeros(_NUM_ELEMENTS, *first.shape, dtype=_DT)
            for z, wt in by_z.items():
                table[z] = wt
            tensors[f"L{t}.sc.{s}"] = table

        # radial MLP + tensor product: path normalization and the denominator go into the last layer
        mlp = block.weight_nn
        layers = [mlp.layer0, mlp.layer1, mlp.layer2]
        if len(list(mlp.children())) != 3 or [lay.h_out for lay in layers[:2]] != [64, 64]:
            raise UnsupportedSevenNetConfig("radial MLP must be [basis, 64, 64, W]")
        for lay in layers[:2]:
            if lay.act is None:
                raise UnsupportedSevenNetConfig("radial MLP hidden layers need activations")
        if layers[2].act is not None:
            raise UnsupportedSevenNetConfig("radial MLP output layer must be linear")
        from nvalchemi_models.nn._o3.nonlinear import _SILU_NORMALIZE2MOM

        cst = float(_SILU_NORMALIZE2MOM)
        w0 = layers[0].weight.detach().to(_DT).cpu() / math.sqrt(layers[0].h_in * layers[0].var_in)
        w1 = (
            cst
            * layers[1].weight.detach().to(_DT).cpu()
            / math.sqrt(layers[1].h_in * layers[1].var_in)
        )
        w2 = (
            cst
            * layers[2].weight.detach().to(_DT).cpu()
            / math.sqrt(layers[2].h_in * layers[2].var_in / layers[2].var_out)
        )
        _check_mlp(mlp, w0, w1, w2, device)
        w2 = w2 / float(block.denominator.detach().double().item())
        raw_paths = _tp_paths(conv, group)
        _check_tp(conv, raw_paths, device)
        layer["mid"] = _ir_layout(conv.irreps_out)[0]
        col_scale = torch.ones(w2.shape[1], dtype=_DT)
        paths = []
        for p, coef in raw_paths:
            key = f"cg_{p['l1']}_{p['l2']}_{p['l3']}"
            if key not in tensors:
                tensors[key] = coef / coef.norm()
            ref = tensors[key]
            alpha = float((coef * ref).sum() / (ref * ref).sum())
            if (coef - alpha * ref).abs().max().item() > 1e-12 * max(coef.abs().max().item(), 1.0):
                raise UnsupportedSevenNetConfig(f"{key}: path coefficients are not proportional")
            col_scale[p["w_off"] : p["w_off"] + p["mul"]] = alpha
            paths.append(p)
        tensors[f"L{t}.mlp.w0"] = w0
        tensors[f"L{t}.mlp.w1"] = w1
        tensors[f"L{t}.mlp.w2"] = w2 * col_scale
        layer["paths"] = paths
        layer["n_w"] = w2.shape[1]

        # Lin2, task rows as a per-task bias on 0e
        w = _dense_to_ir_weights(
            _linear_dense(lin2, lin2.irreps_in.dim, device),
            _with_tasks(conv.irreps_out, lin2),
            irreps_y,
            f"lin2_{t}",
        )
        for s, wt in w.items():
            if s == "0e":
                k = layer["mid"].get("0e", 0)
                tensors[f"L{t}.lin2.0e"] = wt[:k]
                tensors[f"L{t}.lin2.bias"] = _task_rows(
                    wt[k:], n_modal, block.use_modal_self_inter_outro
                )
            else:
                tensors[f"L{t}.lin2.{s}"] = wt
        if f"L{t}.lin2.bias" not in tensors:
            raise UnsupportedSevenNetConfig("self-interaction 2 must produce 0e outputs")

        _gate_spec(gate, layer)
        layer["x_next"] = _ir_layout(gate.irreps_out)[0]
        _check_gate(gate, layer, device)
        spec["layers"].append(layer)

    # readout: two linears without an activation between them, one vector plus a task constant
    r1, r2 = model.energy_readout_hidden, model.energy_readout
    m1 = _linear_dense(r1, r1.irreps_in.dim, device)
    m2 = _linear_dense(r2, r2.irreps_in.dim, device)
    readout = m1 @ m2
    k = spec["layers"][-1]["x_next"].get("0e", 0)
    if spec["layers"][-1]["x_next"] != {"0e": k} or readout.shape[1] != 1:
        raise UnsupportedSevenNetConfig("the last interaction must produce scalars only")
    tensors["readout.w"] = readout[:k, 0].contiguous()
    tensors["readout.modal"] = _task_rows(readout[k:], n_modal, config.use_modal_output_block)[
        :, 0
    ].contiguous()

    # atomic calibration: E_atom = scale[Z] * e + shift[task, Z]
    scale, shift = _energy_head(model, numbers, n_modal, multimodal, device)
    tensors["scale"], tensors["shift"] = scale, shift
    for layer in spec["layers"]:
        for key in ("x", "y", "mid", "x_next"):
            if any(k % _CHANNEL_TILE for k in layer[key].values()):
                raise UnsupportedSevenNetConfig(
                    f"irrep channel counts must be divisible by {_CHANNEL_TILE}"
                )
    spec["n_layers"] = len(spec["layers"])
    return {"spec": spec, "tensors": {k: v.contiguous() for k, v in tensors.items()}}


def _with_tasks(irreps, linear):
    """Conv output irreps plus the task channels a modal Lin2 appends (same flat layout as its input)."""
    from nvalchemi_models.nn._o3.irreps import Irreps

    extra = linear.irreps_in.dim - irreps.dim
    if extra == 0:
        return irreps
    return Irreps([*irreps.items, *Irreps.parse(f"{extra}x0e").items])


def _task_rows(rows, n_modal, enabled):
    """Per-task bias rows ``[n_modal, K]`` (zeros when the block takes no task features)."""
    if not enabled:
        if rows.shape[0]:
            raise UnsupportedSevenNetConfig("unexpected task rows")
        return torch.zeros(n_modal, *rows.shape[1:], dtype=_DT)
    if rows.shape[0] != n_modal:
        raise UnsupportedSevenNetConfig("task rows do not match the task count")
    return rows


def _gate_spec(gate, layer):
    """Scalars (per parity) are the first channels of their ir in y; gates follow in one ir."""
    sc_k = _ir_layout(gate.irreps_scalars)[0]
    gate_irs = {_ir_str(irrep) for _, irrep in gate.irreps_gates.items}
    if len(gate_irs) > 1:
        raise UnsupportedSevenNetConfig("gates must share one irrep")
    gates_ir = next(iter(gate_irs)) if gate_irs else None
    gated, goff = [], sc_k.get(gates_ir, 0)
    for mul, irrep in gate.irreps_gated.items:
        gated.append({"ir": _ir_str(irrep), "mul": mul, "gate_off": goff})
        goff += mul
    acts = {}
    for (_, irrep), (_, _, fn, cst) in zip(
        gate.irreps_scalars.items, gate._scalar_info, strict=True
    ):
        acts[_ir_str(irrep)] = {"fn": fn.__name__, "cst": float(cst)}
    if gated:
        layer["gate_act"] = {"fn": gate._act_gate.__name__, "cst": float(gate._gate_cst)}
    for a in [*acts.values(), *([layer["gate_act"]] if gated else [])]:
        if a["fn"] not in ("silu", "tanh"):
            raise UnsupportedSevenNetConfig(f"unsupported gate activation {a['fn']}")
    layer["scalars"] = sc_k
    layer["scalar_acts"] = acts
    layer["gates_ir"] = gates_ir
    layer["gated"] = gated


def _act(fn):
    return {"silu": torch.nn.functional.silu, "tanh": torch.tanh}[fn]


@torch.no_grad()
def _check_gate(gate, layer, device):
    """Compare the gate spec (applied in the ir-dict layout) with the native gate."""
    gen = torch.Generator().manual_seed(2)
    irreps = gate.irreps_in
    y = torch.randn(3, irreps.dim, generator=gen, dtype=_DT)
    got = gate(y.float().to(device)).to(_DT).cpu()
    yd = _flat_to_dict(y, irreps)
    out = {}
    for s, k in layer["scalars"].items():
        a = layer["scalar_acts"][s]
        out[s] = a["cst"] * _act(a["fn"])(yd[s][..., :k])
    if layer["gated"]:
        ga = layer["gate_act"]
        gates = ga["cst"] * _act(ga["fn"])(
            yd[layer["gates_ir"]][..., layer["scalars"].get(layer["gates_ir"], 0) :]
        )
        off = 0
        for g in layer["gated"]:
            out[g["ir"]] = yd[g["ir"]] * gates[..., off : off + g["mul"]]
            off += g["mul"]
    want = _flat_to_dict(got, gate.irreps_out)
    for s, v in want.items():
        if s not in out or (out[s] - v).abs().max().item() > 1e-5 * max(v.abs().max().item(), 1.0):
            raise UnsupportedSevenNetConfig("gate layout mismatch")


def _flat_to_dict(x, irreps):
    k_of, _ = _ir_layout(irreps)
    parts = {s: [] for s in k_of}
    for mul, s, ell, off in _blocks(irreps):
        d = 2 * ell + 1
        parts[s].append(x[:, off : off + mul * d].reshape(-1, mul, d).transpose(1, 2))
    return {s: torch.cat(v, dim=2) for s, v in parts.items()}


@torch.no_grad()
def _check_radial(embedding, spec, coeffs, device):
    """Compare the engine's Bessel x cutoff-envelope formula with the native radial embedding."""
    r = torch.linspace(0.3, spec["cutoff"] * 1.05, 257, dtype=_DT)
    got = embedding(r.float().to(device))
    got = (got[0] if isinstance(got, tuple) else got).to(_DT).cpu()
    cr = coeffs[None, :] * r[:, None]
    bes = spec["bessel_prefactor"] * torch.sin(cr) / r[:, None]
    if spec["cutoff_kind"] == "polynomial":
        p, x = spec["cutoff_order"], r / spec["cutoff"]
        fc = (
            1.0
            - (p + 1.0) * (p + 2.0) / 2.0 * x**p
            + p * (p + 2.0) * x ** (p + 1)
            - p * (p + 1.0) / 2.0 * x ** (p + 2)
        )
    else:
        rc2, ron2, r2 = spec["cutoff"] ** 2, spec["cutoff_on"] ** 2, r * r
        fc = torch.where(
            r < spec["cutoff_on"],
            torch.ones_like(r),
            (rc2 - r2) ** 2 * (rc2 + 2 * r2 - 3 * ron2) / (rc2 - ron2) ** 3,
        )
    fc = torch.where(r < spec["cutoff"], fc, torch.zeros_like(fc))
    want = bes * fc[:, None]
    err = (got - want).abs().max().item()
    if err > 1e-5 * max(want.abs().max().item(), 1.0):
        raise UnsupportedSevenNetConfig(f"radial embedding mismatch ({err:.2e})")


@torch.no_grad()
def _check_mlp(mlp, w0, w1, w2, device):
    gen = torch.Generator().manual_seed(3)
    e = torch.randn(5, w0.shape[0], generator=gen, dtype=_DT)
    got = mlp(e.float().to(device)).to(_DT).cpu()
    silu = torch.nn.functional.silu
    want = silu(silu(e @ w0) @ w1) @ w2
    err = (got - want).abs().max().item()
    if err > 1e-4 * max(want.abs().max().item(), 1.0):
        raise UnsupportedSevenNetConfig(f"radial MLP mismatch ({err:.2e})")


@torch.no_grad()
def _energy_head(model, numbers, n_modal, multimodal, device):
    """Read the atomic calibration: E_atom = scale[Z] * e + shift[task, Z].

    The shift is read off the head with zero network energy; the scale is taken from
    the parameter (task-independent layouts only) and checked against a unit-energy probe.
    """
    head = model.energy_head
    z = torch.tensor(numbers, dtype=torch.int32, device=device)
    n = z.shape[0]
    batch = torch.zeros(n, dtype=torch.int32, device=device)
    ptr = torch.tensor([0, n], dtype=torch.int32, device=device)
    raw = head.scale.detach().to(_DT).cpu()
    scale = torch.zeros(_NUM_ELEMENTS, dtype=_DT)
    if head.scale_layout == "scalar":
        scale[numbers] = raw.reshape(-1)[0]
    elif head.scale_layout == "atomic_number":
        scale[numbers] = raw[numbers]
    else:
        raise UnsupportedSevenNetConfig("the CuTe route requires a task-independent energy scale")
    shift = torch.zeros(n_modal, _NUM_ELEMENTS, dtype=_DT)
    for task in range(n_modal):
        task_index = torch.tensor(task, dtype=torch.int32, device=device) if multimodal else None
        e0, _ = head.atomic_and_total_energy(
            torch.zeros(n, device=device), z, batch, batch_ptr=ptr, task_index=task_index
        )
        e1, _ = head.atomic_and_total_energy(
            torch.ones(n, device=device), z, batch, batch_ptr=ptr, task_index=task_index
        )
        e0, e1 = e0.to(_DT).cpu(), e1.to(_DT).cpu()
        shift[task, numbers] = e0
        tol = 1e-6 * (e0.abs() + scale[numbers].abs() + 1.0)
        if bool(((e1 - e0 - scale[numbers]).abs() > tol).any()):
            raise UnsupportedSevenNetConfig("atomic energy calibration is not affine per element")
    return scale, shift
