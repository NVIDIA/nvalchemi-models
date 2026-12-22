# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SevenNet energy and per-edge energy gradients from CuTe DSL kernels.

All per-edge work (geometry, radial MLP activations and splits, convolutions, per-edge
gradient assembly) runs in CuTe DSL kernels; node-level linears, self-connection and the
gate run in torch (cuBLAS fp32) and small CuTe kernels. The engine is inference-only: it
returns per-structure and per-atom energies and dE/d(edge vector) in one call.

Modes, chosen from the graph: per-edge kernels below ``pair_min_edges`` edges, lean pair
kernels above, and chunked lean mode (spatial node chunks, bounded memory) for systems
whose buffers would not fit or would overflow 32-bit indexing. A repeated neighbor list is
replayed from a CUDA Graph when a second copy of the call's working memory fits.

``precision='accurate'`` forms edge geometry from fp64 edge vectors, gives pairs shorter
than ``precise_r`` fp64 radial weights, and accumulates per-edge gradients in fp64; it
removes the worst-case force errors at near-collision bonds for a few percent more time.
"""

from dataclasses import replace

import numpy as np
import torch

from ..._kernels._compilation import run_compiled
from .graph import Graph
from .layout import build_layouts


def _architecture_digest(spec, tensors):
    """Fingerprint of everything the kernels bake in: the spec (layouts, paths, gate constants, radial
    constants) and the spherical-harmonic, Bessel and Clebsch-Gordan coefficients."""
    import hashlib

    h = hashlib.sha256(repr(spec).encode())
    for k in sorted(tensors):
        if k.startswith(("sh", "cg_")) or k == "bessel_coeffs":
            h.update(k.encode())
            h.update(
                (tensors[k].detach().to("cpu", torch.float64) + 0.0).numpy().tobytes()
            )  # -0.0 == 0.0
    return h.hexdigest()


class Blocks:
    """Flat block-major buffer with per-irrep views [N, d, K]."""

    def __init__(self, blocks, dim, N, device, buf=None, zero=False):
        self.blocks, self.N = blocks, N
        if buf is None:
            buf = (torch.zeros if zero else torch.empty)(
                N * dim, device=device, dtype=torch.float32
            )
        self.buf = buf
        self.v = {b.ir: buf[N * b.cum : N * (b.cum + b.d * b.K)].view(N, b.d, b.K) for b in blocks}


class _EngineBase:
    """Weights, layouts and the per-layer convolution kernels shared by every FastEngine mode."""

    def __init__(self, bundle, device):
        self.spec, T = bundle["spec"], bundle["tensors"]
        self.device = device
        f64 = {"shift", "scale", "readout.w", "readout.modal"}
        self.T = {
            k: (
                v.to(device, torch.float64 if k in f64 else torch.float32)
                if v.is_floating_point()
                else v.to(device)
            )
            for k, v in T.items()
        }
        self.layouts = build_layouts(self.spec, T)
        self.arch = _architecture_digest(self.spec, T)
        self.lmax = self.spec["lmax"]
        for lay in self.layouts:
            w2 = self.T[f"L{lay.t}.mlp.w2"][:, lay.w2_perm.to(device)].contiguous()
            self.T[f"L{lay.t}.mlp.w3"] = w2
        self._kernels = {}
        self.conv = "v4"

    def _conv_key(self, kind, t, need, indirect):
        return (
            kind,
            t,
            need,
            self.conv if kind == "bwd" else None,
            getattr(self, "sb_tpb", 16) if kind == "bwd" else None,
            indirect,
        )

    def _kern(self, kind, t, need=True, *, indirect=False):
        """Per-layer convolution kernels: forward (conv2, per edge; ``indirect`` reads the radial rows
        of an edge through a row index), backward per edge (v4) or per pair (v7)."""
        key = self._conv_key(kind, t, need, indirect)
        if key not in self._kernels:
            lay = self.layouts[t]
            from ..._kernels import conv2 as K3
            from ..._kernels import conv_fwd as KF

            if kind == "bwd" and self.conv == "v7":
                from ..._kernels.conv_bwd_pair import make_conv_bwd_pair

                fn, chunks, nw = make_conv_bwd_pair(lay, need, 8)
                self.T[f"L{t}.wfb"], self.T[f"L{t}.winvb"] = KF.pack_unit_weights(
                    self.T[f"L{t}.mlp.w3"], chunks, nw
                )
            elif kind == "bwd":
                from ..._kernels.conv_bwd_slice import make_conv_bwd_slice

                fn, chunks, nw = make_conv_bwd_slice(lay, need, 8, TPB=getattr(self, "sb_tpb", 16))
                self.T[f"L{t}.wfb"], self.T[f"L{t}.winvb"] = KF.pack_unit_weights(
                    self.T[f"L{t}.mlp.w3"], chunks, nw
                )
            else:
                fn, chunks, slots = K3.make_conv_fwd(lay, 4, indirect=indirect, chunking="slice")
                # both loaders use the same packs, and existing captures may still reference them
                if f"L{t}.wf" not in self.T:
                    self.T[f"L{t}.wf"], self.T[f"L{t}.winv"] = KF.pack_unit_weights(
                        self.T[f"L{t}.mlp.w3"], chunks, 4
                    )
                    self.T[f"L{t}.slots"] = slots.to(self.device)
            self._kernels[key] = [fn, None]
        return self._kernels[key]

    def _launch(self, kind, t, args, need=True, *, indirect=False):
        key = (self.arch, "conv", *self._conv_key(kind, t, need, indirect))
        run_compiled(self._kern(kind, t, need, indirect=indirect), args, key)


class EdgeFrame:
    """The operator's call around the engine: edge vectors (engine convention, ``pos[src] - pos[dst]``)
    and cell volumes in; energies [B], atomic energies [N] and dE/d(edge vector) [E, 3] out.

    A frame names its per-call inputs (``live``, copied into a capture's buffers on replay), forms the
    edge vectors a plan is built and checked from (``vectors``) and runs the GPU work of one call from
    a plan (``run``: no host synchronization, so it can be captured). ``key`` tells captures of
    different frames on one plan apart; ``owned`` returns a frame that keeps no caller tensors other
    than its ``live`` inputs, for a capture that outlives the call."""

    key = "edges"

    def __init__(self, edge_vec, volume):
        self.live = (edge_vec, volume)

    def vectors(self):
        return self.live[0]

    def owned(self):
        return self

    def run(self, engine, plan, edge_vec, volume):
        return engine._fast(plan, edge_vec, volume)


def _split_out(h, hp):
    """Split-kernel outputs: BF16x6 rows are written as bf16 elements into the int32 operand buffers."""
    if h.shape[-1] == 192:
        return h.view(torch.bfloat16), hp.view(torch.bfloat16)
    return h, hp


class FastEngine(_EngineBase):
    def __init__(
        self,
        bundle,
        device="cuda",
        pair_min_edges=None,
        cuda_graph=True,
        max_graphs=4,
        radial_precision=None,
        precision="fast",
        lean_mode=None,
        chunk_atoms=0,
        chunked_lean=None,
        precise_r=2.0,
        radial_table=None,
        table_tol=1e-7,
    ):
        """bundle: {'spec', 'tensors'} from bundle.fold_sevennet. lean_mode ('full' | 'layer' | 'off'),
        chunk_atoms (> 0: node-chunked per-edge mode) and chunked_lean (True / False) override the automatic
        mode choice (testing)."""
        super().__init__(bundle, device)
        self.bwd_mode = "lean"
        self.cuda_graph = cuda_graph  # replay repeated topologies from a captured CUDA Graph
        self.max_graphs = max_graphs  # kept captures (each holds its intermediates)
        self._graphs = {}
        self._last_use = None  # event after the last call's use of the shared buffers
        self.graph_max_edges = 1_000_000
        # node rows up to which the linears and self-connections use the split-K kernels (16-row tiles,
        # four K groups per CTA): few rows leave the 64-row tiles' GPU mostly idle. The transposed Lin2
        # (inputs of 32 or 64 channels, little to split) only gains on fewer rows. Measured on H100.
        self.lin_split_rows = 384
        self.lin_split_rows_t = 128
        # lean backward: one pair tile per CTA while tiles × chunks stay within this many CTAs
        self.seed_cache_floats = 1 << 21  # readout seeds kept with a plan up to this size (8 MB)
        self.lean_tpb1_ctas = 2 * torch.cuda.get_device_properties(device).multi_processor_count
        self._bwd_chunks = {}
        self.lean_chunk_bytes = 4 << 30  # layered-mode backward chunk
        self.lean_force = lean_mode
        self.chunk_atoms = int(chunk_atoms)
        self.clean_force = None if chunked_lean is None else ("1" if chunked_lean else "0")
        self.atoms_per_block = 0  # conv node-block size; 0 = per-mode default
        # receivers are visited along a space-filling curve from this many edges on (None: row order);
        # below it the working set fits the L2 cache and the order does not matter
        self.spatial_min_edges = 100_000
        self.fused_mlp = True  # radial MLP of every layer in one kernel (kernels/radial_mlp.py)
        self.sc_cache_bytes = (
            1 << 30
        )  # per-tile self-connection weights kept with a plan up to this size
        self.precision = precision
        if self.precision not in ("fast", "accurate"):
            raise ValueError(f"precision must be 'fast' or 'accurate', not {self.precision!r}")
        self.accurate = self.precision == "accurate"
        self.pair_min_edges = (
            0 if self.accurate else int(12_000 if pair_min_edges is None else pair_min_edges)
        )  # below: per-edge backward
        # lean modes compute radial weights with the CUTLASS Hopper GEMM (kernels/radial_gemm.py)
        self.radial_gemm = torch.cuda.get_device_capability(device)[0] == 9
        self._rg = {}
        # radial GEMM: 'fp16x3' (default), 'bf16x6' (tensor cores, both with a ~1e-7 accumulation bias),
        # 'fp32' (cuBLAS fp32 from fp32 h2 rows) or 'fp64' (fp64 GEMM); 'accurate' defaults to 'fp32'
        self.radial_precision = radial_precision or "fp16x3"
        if self.radial_precision not in ("fp16x3", "bf16x6", "fp32", "fp64"):
            raise ValueError(f"unknown radial_precision {self.radial_precision!r}")
        if self.accurate:
            if self.radial_precision in ("fp32", "fp64"):
                self.radial_gemm = True  # the fp32/fp64 radial GEMMs are cuBLAS calls, on any GPU
        # int32 words per operand row: fp16x3 [lo|hi|hi], bf16x6 six bf16 pieces, fp32 / fp64 the h2 row
        self.rg_hw = {"fp16x3": 96, "bf16x6": 192, "fp32": 64, "fp64": 128}[self.radial_precision]
        from ..._kernels.conv_fwd import BWD_GR64

        self.gr64 = self.accurate or BWD_GR64  # per-edge ∂E/∂r accumulated in fp64
        self.mlp64 = self.accurate and self.radial_precision in (
            "fp32",
            "fp64",
        )  # every pair from the fp64 MLP
        # accurate mode with tensor-core radial weights: pairs shorter than precise_r get fp64 MLP + GEMM rows
        self.precise_r = float(precise_r) if (self.accurate and not self.mlp64) else 0.0
        self.fr_dtype = torch.float64 if self.gr64 else torch.float32  # per-edge (∂E/∂r, ∂E/∂û)
        self.g_dtype = (
            torch.float64 if self.accurate else torch.float32
        )  # per-edge dE/d(edge vector)
        if self.accurate:  # fp64 copies of the radial MLP for the accurate path
            b = bundle["tensors"]
            from ..._kernels.radial_gemm import column_exponents

            self.W64 = {
                "w0cat": torch.cat([b[f"L{t}.mlp.w0"] for t in range(len(self.layouts))], 1)
                .double()
                .to(device)
            }
            for lay in self.layouts:
                t = lay.t
                self.W64[f"w1_{t}"] = b[f"L{t}.mlp.w1"].double().to(device)
                w3 = b[f"L{t}.mlp.w2"].double().to(device)[:, lay.w2_perm.to(device)]
                self.W64[f"w3s_{t}"] = (
                    w3 * torch.pow(2.0, -column_exponents(self.T[f"L{t}.mlp.w3"]))[None, :]
                ).contiguous()
                self.W64[f"w3_{t}"] = (
                    w3.contiguous()
                )  # unscaled: radial weights of kernels/radial.py
        T = self.T
        nl = len(self.layouts)
        # radial weights from cubic Hermite tables inside the lean kernels (radial_table.py): fast precision
        self.tables = None
        if radial_table is None:
            radial_table = not self.accurate
        if radial_table and not self.accurate:
            from .radial_table import TableSet, build_radial_tables

            self.tables = TableSet(
                build_radial_tables(
                    self.spec, bundle["tensors"], self.layouts, device, tol=table_tol
                )
            )
            worst = max(tb.max_error for tb in self.tables.tables)
            if worst > table_tol:
                import warnings

                warnings.warn(
                    f"radial tables reach {worst:.2e} of the weight scale, above the requested "
                    f"{table_tol:.0e} (interval cap reached)",
                    stacklevel=2,
                )
            # table-mode pair kernels beat the per-edge kernels on small graphs too once the call
            # replays from a CUDA Graph (Si 216 atoms: 2.75 vs 3.56 ms; 64 atoms: 2.35 vs 2.68)
            if pair_min_edges is None:
                self.pair_min_edges = 0
        self.W0cat = torch.cat([T[f"L{t}.mlp.w0"] for t in range(nl)], 1).contiguous()  # [8, 64*nl]
        self._edge = {}
        # block-diagonal linears (one launch each): Lin1, Lin2 and their transposes
        from ..._kernels import linear as KL

        self._lin = {}
        self._lin_s = {}  # the split-K variants for few rows (lin_split_rows)
        for lay in self.layouts:
            t = lay.t
            w1 = {b.ir: T[f"L{t}.lin1.{b.ir}"] for b in lay.x}
            w2 = {b.ir: T[f"L{t}.lin2.{b.ir}"] for b in lay.y if f"L{t}.lin2.{b.ir}" in T}
            w2g = self._lin2_scaled(lay, w2)
            plans = {
                "lin1": KL.make_plan(lay.x, lay.x, w1, bias={"0e": T[f"L{t}.lin1.bias"]}),
                "lin2": KL.make_plan(lay.mid, lay.y, w2, bias={"0e": T[f"L{t}.lin2.bias"]}),
                "lin2T": KL.make_plan(lay.y, lay.mid, w2, transpose=True),
                "lin1T": KL.make_plan(lay.x, lay.x, w1, transpose=True),
                # lean modes with the GEMM radial path: weight columns carry a 2^-s factor (radial_gemm)
                "lin2g": KL.make_plan(lay.mid, lay.y, w2g, bias={"0e": T[f"L{t}.lin2.bias"]}),
                "lin2Tg": KL.make_plan(lay.y, lay.mid, w2g, transpose=True),
            }
            for name, (plan, B) in plans.items():
                self._lin[(name, t)] = [plan, B, [KL.make_linear(plan), None]]
                self._lin_s[(name, t)] = [KL.make_linear_split(plan), None]
            self._lin_missing_y = [b.ir for b in lay.y if b.ir not in w2] if t == 0 else None
        # self-connection: one launch per layer and direction over species-homogeneous atom tiles
        self._sc_lin = {}
        self._sc_lin_s = {}
        for lay in self.layouts:
            t = lay.t
            xirs = {b.ir for b in lay.x}
            w = {
                b.ir: T[f"L{t}.sc.{b.ir}"] for b in lay.y if f"L{t}.sc.{b.ir}" in T and b.ir in xirs
            }
            if not w:
                continue
            fwd = KL.make_species_plan(lay.x, lay.y, w)
            bwd = KL.make_species_plan(lay.y, lay.x, w, transpose=True)
            self._sc_lin[t] = (
                (fwd, [KL.make_linear(fwd, species=True), None]),
                (bwd, [KL.make_linear(bwd, species=True), None]),
            )
            self._sc_lin_s[t] = (
                [KL.make_linear_split(fwd, species=True), None],
                [KL.make_linear_split(bwd, species=True), None],
            )

    def _lin2_scaled(self, lay, w2):
        """Lin2 weights whose input rows (message channels) are multiplied by 2^s of the radial weight
        column feeding that channel, so lean kernels can consume unscaled GEMM outputs (exact)."""
        from ..._kernels.radial_gemm import column_exponents

        sc = torch.pow(2.0, column_exponents(self.T[f"L{lay.t}.mlp.w3"])).float()
        mid_sc = {
            b.ir: torch.full((b.K,), float("nan"), device=sc.device, dtype=torch.float32)
            for b in lay.mid
        }
        for g in lay.groups:
            for i, p in enumerate(g.paths):
                ir = lay.mid[p.out_block].ir
                mid_sc[ir][p.out_off : p.out_off + g.mul] = sc[
                    g.col0 + i * g.mul : g.col0 + (i + 1) * g.mul
                ]
        for ir, v in mid_sc.items():
            if torch.isnan(v).any():
                raise ValueError(f"message channel without a radial column in {ir}")
        return {ir: (w * mid_sc[ir][:, None]).contiguous() for ir, w in w2.items()}

    def _linear(self, name, t, x, out, modal, N, rows=None):
        """rows = (Nr, Nin, Nout, in0, out0) applies the linear to a node range (chunked mode)."""
        from ..._kernels.linear import BM, SBM

        plan, B, entry = self._lin[(name, t)]
        Nr, Nin, Nout, in0, out0 = rows or (N, N, N, 0, 0)
        site = "linear"
        if Nr <= (self.lin_split_rows_t if name in ("lin2T", "lin2Tg") else self.lin_split_rows):
            entry, site = self._lin_s[(name, t)], "linear_split"
        work = plan.tiles(Nr, x.device, SBM if site == "linear_split" else BM)
        run_compiled(
            entry,
            [work, x, plan.W, B, modal, out, Nr, Nin, Nout, in0, out0, work.shape[0]],
            (self.arch, site, name, t),
        )

    def _ek(self, name, *args):
        from ..._kernels import edge as KE

        if name not in self._edge:
            fn = {
                "prep": lambda: KE.make_edge_prep(self.T, self.spec),
                "prep_pair": lambda: KE.make_edge_prep_pair(self.T, self.spec),
                "grad_pair": KE.make_edge_grad_pair,
                "locate": lambda: KE.make_table_locate(len(self.layouts)),
                "act": KE.make_mlp_act,
                "split": KE.make_mlp_split,
                "split_pair_rows": KE.make_mlp_split,
                "split3": KE.make_mlp_split3,
                "split6": KE.make_mlp_split6,
                "prep64": lambda: KE.make_edge_prep64(self.T, self.spec),
                "grad64": lambda: KE.make_edge_grad(True),
                "grad": KE.make_edge_grad,
            }[name]()
            self._edge[name] = [fn, None]
        run_compiled(self._edge[name], args, (self.arch, "edge", name))

    # ---- self-connection as one batched GEMM per irrep over species-homogeneous atom tiles ----
    TA = 32

    def _sc_plan(self, Z, sp):
        """Node space is padded so every species segment is a whole number of TA-row tiles."""
        tz = []
        for z, a, b in sp:
            if (b - a) % self.TA:
                raise RuntimeError("species segment is not a whole number of tiles")
            tz += [z] * ((b - a) // self.TA)
        self._sc_tz = torch.tensor(tz, device=Z.device)
        self._sc_nt = len(tz)
        self._sc_tz_list = tz
        self._sc_w = {}

    def _sc_weights(self, key):
        if key not in self._sc_w:
            self._sc_w[key] = self.T[key][self._sc_tz]  # [tiles, Kin, Kout]
        return self._sc_w[key]

    def _sc_tables(self, device, split=False):
        """Self-connection work tables of every layer and direction for the current atom tiles
        (``self._sc_tz``), formed on the device from the plans' per-tile templates: no host data.
        Each table starts 16-byte aligned (tables are padded to whole multiples of 4 items per tile).
        split: the tables of the split-K kernels (16-row tiles); keys are (layer, back, split)."""
        from ..._kernels.linear import BM, SBM

        stacks = getattr(self, "_sc_stack", None)
        if stacks is None:
            stacks = self._sc_stack = {}
        st = stacks.get(split)
        if st is None or st["device"] != device:
            keys, rows, k0, kpad = [], [], 0, 0
            cols = {"tab_k0": [], "tab_kpad": [], "tab_k": []}
            for t, dirs in self._sc_lin.items():
                for back, (plan, _) in ((False, dirs[0]), (True, dirs[1])):
                    tm = plan.template(SBM if split else BM)
                    K = tm.shape[0]
                    keys.append(((t, back, split), K, kpad))
                    rows.append(tm)
                    cols["tab_k0"] += [k0] * K
                    cols["tab_kpad"] += [kpad] * K
                    cols["tab_k"] += [K] * K
                    k0 += K
                    kpad += K + (-K) % 4
            if not rows:
                return {}
            i64 = dict(dtype=torch.long, device=device)
            tm = torch.from_numpy(np.concatenate(rows)).to(**i64)
            st = dict(
                device=device,
                keys=keys,
                total=kpad,
                tm=tm,
                local=torch.arange(k0, **i64) - torch.tensor(cols["tab_k0"], **i64),
                kpad=torch.tensor(cols["tab_kpad"], **i64),
                k=torch.tensor(cols["tab_k"], **i64),
            )
            stacks[split] = st
        tz = self._sc_tz.long()
        T = tz.shape[0]
        j = torch.arange(T, device=device)[:, None]
        tm = st["tm"]
        shift = j * tm[None, :, 4]
        vals = torch.stack(
            [
                tm[None, :, 0].expand_as(shift),
                tm[None, :, 1] + shift,
                tm[None, :, 2].expand_as(shift),
                tm[None, :, 3] + shift,
                tz[:, None].expand_as(shift),
            ],
            -1,
        ).to(torch.int32)
        where = T * st["kpad"][None] + j * st["k"][None] + st["local"][None]
        flat = torch.empty(T * st["total"], 5, dtype=torch.int32, device=device)
        flat[where.view(-1)] = vals.view(-1, 5)
        return {key: flat[T * o : T * (o + K)] for key, K, o in st["keys"]}

    def sc1(self, t, xbuf, ybuf, N, back=False):
        """Self-connection of layer t in one launch: ybuf += xbuf @ W_sc[species] over every irrep present in
        both (back=True: xbuf is dE/dy and ybuf dE/dx, with the transposed matrices)."""
        ent = self._sc_lin.get(t)
        if ent is None:
            return
        plan, entry = ent[1 if back else 0]
        split = N <= self.lin_split_rows
        if split:
            entry = self._sc_lin_s[t][1 if back else 0]
        keep = getattr(self, "_sc_keep", None)
        if keep is None:
            keep = {}
        if (t, back, split) not in keep:  # kept with the plan (and its CUDA Graph)
            keep.update(self._sc_tables(xbuf.device, split))
        work = keep[(t, back, split)]
        run_compiled(
            entry,
            [work, xbuf, plan.W, plan.W, work, ybuf, N, N, N, 0, 0, work.shape[0]],
            (self.arch, "sc1_split" if split else "sc1", t, back),
        )

    def sc(self, x, t, sp, ys):
        for s, yv in ys.items():
            key = f"L{t}.sc.{s}"
            if s not in x or key not in self.T:
                continue
            W = self._sc_weights(key)
            yv.view(self._sc_nt, -1, W.shape[2]).baddbmm_(
                x[s].reshape(self._sc_nt, -1, W.shape[1]), W
            )

    def sc_t(self, gy, t, gx, sp):
        for s, gv in gx.items():
            key = f"L{t}.sc.{s}"
            if s not in gy or key not in self.T:
                continue
            W = self._sc_weights(key)
            gv.view(self._sc_nt, -1, W.shape[1]).baddbmm_(
                gy[s].reshape(self._sc_nt, -1, W.shape[2]), W.transpose(1, 2)
            )

    # ---- self-connection grouped by species, for the chunked modes: a few launches per irrep and only
    #      transient memory (the tile-batched version materializes one weight matrix per 32-atom tile)
    @staticmethod
    def _sc_rows(segs, dev):
        rows = {}
        for z, a, b in segs:
            rows.setdefault(z, []).append(torch.arange(a, b, device=dev))
        return {z: torch.cat(v) for z, v in rows.items()}

    def sc_grouped(self, x, t, ys, rows):
        for s, yv in ys.items():
            key = f"L{t}.sc.{s}"
            if s not in x or key not in self.T:
                continue
            W = self.T[key]
            for z, r in rows.items():
                xz = x[s].index_select(0, r)
                yv.index_add_(
                    0, r, (xz.reshape(-1, W.shape[1]) @ W[z]).view(r.numel(), -1, W.shape[2])
                )

    def sc_t_grouped(self, gy, t, gx, rows):
        for s, gv in gx.items():
            key = f"L{t}.sc.{s}"
            if s not in gy or key not in self.T:
                continue
            W = self.T[key]
            for z, r in rows.items():
                gz = gy[s].index_select(0, r)
                gv.index_add_(
                    0, r, (gz.reshape(-1, W.shape[2]) @ W[z].T).view(r.numel(), -1, W.shape[1])
                )

    def _side_stream(self):
        if not hasattr(self, "_side"):
            self._side = torch.cuda.Stream()
        return self._side

    def _precise_cap(self, vec):
        """Capacity of the precise-pair set of a plan: pairs below precise_r now, with headroom (geometry may
        change between calls of one neighbor list)."""
        if not self.precise_r or vec.shape[0] == 0:
            return 0
        n = int((vec.norm(dim=1) < self.precise_r).sum())
        return min(vec.shape[0], max(64, 2 * n + 32))

    _ACT_MAX = (
        1 << 30
    )  # elements per activation launch: the count and its grid rounding stay in int32

    def _act(self, a, ap):
        """In place: a ← silu(a), ap ← silu'(a)·ap. The kernel counts elements in int32, and the
        activations of every layer of a large pair list (M x 64 x layers) can exceed that, so the
        launch is split by the actual element count."""
        a, ap = a.view(-1), ap.view(-1)
        for start in range(0, a.numel(), self._ACT_MAX):
            n = min(self._ACT_MAX, a.numel() - start)
            self._ek("act", a[start : start + n], ap[start : start + n], n)

    def _mlp_first(self, emb, demb, t=None):
        """First radial-MLP layer, activated, with its r-derivative: all layers (t=None) or layer t."""
        if self.mlp64:
            W0 = self.W64["w0cat"] if t is None else self.W64["w0cat"][:, 64 * t : 64 * (t + 1)]
            a, ap = emb.double() @ W0, demb.double() @ W0
            sg = torch.sigmoid(a)
            return a * sg, sg * (1 + a * (1 - sg)) * ap
        W0 = self.W0cat if t is None else self.W0cat[:, 64 * t : 64 * (t + 1)]
        A1, A1p = emb.float() @ W0, demb.float() @ W0
        self._act(A1, A1p)
        return A1, A1p

    def _w1(self, t):
        return self.W64[f"w1_{t}"] if self.mlp64 else self.T[f"L{t}.mlp.w1"]

    def _radial_mlp(self, emb, demb, H, Hp, M):
        """h2, h2′ operand rows of every layer for M pairs (or edges) in one kernel."""
        key = ("radial_mlp", H.shape[-1])
        if key not in self._edge:
            from ..._kernels.radial_mlp import make_radial_mlp

            nl = len(self.layouts)
            W0 = torch.stack([self.T[f"L{t}.mlp.w0"] for t in range(nl)]).float().contiguous()
            W1 = torch.stack([self.T[f"L{t}.mlp.w1"] for t in range(nl)]).float().contiguous()
            self._edge[key] = [make_radial_mlp(nl, H.shape[-1]), None, W0.view(-1), W1.view(-1)]
        ent = self._edge[key]
        run_compiled(
            ent,
            [emb.reshape(-1), demb.reshape(-1), ent[2], ent[3], H.view(-1), Hp.view(-1), M],
            (self.arch,) + key,
        )

    def _precise_set(self, emb, demb, r, k):
        """The k shortest pairs (static shape, no host sync) and their fp64 radial-MLP rows h2, h2' per layer."""
        if not self.precise_r or k <= 0:
            return None
        idx = torch.topk(r, k, largest=False, sorted=False).indices
        below = (
            r[idx] < self.precise_r
        )  # the capacity is headroom: only pairs below precise_r change
        e, d = emb[idx].double(), demb[idx].double()
        W0 = self.W64["w0cat"]
        a, ap = e @ W0, d @ W0
        sg = torch.sigmoid(a)
        h1, h1p = a * sg, sg * (1 + a * (1 - sg)) * ap
        rows = {}
        for t in range(len(self.layouts)):
            W1 = self.W64[f"w1_{t}"]
            a2, a2p = h1[:, 64 * t : 64 * (t + 1)] @ W1, h1p[:, 64 * t : 64 * (t + 1)] @ W1
            sg2 = torch.sigmoid(a2)
            rows[t] = (a2 * sg2, sg2 * (1 + a2 * (1 - sg2)) * a2p)
        return dict(idx=idx, below=below, rows=rows)

    def _precise_apply(self, t, W, Wp, P, deriv, pset, p0):
        """Replace the radial-weight rows of the precise pairs inside rows [p0, p0 + P) by fp64-GEMM values
        (a masked delta, so pairs outside the range and repeated clamped indices add exact zeros)."""
        idx = pset["idx"]
        loc = idx - p0
        m = ((loc >= 0) & (loc < P) & pset["below"]).unsqueeze(1)
        locc = loc.clamp(0, max(P - 1, 0))
        # the GEMM paths keep the 2^-s column scale in W (folded into Lin2); kernels/radial.py does not
        n_w, w3s = self.layouts[t].n_w, self.W64[f"w3s_{t}" if self.radial_gemm else f"w3_{t}"]
        h2, h2p = pset["rows"][t]
        for h, dst in ((h2, W), (h2p, Wp)) if deriv else ((h2, W),):
            Wv = dst[: P * n_w].view(P, n_w)
            delta = torch.where(m, h @ w3s - Wv[locc].double(), 0.0)
            Wv.index_add_(0, locc, delta.float())

    def _gemm_rows(self, A2, A2p, H, Hp, M):
        """Radial-GEMM operand rows of h2 = silu(A2) and h2' = silu'(A2)·A2' for the configured precision."""
        if A2.dtype == torch.float64:  # accurate: fp64 MLP output
            sg = torch.sigmoid(A2[:M])
            h, hp = A2[:M] * sg, sg * (1 + A2[:M] * (1 - sg)) * A2p[:M]
            if self.radial_precision == "fp64":
                H.view(torch.float64)[:M].copy_(h)
                Hp.view(torch.float64)[:M].copy_(hp)
                return
            if self.radial_precision == "fp32":
                H.view(torch.float32)[:M].copy_(h)
                Hp.view(torch.float32)[:M].copy_(hp)
                return
            A2, A2p = (
                A2[:M].float().contiguous(),
                A2p[:M].float().contiguous(),
            )  # tensor-core split from fp32
        if self.radial_precision == "fp32":
            h, hp = H.view(torch.float32)[:M], Hp.view(torch.float32)[:M]
            h.copy_(A2[:M])
            hp.copy_(A2p[:M])
            self._act(h, hp)
        else:
            self._ek("split6" if self.rg_hw == 192 else "split3", A2, A2p, *_split_out(H, Hp), M)

    def _radial(self, t, h2, h2p, W, Wp, P, deriv=True, pset=None, p0=0):
        self._radial_rows(t, h2, h2p, W, Wp, P, deriv)
        if pset is not None and P > 0:
            self._precise_apply(t, W, Wp, P, deriv, pset, p0)

    def _radial_rows(self, t, h2, h2p, W, Wp, P, deriv=True):
        if self.radial_gemm and self.radial_precision == "fp64":
            # fp64 GEMM from fp64 h2 rows, rounded once to fp32 (row chunks bound the fp64 temporary)
            w3s, n_w = self.W64[f"w3s_{t}"], self.layouts[t].n_w
            step = max(1, (256 << 20) // (8 * n_w))
            for src, dst in ((h2, W), (h2p, Wp)) if deriv else ((h2, W),):
                x, out = src.view(torch.float64), dst[: P * n_w].view(P, n_w)
                for r0 in range(0, P, step):
                    out[r0 : r0 + step].copy_(x[r0 : min(P, r0 + step)] @ w3s)
            return
        if self.radial_gemm and self.radial_precision == "fp32":
            # plain fp32 GEMM (cuBLAS, round to nearest): unbiased radial weights, W3 columns scaled by 2^-s
            if ("w3s", t) not in self._rg:
                from ..._kernels.radial_gemm import column_exponents

                w3 = self.T[f"L{t}.mlp.w3"]
                self._rg[("w3s", t)] = (
                    (w3.double() * torch.pow(2.0, -column_exponents(w3))[None, :])
                    .float()
                    .contiguous()
                )
            w3s, n_w = self._rg[("w3s", t)], self.layouts[t].n_w
            torch.mm(h2.view(torch.float32)[:P], w3s, out=W[: P * n_w].view(P, n_w))
            if deriv:
                torch.mm(h2p.view(torch.float32)[:P], w3s, out=Wp[: P * n_w].view(P, n_w))
            return
        if self.radial_gemm:
            from ..._kernels.radial_gemm import RadialGemm, a_rows

            if t not in self._rg:
                self._rg[t] = RadialGemm(self.T[f"L{t}.mlp.w3"], precision=self.radial_precision)
            n_w = self.layouts[t].n_w
            rows = (lambda h: h[:P]) if h2.shape[-1] in (96, 192) else (lambda h: a_rows(h[:P]))
            self._rg[t](rows(h2), W[: P * n_w])
            if deriv:
                self._rg[t](rows(h2p), Wp[: P * n_w])
            return
        from ..._kernels import radial as KR

        key = ("radial", t, deriv)
        if key not in self._edge:
            frag, inv, _ = KR.pack(self.T[f"L{t}.mlp.w3"])
            self._edge[key] = [
                KR.make_radial(self.layouts[t].n_w, tiles_per_cta=32, deriv=deriv),
                None,
                frag,
                inv,
            ]
        ent = self._edge[key]
        run_compiled(ent, [h2, h2p, ent[2], ent[3], W, Wp, P], (self.arch,) + key)

    def _lean(self, kind, t, args, need=True, dirs=2, table=None):
        """table: None (radial weights from per-pair rows), else the per-edge t for the forward and True for the
        backward (radial_table.RadialTable evaluated in the kernel; args carry the table and row indices)."""
        from ..._kernels.conv_lean import make_conv_bwd_pair_lean, make_conv_fwd_lean

        tab = table is not None
        lay = self.layouts[t]
        tpb = 4  # backward: 16-pair tiles per CTA
        if kind != "fwd":
            # few tiles: one per CTA, so a small graph's backward spreads over more SMs
            nw = 16 if tab else 8
            if (t, nw) not in self._bwd_chunks:
                from ..._kernels.conv_lean import _chunks_slice_pair

                self._bwd_chunks[(t, nw)] = len(_chunks_slice_pair(lay, nw))
            if -(-int(args[12]) // 16) * self._bwd_chunks[(t, nw)] <= self.lean_tpb1_ctas:
                tpb = 1
        key = ("lean", kind, t, need, dirs, self.gr64, tab) + ((tpb,) if tpb != 4 else ())
        if key not in self._edge:
            if kind == "fwd":
                fn, chunks, slots, cols = make_conv_fwd_lean(lay, 4, table=tab)
                self._edge[key] = [fn, None, cols.to(self.device), slots.to(self.device)]
            else:
                if tab:  # 16 warps, 1 CTA per SM measured fastest with tables (19.5 vs 20.8 ms at 9K atoms)
                    fn, chunks, nw = make_conv_bwd_pair_lean(
                        lay,
                        need,
                        16,
                        DIRS=dirs,
                        gr64=self.gr64,
                        TPB=tpb,
                        min_blocks=1,
                        table=True,
                        combine=True,
                    )
                else:
                    fn, chunks, nw = make_conv_bwd_pair_lean(
                        lay, need, 8, DIRS=dirs, gr64=self.gr64, TPB=tpb, min_blocks=2
                    )
                self._edge[key] = [fn, None]
        ent = self._edge[key]
        args = list(args)
        if kind == "fwd":
            tt = table if tab else args[3]  # unused without a table
            args = args[:4] + [tt] + args[4:]
            args[8], args[9] = ent[2], ent[3]
        run_compiled(ent, args, (self.arch,) + key)

    def _xnext_blocks(self, t):
        """Layout of the gate output of layer t = the next layer's input layout."""
        from .layout import make_blocks

        if t + 1 < len(self.layouts):
            return self.layouts[t + 1].x, self.layouts[t + 1].x_dim
        return make_blocks(self.spec["layers"][t]["x_next"])

    def _gate(self, t, backward, y, gx, out, N):
        from ..._kernels import node as KN

        key = ("gate", t, backward)
        if key not in self._edge:
            xb, _ = self._xnext_blocks(t)
            self._edge[key] = [
                KN.make_gate(self.spec["layers"][t], self.layouts[t].y, xb, backward),
                None,
            ]
        run_compiled(self._edge[key], [y, gx, out, N], (self.arch,) + key)

    def __call__(self, g, frame=None):
        """Energies and per-edge energy gradients of ``g``, on the device and stream of the call.

        ``frame`` is what the call evaluates around the kernels (default: the operator's call, edge
        vectors in; energies, atomic energies and dE/d(edge vector) out; see :class:`EdgeFrame`).

        The graph's device is made current for the call, so the side streams, the kernels' launch
        stream and the memory queries all belong to the inputs' device, whichever device is current
        for the caller. Calls from different streams share the engine's plans, replay buffers and
        per-call caches: each call waits for the previous one's last use of them, so two streams
        are ordered by events rather than racing on a replay's inputs and outputs."""
        if frame is None:
            frame = EdgeFrame(g.edge_vec, g.volume)
        with torch.cuda.device(g.dst.device):
            stream = torch.cuda.current_stream()
            if self._last_use is not None:
                stream.wait_event(self._last_use)
            try:
                return self._evaluate(g, frame)
            finally:
                self._last_use = stream.record_event()

    def _evaluate(self, g, frame):
        """The frame's outputs for graph ``g``. The first call on a neighbor list runs eagerly; a second
        call on the same topology captures the frame's GPU work into a CUDA Graph, and later calls replay
        it with the frame's new inputs. Very large graphs (or cuda_graph=False) reuse the plan of an
        unchanged neighbor list but run eagerly: replay gains nothing there, and a capture would hold a
        second copy of the working memory. A capture is also skipped when that second copy (the first
        call's peak working memory) does not fit in the free GPU memory, e.g. mid-size systems on a
        40 GB A100."""
        replay = self.cuda_graph and g.dst.shape[0] <= self.graph_max_edges
        key = (g.Z.shape[0], g.dst.shape[0], g.n_struct)
        ent = self._graphs.get(key)
        state = self._reuse_state(ent, g, frame) if ent is not None else 0
        if state == 1:
            self._graphs.pop(key)  # same indices, but the geometry no longer fits the plan: re-plan
            ent = None
        if state == 2:
            captures = ent["captures"]
            if replay and frame.key not in captures and not ent.get("eager"):
                if not self._capture_fits(ent):
                    ent["eager"] = True
            if not replay or ent.get("eager"):
                return frame.run(self, ent["plan"], *frame.live)
            capture = captures.get(frame.key)
            if capture is not None:
                graph, static, out, _ = capture
                for buffer, value in zip(static, frame.live, strict=True):
                    if buffer is not None:
                        buffer.copy_(value)
                graph.replay()
                return tuple(None if o is None else o.clone() for o in out)
            try:
                return self._capture(ent, frame)
            except (torch.OutOfMemoryError, RuntimeError):
                pass  # cleaned up below, once the exception (and the frames it holds) is gone
            # a capture that did not fit after all: drop it and keep this topology eager
            import gc

            captures.pop(frame.key, None)
            self._sc_w = {}  # per-call caches may hold tensors from the failed capture's pool
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ent["eager"] = True
            return frame.run(self, ent["plan"], *frame.live)
        p = self._plan(replace(g, edge_vec=frame.vectors()))
        ent = dict(
            plan=p,
            topo=(g.dst, g.src, g.Z, g.batch, g.modal),
            revision=g.revision,
            paired=g.revision is not None and g.images,
            captures={},
        )
        self._graphs[key] = ent
        while len(self._graphs) > self.max_graphs:
            self._graphs.pop(next(iter(self._graphs)))
        # this call's peak working memory, without resetting the caller's peak counters: when the peak
        # rose during the call it is exact, otherwise the earlier peak bounds it from above
        base = torch.cuda.memory_allocated()
        out = frame.run(self, p, *frame.live)
        ent["work"] = torch.cuda.max_memory_allocated() - base
        return out

    def _outputs(self, p, energy, E_atom, G):
        """(energy [B] fp64, atomic energies [N] fp64 in input order, dE/d(edge vector) [E, 3] in input order)."""
        return energy[: p["B"]], E_atom[p["pos"]], G

    def _capture_fits(self, ent):
        """Whether a CUDA Graph capture (a second copy of the working memory, in its own pool) fits."""
        # the warm-up run and the capture each need the first call's working memory (the capture in its
        # own pool, next to the allocator's cache), on top of what is allocated already
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        return 2 * ent.get("work", 0) + torch.cuda.memory_allocated() < 0.9 * total

    def _reuse_state(self, ent, g, frame):
        """0: another neighbor list; 1: this neighbor list, but its plan no longer holds for the new edge
        vectors; 2: the plan can be reused.

        A graph that carries the revision the plan was last used with is the same neighbor list by the
        producer's contract (edge order, periodic images, species and batch): nothing is compared and
        nothing is read back in fast mode. Every other graph is compared with the plan's list, and the
        plan's pairs are checked against the new vectors, with one host synchronization; a list that
        matches hands its revision to the plan."""
        paired = g.revision is not None and g.images
        if paired and not ent["paired"]:
            return 0  # planned per edge for a producer without the contract: plan again, with pairs
        if g.revision is None or g.verify or ent.get("revision") != g.revision:
            state = self._compare(ent, g, frame)
            if state != 2:
                return state
            ent["revision"] = g.revision
            return 2
        return 2 if self._precise_fits(ent, frame) else 1

    def _precise_fits(self, ent, frame):
        """Accurate mode: whether the pairs below precise_r still fit the plan's fp64 capacity. Geometry
        moves under an unchanged neighbor list, so this is the one check a revision cannot replace
        (one host synchronization; fast mode has no such set and reads nothing back)."""
        if not self.precise_r:
            return True
        checks = [(a, pk) for a, _, pk in ent["plan"].get("checks") or [] if pk]
        if not checks:
            return True
        vec = frame.vectors()
        over = [(vec[a].norm(dim=1) < self.precise_r).sum() > pk for a, pk in checks]
        return not bool(torch.stack(over).any())

    def _compare(self, ent, g, frame):
        """Value comparison of a graph with a plan's neighbor list (0 / 1 / 2 as in _reuse_state), all
        checks in one host synchronization.

        The plan holds when every cached pair is still two exactly opposite vectors (atom indices alone do not
        identify the periodic image, so a reordered edge list can pair the wrong images) and the pairs
        below precise_r fit the accurate mode's per-plan capacity."""
        changed = []
        for a, b in zip(ent["topo"], (g.dst, g.src, g.Z, g.batch, g.modal), strict=True):
            if a is b:
                continue
            if a.shape != b.shape or a.dtype != b.dtype:
                return 0
            changed.append((a != b).any())
        bad = []
        checks = ent["plan"].get("checks") or []
        vec = frame.vectors() if checks else None
        for a, b, pk in checks:
            va, vb = vec[a], vec[b]
            bad.append((va != -vb).any())
            if self.precise_r and pk:
                bad.append((va.norm(dim=1) < self.precise_r).sum() > pk)
        if not changed and not bad:
            return 2
        false = torch.zeros((), dtype=torch.bool, device=g.dst.device)
        flags = torch.stack(
            [
                torch.stack(changed).any() if changed else false,
                torch.stack(bad).any() if bad else false,
            ]
        ).tolist()
        return 0 if flags[0] else (1 if flags[1] else 2)

    def _capture(self, ent, frame):
        p = ent["plan"]
        frame = frame.owned()
        static = tuple(None if value is None else value.clone() for value in frame.live)
        # warm-up on a side stream (cuBLAS workspaces, lazily built tables), then capture. The graph's
        # memory pool cannot reuse blocks cached by the allocator, so release them before each step.
        torch.cuda.empty_cache()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            frame.run(self, p, *static)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = frame.run(self, p, *static)
        # the frame's own tensors (topology copies) are read by every replay: kept with the graph
        ent["captures"][frame.key] = (graph, static, out, frame)
        graph.replay()
        return tuple(None if o is None else o.clone() for o in out)

    def _plan(self, g, spatial=None, pair_min_edges=None):
        """Everything that depends only on the neighbor list (host-synchronizing analysis):
        padded species-sorted node numbering, receiver-sorted edges, tiles, reverse pairs, lean choice.
        ``pair_min_edges`` overrides the engine's per-edge/pair threshold."""
        if pair_min_edges is None:
            pair_min_edges = self.pair_min_edges
        from ..._kernels import conv_fwd as KF

        # graphs arrive with the caller's index widths; planning indexes with int64
        g = replace(g, dst=g.dst.long(), src=g.src.long(), Z=g.Z.long(), batch=g.batch.long())
        # reverse pairs are cached with the plan, so they need a producer that guarantees the periodic
        # images of an unchanged list (Graph.revision, Graph.images); otherwise per-edge kernels
        paired = g.revision is not None and g.images
        if spatial is None:
            spatial = (
                paired
                and self.spatial_min_edges is not None
                and g.dst.shape[0] >= self.spatial_min_edges
            )

        dev = g.Z.device
        N0, B = g.Z.shape[0], g.n_struct
        E0 = g.dst.shape[0]
        nw_max = max(lay.n_w for lay in self.layouts)
        if (
            E0
            and paired
            and self.bwd_mode == "lean"
            and self.clean_force != "0"
            and (
                self.clean_force == "1"
                # one layer's [pairs, n_w] weight buffer is 32-bit indexed; tables have none
                or ((self.tables is None or self.lean_force) and (E0 // 2) * nw_max >= 2**31)
                # per-atom message buffers (agg, gagg) are 32-bit indexed too: node chunks bound them
                # (padding adds at most one 32-atom tile per species)
                or (N0 + 32 * 119) * max(lay.mid_dim for lay in self.layouts) >= 2**31
            )
        ):
            p = self._plan_lean_chunks(g)
            if p is not None:
                return p
        E = E0
        want_pairs = bool(E and paired and self.bwd_mode in ("v7", "lean") and E >= pair_min_edges)
        table_pairs = want_pairs and self.tables is not None and self.bwd_mode == "lean"
        precise = bool(want_pairs and self.precise_r and not table_pairs)
        TA = self.TA
        n_sp = self.T["scale"].shape[0]
        # The host needs four numbers of the list: the atoms of every species (row padding), the
        # receivers' edge tiles, whether every edge has its reverse, and the short pairs the precise
        # path must hold. They are read back in one synchronization, after everything that does not
        # depend on them is queued: that work runs while the host waits.
        cnt = torch.zeros(n_sp, dtype=torch.long, device=dev).index_add_(
            0, g.Z, torch.ones_like(g.Z)
        )
        deg = torch.zeros(N0, dtype=torch.long, device=dev).index_add_(
            0, g.dst, torch.ones_like(g.dst)
        )
        head = [cnt, ((deg + KF.TE - 1) // KF.TE).clamp_min(1).sum().view(1)]
        if want_pairs:
            from .pairs import reverse_pairs

            rev0, ok = reverse_pairs(g.dst, g.src, g.edge_vec, N0)
            head.append(ok.long().view(1))
            if precise:
                head.append((g.edge_vec.float().norm(dim=1) < self.precise_r).sum().view(1))
        # padded species-major rows: every species segment a whole number of TA-row tiles
        pad_all = (cnt + TA - 1) // TA * TA
        start = torch.cumsum(cnt, 0) - cnt
        start_pad = torch.cumsum(pad_all, 0) - pad_all
        perm = torch.argsort(g.Z.to(torch.int32), stable=True)
        Zs = g.Z[perm]
        pos = torch.empty(N0, dtype=torch.long, device=dev)
        pos[perm] = start_pad[Zs] + (torch.arange(N0, device=dev) - start[Zs])  # atom → row
        dst_p, src_p = pos[g.dst], pos[g.src]
        n_ub = N0 + TA * n_sp  # bounds the padded row count before it is read back

        def receiver_order(key):
            # receiver-sorted edges (32-bit keys sort in half the passes) and their row counts
            order = torch.argsort(key.to(torch.int32), stable=True)
            rows = torch.zeros(n_ub, dtype=torch.long, device=dev).index_add_(
                0, key, torch.ones_like(key)
            )
            return order, rows

        def pair_tables(order):
            # reverse pairs in the receiver-sorted numbering; a pair's canonical edge is its lower
            # index. Every edge has its reverse: 2 P == E. The tables are queued before the host
            # reads whether the pairing holds (they overlap that wait), so every index stays in
            # bounds for any candidate pairing: a failed one (placeholder partners, whose lower
            # edges can outnumber the P pair rows) fills the spare row, and its tables are dropped.
            inv = torch.empty_like(order)
            inv[order] = torch.arange(E, device=dev)
            rev = inv[rev0[order]]
            e_all = torch.arange(E, device=dev)
            lower = e_all < rev
            rank = torch.cumsum(lower, 0)
            slot = torch.where(lower & (rank <= E // 2), rank - 1, E // 2)
            can = torch.zeros(E // 2 + 1, dtype=torch.long, device=dev)
            can = can.scatter_(0, slot, e_all)[: E // 2]
            P = E // 2
            ar = torch.arange(P, device=dev)
            pid = torch.empty(E, dtype=torch.long, device=dev)
            pid[can] = ar
            rc = rev[can]
            pid[rc] = ar
            src32 = src_p[order].to(torch.int32)
            dst32 = dst_p[order].to(torch.int32)
            out = dict(
                can=can,
                eidx=torch.stack([can, rc], 1).to(torch.int32),
                src=src32[can],
                dst=dst32[can],
                checks=(order[can], order[rc]),
                pid32=pid.to(torch.int32),
            )
            if table_pairs:
                # table mode prepares edges per pair: input rows of the canonical and reverse
                # edges, and the pair itself as the row of its combined gradient; per-layer rows
                # of the table locations stay 16-byte aligned
                out["pid32_pad"] = torch.nn.functional.pad(out["pid32"], (0, (-E) % 4))
                out["oc"] = out["checks"][0].to(torch.int32)
                out["orv"] = out["checks"][1].to(torch.int32)
                ar32 = ar.to(torch.int32)
                out["eidx_p"] = torch.stack([ar32, ar32], 1)
            return out

        spatial_rows = spatial and not bool(
            self.chunk_atoms or E * 64 >= 2**31
        )  # the row count check below can still send a list to the chunked modes
        early = None
        if not spatial_rows:
            order, rows = receiver_order(dst_p)
            early = (order, rows, pair_tables(order) if want_pairs else None)

        host = torch.cat(head).tolist()
        cnt_l, tiles_atoms = host[:n_sp], host[n_sp]
        pairs_ok = want_pairs and bool(host[n_sp + 1])
        n_short = host[n_sp + 2] // 2 if precise else 0

        segs, row = [], 0
        for z, c in enumerate(cnt_l):
            if c:
                q = (c + TA - 1) // TA * TA
                segs.append((z, row, row + q))
                row += q
        N = row
        species = torch.arange(n_sp, device=dev)
        Z = torch.repeat_interleave(species, pad_all, output_size=N)
        batch = torch.full((N,), B, dtype=g.batch.dtype, device=dev)
        batch[pos] = g.batch
        modal = torch.cat([g.modal, g.modal.new_zeros(1)])
        mid_max = max(lay.mid_dim for lay in self.layouts)
        chunked = bool(E and (self.chunk_atoms or N * mid_max >= 2**31 or E * 64 >= 2**31))
        # Edges are processed receiver by receiver. Rows are numbered species-major (the self-connection
        # wants species-homogeneous row tiles), so in row order an edge and its reverse, and an atom and
        # its neighbors, can be far apart. With spatial=True the receivers are visited along a
        # space-filling curve instead (order.py): the second read of a pair's radial weights and the
        # neighbor rows of the backward then hit the cache, whatever the order of the input atoms. Row
        # numbering and results are unchanged.
        row_of = None
        if spatial and not chunked:
            from .order import spatial_rank

            rank = torch.empty(N, dtype=torch.long, device=dev)
            free = torch.ones(N, dtype=torch.bool, device=dev)
            free[pos] = False
            rank[pos] = spatial_rank(g.dst, g.src, g.edge_vec.float(), N0, g.batch)
            rank[free] = N0 + torch.arange(N - N0, device=dev)  # padding rows last
            row_of = torch.argsort(rank)  # visit position → row
            key = rank[dst_p]
            order, rows = receiver_order(key)
            pairs = pair_tables(order) if pairs_ok else None
        elif early is None:
            order, rows = receiver_order(dst_p)
            pairs = pair_tables(order) if pairs_ok else None
        else:
            order, rows, pairs = early
            if not pairs_ok:
                pairs = None  # tables of a failed pairing (their indices are only kept in bounds)
        dst, src = dst_p[order], src_p[order]
        row_ptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        row_ptr[1:] = torch.cumsum(rows[:N], 0)
        p = dict(
            N=N,
            B=B,
            N0=N0,
            pos=pos,
            Z=Z,
            batch=batch,
            modal=modal,
            segs=segs,
            order=order,
            E=E,
            src32=src.to(torch.int32).contiguous(),
            dst32=dst.to(torch.int32).contiguous(),
            modal_atom=modal[batch],
            conv="v4",
            pair=None,
            lean=False,
            nb=0,
            sb=batch[dst].to(torch.int32).contiguous(),
            spatial=row_of is not None,
        )
        # species of every TA-row tile, on the device and on the host
        self._sc_tz = torch.repeat_interleave(species, pad_all // TA, output_size=N // TA)
        self._sc_tz_list = [z for z, a_, b_ in segs for _ in range((b_ - a_) // TA)]
        self._sc_nt = N // TA
        self._sc_w = {}
        p["sc_tz"], p["sc_nt"] = self._sc_tz, self._sc_nt
        p["sc_tz_list"] = self._sc_tz_list
        # kernels index flat buffers with 32-bit offsets. Per-atom message buffers (agg, up to mid_dim
        # floats per atom) and per-edge tables outgrow that first; node-chunked mode bounds them.
        node_max = max(
            max(lay.x_dim, lay.y_dim, self._xnext_blocks(lay.t)[1]) for lay in self.layouts
        )
        if N * node_max >= 2**31:
            raise ValueError(
                f"system too large for 32-bit indexing ({N} atoms); limit is about "
                f"{2**31 // node_max} atoms"
            )
        if chunked:
            return self._plan_chunks(p, row_ptr, dst, N, E)
        if E:
            # a list without exact reverse pairs gets the per-edge kernels, which need no pairs
            p["conv"] = "v7" if pairs_ok else "v4"
            if row_of is not None and p["conv"] != "v7":
                # the per-edge kernels keep the row order
                return self._plan(g, spatial=False, pair_min_edges=pair_min_edges)
            if p["conv"] == "v7":
                P = E // 2
                pk = min(P, max(64, 2 * n_short + 32)) if precise else 0
                p["pair"] = dict(
                    can=pairs["can"],
                    eidx=pairs["eidx"],
                    src=pairs["src"],
                    dst=pairs["dst"],
                    P=P,
                    pk=pk,
                )
                p["checks"] = [(*pairs["checks"], pk)]
                # lean modes read radial weights from memory instead of computing them in the conv
                # kernels. 'table': the kernels evaluate the radial tables (no weight buffers).
                # 'full': w and w' of every layer for every pair, computed once up front.
                # 'layer': w of one layer for the forward, w and w' per pair chunk in the backward
                # (3 instead of 2 radial GEMM passes, a fraction of the memory). Otherwise fused.
                nw_max = max(lay.n_w for lay in self.layouts)
                chunk_bytes = min(P * nw_max * 8, self.lean_chunk_bytes)
                p["lean"] = False
                if table_pairs:
                    p["lean"] = "table"
                elif self.bwd_mode == "lean" and P * nw_max < 2**31:
                    # one layer's w buffer, 32-bit indexed
                    free = torch.cuda.mem_get_info()[0]
                    rest = 7000 * E  # everything else, measured ~6.8 KB/edge
                    full_bytes = P * sum(lay.n_w for lay in self.layouts) * 8
                    layer_bytes = P * nw_max * 4 + chunk_bytes
                    if full_bytes + rest < 0.9 * free:
                        p["lean"] = "full"
                    elif layer_bytes + rest < 0.9 * free:
                        p["lean"] = "layer"
                if self.lean_force:
                    p["lean"] = False if self.lean_force == "off" else self.lean_force
                # chunk starts must keep the 16-byte alignment the kernels are compiled for
                p["pchunk"] = max(16, chunk_bytes // (nw_max * 8) // 16 * 16)
                # pair row of every directed edge: the lean kernels and the fused pair mode's forward
                # (indirect loader) read radial rows through it
                p["pid32"] = pairs["pid32"]
                if p["lean"] == "table":
                    p["pid32_pad"] = pairs["pid32_pad"]
                    for name in ("oc", "orv", "eidx_p"):
                        p["pair"][name] = pairs[name]
            # forward grid = node blocks x output chunks. Lean forward wants small blocks (enough CTAs
            # on mid-size graphs); the fused forwards load radial weight fragments per CTA and want
            # more edges per block to amortize them. Measured: lean 1, fused pair 32, per-edge 2.
            apb = self.atoms_per_block or (1 if p["lean"] else 32 if p["conv"] == "v7" else 2)
            p["tiles"], p["blocks"] = KF.build_tiles(
                row_ptr, max(1, N // apb), n_tiles=tiles_atoms + (N - N0)
            )
            if row_of is not None:
                p["tiles"][:, 2] = row_of[p["tiles"][:, 2].long()].to(torch.int32)
            p["nb"] = p["blocks"].shape[0] - 1
        return p

    def _plan_lean_chunks(self, g):
        """Chunked lean mode for large systems: atoms are grouped into spatially compact chunks
        (engine/order.py) numbered chunk-major, species-minor. Per chunk and layer, radial weights are
        computed once per atom pair touching the chunk and fed to the lean kernels; pairs that cross
        into another chunk are processed by both chunks, each direction with its own chunk's gradient.
        Returns None if the neighbor list has no reverse pairs (the caller falls back)."""
        from ..._kernels import conv_fwd as KF
        from .order import spatial_chunks
        from .pairs import reverse_edges

        dev = g.Z.device
        N0, B, E = g.Z.shape[0], g.n_struct, g.dst.shape[0]
        nw_max = max(lay.n_w for lay in self.layouts)
        pmax = int(0.85 * 2**31 / nw_max)  # pairs per chunk: one layer's w buffer, 32-bit
        target = max(self.TA, int(pmax / max(1.0, E / (2 * N0)) / 1.35))
        # the lean kernels also index the full-node features and a chunk's messages in int32
        node_max = max(
            max(lay.x_dim, lay.y_dim, self._xnext_blocks(lay.t)[1]) for lay in self.layouts
        )
        mid_max = max(lay.mid_dim for lay in self.layouts)
        rows_max = (2**31 - 1) // mid_max - 1  # the backward buffer has one extra (zero) row
        target = min(target, max(self.TA, rows_max // 2))
        while True:
            cid = spatial_chunks(g.dst, g.src, g.edge_vec, N0, target)
            zmax = int(g.Z.max()) + 1
            key = cid * zmax + g.Z
            perm = torch.argsort(key, stable=True)
            ks, cnt = torch.unique_consecutive(key[perm], return_counts=True)
            ks_l, cnt_l = ks.tolist(), cnt.tolist()
            pad_l = [(c + self.TA - 1) // self.TA * self.TA for c in cnt_l]
            starts = [0] + list(__import__("itertools").accumulate(pad_l))[:-1]
            start = torch.cumsum(cnt, 0) - cnt
            seg = torch.repeat_interleave(torch.arange(len(cnt_l), device=dev), cnt)
            pos_sorted = torch.tensor(starts, device=dev)[seg] + (
                torch.arange(N0, device=dev) - start[seg]
            )
            pos = torch.empty_like(pos_sorted)
            pos[perm] = pos_sorted  # atom → padded row
            N = sum(pad_l)
            if N * node_max >= 2**31:
                raise ValueError(
                    f"system too large for 32-bit indexing ({N} padded atom rows); limit is about "
                    f"{2**31 // node_max} rows"
                )
            Z = torch.repeat_interleave(
                torch.tensor([k % zmax for k in ks_l], device=dev), torch.tensor(pad_l, device=dev)
            )
            batch = torch.full((N,), B, dtype=g.batch.dtype, device=dev)
            batch[pos] = g.batch
            modal = torch.cat([g.modal, g.modal.new_zeros(1)])
            segs = [(k % zmax, a, a + q) for k, a, q in zip(ks_l, starts, pad_l)]
            ranges = {}
            for k, a, q in zip(ks_l, starts, pad_l):
                c = k // zmax
                r = ranges.get(c)
                ranges[c] = (a, a + q) if r is None else (r[0], a + q)
            dst_p, src_p = pos[g.dst], pos[g.src]
            order = torch.argsort(dst_p, stable=True)
            dst, src = dst_p[order], src_p[order]
            row_ptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            row_ptr[1:] = torch.cumsum(torch.bincount(dst, minlength=N), 0)
            src32, dst32 = src.to(torch.int32).contiguous(), dst.to(torch.int32).contiguous()
            rev = reverse_edges(dst, src, g.edge_vec[order].float())
            if rev is None:
                return None
            e_all = torch.arange(E, device=dev)
            can = e_all[e_all < rev]
            P = can.shape[0]
            pid = torch.empty(E, dtype=torch.long, device=dev)
            pid[can] = torch.arange(P, device=dev)
            pid[rev[can]] = torch.arange(P, device=dev)
            sb = batch[dst].to(torch.int32).contiguous()
            rp = row_ptr.cpu()
            chunks, too_big = [], False
            for c in sorted(ranges):
                n0, n1 = ranges[c]
                if (
                    n1 - n0 + 1
                ) * mid_max >= 2**31:  # chunk rows padded per species: checked exactly
                    too_big = True
                    break
                e0, e1 = int(rp[n0]), int(rp[n1])
                ch = dict(n0=n0, n1=n1, e0=e0, e1=e1)
                if e1 > e0:
                    # pairs touching the chunk: internal ones (both edges here) keep the global canonical
                    # edge and run both directions; crossing ones are oriented so their canonical edge is
                    # the one into this chunk, and run that direction only
                    ec = torch.arange(e0, e1, device=dev)
                    rv = rev[e0:e1]
                    inner = (rv >= e0) & (rv < e1)
                    ein = ec[inner & (ec < rv)]  # one edge per internal pair
                    ecr = ec[~inner]  # crossing pairs, edge into the chunk
                    n_int, n_cr = ein.numel(), ecr.numel()
                    if n_int + n_cr > pmax:
                        too_big = True
                        break
                    ep = torch.cat([ein, ecr])  # canonical edge of each local pair
                    loc = torch.empty(E, dtype=torch.long, device=dev)
                    loc[ein] = torch.arange(n_int, device=dev)
                    loc[rev[ein]] = torch.arange(n_int, device=dev)
                    loc[ecr] = torch.arange(n_int, n_int + n_cr, device=dev)
                    ch.update(
                        P=n_int + n_cr,
                        P_int=n_int,
                        pid_local=loc[e0:e1].to(torch.int32).contiguous(),
                        eidx=torch.stack([ep, rev[ep]], 1).to(torch.int32).contiguous(),
                        psrc=src32[ep].contiguous(),
                        pdst=dst32[ep].contiguous(),
                        porder=order[ep].contiguous(),
                        pk=self._precise_cap(g.edge_vec[order[ep]]),
                        src=src32[e0:e1].clone(),
                        dst=dst32[e0:e1].clone(),
                        sb=sb[e0:e1].clone(),
                        order=order[e0:e1].clone(),
                    )
                    ch["check"] = (order[ep], order[rev[ep]], ch["pk"])
                    ch["tiles"], ch["blocks"] = KF.build_tiles(
                        (row_ptr[n0 : n1 + 1] - e0).contiguous(), max(1, n1 - n0)
                    )
                    ch["nb"] = ch["blocks"].shape[0] - 1
                chunks.append(ch)
            if not too_big:
                break
            smaller = max(self.TA, target * 2 // 3)
            if smaller == target:
                return None  # one tile of atoms already exceeds a chunk: no chunked lean plan
            target = smaller
        p = dict(
            N=N,
            B=B,
            N0=N0,
            pos=pos,
            Z=Z,
            batch=batch,
            modal=modal,
            segs=segs,
            order=order,
            E=E,
            src32=src32,
            dst32=dst32,
            modal_atom=modal[batch],
            conv="v7",
            pair=None,
            lean="chunks",
            nb=0,
            sb=sb,
            chunks=chunks,
            clean=True,
            n_pairs=P,
            checks=[c["check"] for c in chunks if "check" in c],
            pchunk=max(
                16, min(self.lean_chunk_bytes, pmax * nw_max * 8) // (nw_max * 8) // 16 * 16
            ),
        )
        self._sc_plan(Z, segs)
        p["sc_tz"], p["sc_nt"] = self._sc_tz, self._sc_nt
        p["sc_tz_list"] = self._sc_tz_list
        p["sc_rows"] = self._sc_rows(segs, dev)
        torch.cuda.empty_cache()  # planning temporaries would otherwise fragment the pool
        p["cache_layers"] = self._h2_cache_layers(p, N, E, nw_max)
        return p

    def _h2_cache_layers(self, p, N, E, nw_max):
        """Layers whose radial-MLP rows (h2, h2') the chunked forward keeps for the backward instead of
        recomputing them: as many as fit, by an estimate of the call's peak memory (taken at the start of
        the backward, where every cached layer is still alive)."""
        L = self.layouts
        nl = len(L)
        chunks = [c for c in p["chunks"] if c["e1"] > c["e0"]]
        P_tot = sum(c["P"] for c in chunks)
        P_max = max(c["P"] for c in chunks)
        N_max = max(c["n1"] - c["n0"] for c in chunks)
        mid_max = max(lay.mid_dim for lay in L)
        # saved activations of layers <= t plus layer t's backward gradients (gy, gx1, incoming gx)
        acts = (
            max(
                sum(L[i].x_dim + L[i].y_dim for i in range(t + 1)) + L[t].y_dim + 2 * L[t].x_dim
                for t in range(nl)
            )
            * N
            * 4
        )
        # edge vec/R/U/Y/fr; pair Y/J/emb/demb(/R): accurate mode keeps R, U, emb, demb and fr in fp64
        geom = E * (35 if self.accurate else 27) * 4 + P_tot * (98 if self.accurate else 80) * 4
        bufs = (
            P_max * nw_max * 4
            + p["pchunk"] * nw_max * 8
            + N_max * mid_max * 4 * 2
            + P_max * (64 * 4 * 4 + self.rg_hw * 8)
        )  # radial w, w/w' chunk, agg/gagg, MLP rows
        row = self.rg_hw * 8 if self.radial_gemm else 512  # h2 + h2' bytes per pair and layer
        spare = 0.85 * torch.cuda.mem_get_info()[0] - (acts + geom + bufs)
        k = int(max(0.0, spare) // (P_tot * row)) if P_tot else nl
        return set(range(min(nl, k)))

    def _fast_lean_chunked(self, p, edge_vec, volume):
        T, dev = self.T, self.device
        N, nl = p["N"], len(self.layouts)
        g = Graph(
            edge_vec=None,
            dst=None,
            src=None,
            Z=p["Z"],
            batch=p["batch"],
            modal=p["modal"],
            volume=torch.cat([volume, volume.new_ones(1)]),
            n_struct=p["B"] + 1,
        )
        modal_atom = p["modal_atom"]
        modal32 = modal_atom.to(torch.int32).contiguous()
        self._sc_tz, self._sc_nt, self._sc_w = p["sc_tz"], p["sc_nt"], {}
        self.conv = "v7"
        allc = [
            dict(c) for c in p["chunks"]
        ]  # per-call copies: tensors below must not outlive the call
        chunks = [c for c in allc if c["e1"] > c["e0"]]

        edt = torch.float64 if self.accurate else torch.float32

        def prep(v, keep):
            n = v.shape[0]
            v = v.double().contiguous() if self.accurate else v.float().contiguous()
            out = dict(
                R=torch.empty(n, device=dev, dtype=edt),
                U=torch.empty(n, 3, device=dev, dtype=edt),
                Y=torch.empty(n, 16, device=dev, dtype=torch.float32),
                J=torch.empty(n, 48, device=dev, dtype=torch.float32),
                emb=torch.empty(n, 8, device=dev, dtype=edt),
                demb=torch.empty(n, 8, device=dev, dtype=edt),
            )
            self._ek(
                "prep64" if self.accurate else "prep",
                v,
                out["R"],
                out["U"],
                out["Y"],
                out["J"],
                out["emb"],
                out["demb"],
                n,
            )
            return {k: out[k] for k in keep}

        # per chunk: edge geometry for the forward / gradients, pair geometry for the radial MLP and backward
        for c in chunks:
            c["vec"] = edge_vec[c["order"]].float().contiguous()
            c.update(prep(edge_vec[c["order"]], ("R", "U", "Y")))
            pg = prep(edge_vec[c["porder"]], ("Y", "J", "emb", "demb", "R"))
            c.update(pY=pg["Y"], pJ=pg["J"], pemb=pg["emb"], pdemb=pg["demb"])
            c["pset"] = self._precise_set(pg["emb"], pg["demb"], pg["R"], c.get("pk", 0))

        def radial_mlp(c, t):
            A1, A1p = self._mlp_first(c["pemb"], c["pdemb"], t)
            W1 = self._w1(t)
            A2, A2p = A1 @ W1, A1p @ W1
            hw = self.rg_hw if self.radial_gemm else 64  # radial-GEMM operand rows (split3)
            h2s = torch.empty(c["P"], hw, dtype=torch.int32, device=dev)
            h2ps = torch.empty(c["P"], hw, dtype=torch.int32, device=dev)
            if self.radial_gemm:
                self._gemm_rows(A2, A2p, h2s, h2ps, c["P"])
            else:
                self._ek(
                    "split", A2.float().contiguous(), A2p.float().contiguous(), h2s, h2ps, c["P"]
                )
            return h2s, h2ps

        # ---- forward ----
        xin = Blocks(self.layouts[0].x, self.layouts[0].x_dim, N, dev)
        xin.v["0e"].copy_(T["x0_table"][g.Z][:, None, :])
        x = xin.v
        saved = []
        for lay in self.layouts:
            t = lay.t
            x1 = Blocks(lay.x, lay.x_dim, N, dev)
            self._linear("lin1", t, xin.buf, x1.buf, modal32, N)
            y = Blocks(lay.y, lay.y_dim, N, dev)
            for b in lay.y:
                if f"L{t}.lin2.{b.ir}" not in T:
                    y.v[b.ir].zero_()
            for c in allc:
                n0, Nc = c["n0"], c["n1"] - c["n0"]
                agg = Blocks(lay.mid, lay.mid_dim, Nc, dev)
                if c["e1"] > c["e0"]:
                    h2s, h2ps = radial_mlp(c, t)
                    if t in p["cache_layers"]:
                        c[("h2", t)] = (h2s, h2ps)
                    Wc = torch.empty(c["P"] * lay.n_w, device=dev, dtype=torch.float32)
                    self._radial(t, h2s, h2ps, Wc, Wc, c["P"], deriv=False, pset=c["pset"])
                    self._lean(
                        "fwd",
                        t,
                        [
                            c["tiles"],
                            c["blocks"],
                            c["src"],
                            c["pid_local"],
                            Wc,
                            c["Y"],
                            x1.buf,
                            None,
                            None,
                            agg.buf,
                            N,
                            Nc,
                            c["nb"],
                        ],
                    )
                    del Wc
                else:
                    agg.buf.zero_()
                self._linear(
                    "lin2g" if self.radial_gemm else "lin2",
                    t,
                    agg.buf,
                    y.buf,
                    modal32,
                    N,
                    rows=(Nc, Nc, N, 0, n0),
                )
                del agg
            self.sc_grouped(x, t, y.v, p["sc_rows"])
            saved.append((x1, y))
            xb, xdim = self._xnext_blocks(t)
            xn = Blocks(xb, xdim, N, dev)
            self._gate(t, False, y.buf, y.buf, xn.buf, N)
            xin = xn
            x = xn.v

        xr = x["0e"][:, 0, :].double()
        e_atom = xr @ T["readout.w"] + T["readout.modal"][modal_atom]
        E_atom = T["scale"][g.Z] * e_atom + T["shift"][modal_atom, g.Z]
        energy = torch.zeros(g.n_struct, dtype=torch.float64, device=dev).index_add_(
            0, g.batch, E_atom
        )

        # ---- backward ----
        xb, xdim = self._xnext_blocks(nl - 1)
        gxb = Blocks(xb, xdim, N, dev)
        gxb.v["0e"].copy_((T["scale"][g.Z][:, None] * T["readout.w"][None, :]).float()[:, None, :])
        fr = torch.zeros(p["E"], 4, dtype=self.fr_dtype, device=dev)
        for lay in reversed(self.layouts):
            t = lay.t
            x1, y = saved[t]
            saved[t] = None  # a layer's activations die with its backward
            gy = Blocks(lay.y, lay.y_dim, N, dev)
            self._gate(t, True, y.buf, gxb.buf, gy.buf, N)
            del gxb, y  # consumed by the gate backward
            need = t > 0
            gx1 = Blocks(lay.x, lay.x_dim, N, dev, zero=True) if need else None
            for c in chunks:
                n0, n1, Pc = c["n0"], c["n1"], c["P"]
                Nc = n1 - n0
                gagg = Blocks(
                    lay.mid, lay.mid_dim, Nc + 1, dev, zero=True
                )  # row Nc: zero, outside nodes
                self._linear(
                    "lin2Tg" if self.radial_gemm else "lin2T",
                    t,
                    gy.buf,
                    gagg.buf,
                    modal32,
                    N,
                    rows=(Nc, N, Nc + 1, n0, 0),
                )
                h2s, h2ps = c.pop(("h2", t)) if t in p["cache_layers"] else radial_mlp(c, t)
                Ps = min(Pc, p["pchunk"])
                W = torch.empty(Ps * lay.n_w, device=dev, dtype=torch.float32)
                Wp = torch.empty_like(W)
                # two-direction range rounded up to 16 pairs (kernel arguments stay 16-byte aligned); the few
                # crossing pairs it absorbs are still correct, their outside direction reads the zero row
                b = min(Pc, (c["P_int"] + 15) // 16 * 16)
                for lo, hi, dirs in ((0, b, 2), (b, Pc, 1)):
                    for q0 in range(lo, hi, Ps):
                        q1 = min(hi, q0 + Ps)
                        self._radial(
                            t, h2s[q0:q1], h2ps[q0:q1], W, Wp, q1 - q0, pset=c["pset"], p0=q0
                        )
                        self._lean(
                            "bwd",
                            t,
                            [
                                c["pdst"][q0:q1],
                                c["psrc"][q0:q1],
                                c["eidx"][q0:q1],
                                W,
                                Wp,
                                c["pY"][q0:q1],
                                c["pJ"][q0:q1],
                                x1.buf,
                                gagg.buf,
                                gx1.buf if need else x1.buf,
                                fr,
                                N,
                                q1 - q0,
                                n0,
                                n1,
                                Nc + 1,
                            ],
                            need,
                            dirs,
                        )
                del W, Wp, gagg, h2s, h2ps
            if need:
                gxb = Blocks(lay.x, lay.x_dim, N, dev)
                self._linear("lin1T", t, gx1.buf, gxb.buf, modal32, N)
                del gx1
                self.sc_t_grouped(gy.v, t, gxb.v, p["sc_rows"])

        G = torch.empty(p["E"], 3, device=dev, dtype=self.g_dtype)
        for c in chunks:
            Gc = torch.empty(c["e1"] - c["e0"], 3, device=dev, dtype=self.g_dtype)
            self._ek(
                "grad64" if self.accurate else "grad",
                fr[c["e0"] : c["e1"]],
                c["U"],
                c["R"],
                Gc,
                c["e1"] - c["e0"],
            )
            G.index_copy_(0, c["order"], Gc)
        return self._outputs(p, energy, E_atom, G)

    def _plan_chunks(self, p, row_ptr, dst, N, E):
        """Node-chunked mode for systems beyond 32-bit message buffers: each layer runs its edges in
        chunks of whole destination nodes (edges are dst-sorted, so a node range is an edge range),
        with chunk-local message buffers and per-edge kernels (conv v4)."""
        from ..._kernels import conv_fwd as KF

        Nc = self.chunk_atoms or 65536
        Nc = max(self.TA, Nc // self.TA * self.TA)
        rp = row_ptr.cpu()
        sb = p["sb"]
        chunks = []
        for n0 in range(0, N, Nc):
            n1 = min(N, n0 + Nc)
            e0, e1 = int(rp[n0]), int(rp[n1])
            c = dict(n0=n0, n1=n1, e0=e0, e1=e1)
            if e1 > e0:
                # copies, not slices: the kernels assume 16-byte aligned arguments
                c["tiles"], c["blocks"] = KF.build_tiles(
                    (row_ptr[n0 : n1 + 1] - e0).contiguous(), max(1, (n1 - n0) // 32)
                )
                c["nb"] = c["blocks"].shape[0] - 1
                c["src"] = p["src32"][e0:e1].clone()
                c["dst"] = p["dst32"][e0:e1].clone()
                c["dst_loc"] = (p["dst32"][e0:e1] - n0).contiguous()
                c["sb"] = sb[e0:e1].clone()
                c["order"] = p["order"][e0:e1].clone()
            chunks.append(c)
        # keep each chunk's radial-MLP rows (h2, h2', 512 B per edge per layer) from the forward for
        # the backward when they fit; otherwise the backward recomputes them
        cache = E * len(self.layouts) * 512 < 0.4 * torch.cuda.mem_get_info()[0]
        p.update(conv="v4", chunks=chunks, cache_h2=cache)
        return p

    def _fast_chunked(self, p, edge_vec, volume):
        T, dev = self.T, self.device
        N, nl = p["N"], len(self.layouts)
        g = Graph(
            edge_vec=None,
            dst=None,
            src=None,
            Z=p["Z"],
            batch=p["batch"],
            modal=p["modal"],
            volume=torch.cat([volume, volume.new_ones(1)]),
            n_struct=p["B"] + 1,
        )
        modal_atom = p["modal_atom"]
        modal32 = modal_atom.to(torch.int32).contiguous()
        sp = p["segs"]
        self._sc_tz, self._sc_nt, self._sc_w = p["sc_tz"], p["sc_nt"], {}
        self.conv = "v4"
        self.sb_tpb = 128  # edge tiles per block of the per-edge backward
        allc = [
            dict(c) for c in p["chunks"]
        ]  # per-call copies: tensors below must not outlive the call
        chunks = [c for c in allc if c["e1"] > c["e0"]]

        # per-chunk edge geometry, kept for the whole call (~350 B per edge)
        for c in chunks:
            Ec = c["e1"] - c["e0"]
            c["vec"] = edge_vec[c["order"]].float().contiguous()
            c["R"], c["U"] = (
                torch.empty(Ec, device=dev, dtype=torch.float32),
                torch.empty(Ec, 3, device=dev, dtype=torch.float32),
            )
            c["Y"], c["J"] = (
                torch.empty(Ec, 16, device=dev, dtype=torch.float32),
                torch.empty(Ec, 48, device=dev, dtype=torch.float32),
            )
            c["emb"], c["demb"] = (
                torch.empty(Ec, 8, device=dev, dtype=torch.float32),
                torch.empty(Ec, 8, device=dev, dtype=torch.float32),
            )
            c["fr"] = torch.zeros(Ec, 4, dtype=self.fr_dtype, device=dev)
            self._ek("prep", c["vec"], c["R"], c["U"], c["Y"], c["J"], c["emb"], c["demb"], Ec)

        def radial_mlp(c, t):
            """h2, h2' rows (fp16 hi/lo) of layer t for the chunk's edges, recomputed per use."""
            Ec = c["e1"] - c["e0"]
            W0 = self.W0cat[:, 64 * t : 64 * (t + 1)]
            A1, A1p = c["emb"] @ W0, c["demb"] @ W0
            self._act(A1, A1p)
            W1 = T[f"L{t}.mlp.w1"]
            A2, A2p = A1 @ W1, A1p @ W1
            h2s = torch.empty(Ec, 64, dtype=torch.int32, device=dev)
            h2ps = torch.empty(Ec, 64, dtype=torch.int32, device=dev)
            self._ek("split", A2, A2p, h2s, h2ps, Ec)
            return h2s, h2ps

        # ---- forward ----
        xin = Blocks(self.layouts[0].x, self.layouts[0].x_dim, N, dev)
        xin.v["0e"].copy_(T["x0_table"][g.Z][:, None, :])
        x = xin.v
        saved = []
        for lay in self.layouts:
            t = lay.t
            x1 = Blocks(lay.x, lay.x_dim, N, dev)
            self._linear("lin1", t, xin.buf, x1.buf, modal32, N)
            y = Blocks(lay.y, lay.y_dim, N, dev)
            for b in lay.y:
                if f"L{t}.lin2.{b.ir}" not in T:
                    y.v[b.ir].zero_()
            self._kern("fwd", t)
            for c in allc:
                n0, Nc = c["n0"], c["n1"] - c["n0"]
                agg = Blocks(lay.mid, lay.mid_dim, Nc, dev)
                if c["e1"] > c["e0"]:
                    h2s, h2ps = radial_mlp(c, t)
                    if p["cache_h2"]:
                        c[("h2", t)] = (h2s, h2ps)
                    self._launch(
                        "fwd",
                        t,
                        [
                            c["tiles"],
                            c["blocks"],
                            c["src"],
                            c["src"],
                            h2s,
                            c["Y"],
                            x1.buf,
                            T[f"L{t}.wf"],
                            T[f"L{t}.winv"],
                            T[f"L{t}.slots"],
                            agg.buf,
                            N,
                            Nc,
                            c["nb"],
                        ],
                    )
                else:
                    agg.buf.zero_()
                self._linear("lin2", t, agg.buf, y.buf, modal32, N, rows=(Nc, Nc, N, 0, n0))
            self.sc(x, t, sp, y.v)
            saved.append((x1, y))
            xb, xdim = self._xnext_blocks(t)
            xn = Blocks(xb, xdim, N, dev)
            self._gate(t, False, y.buf, y.buf, xn.buf, N)
            xin = xn
            x = xn.v

        xr = x["0e"][:, 0, :].double()
        e_atom = xr @ T["readout.w"] + T["readout.modal"][modal_atom]
        E_atom = T["scale"][g.Z] * e_atom + T["shift"][modal_atom, g.Z]
        energy = torch.zeros(g.n_struct, dtype=torch.float64, device=dev).index_add_(
            0, g.batch, E_atom
        )

        # ---- backward ----
        xb, xdim = self._xnext_blocks(nl - 1)
        gxb = Blocks(xb, xdim, N, dev)
        gxb.v["0e"].copy_((T["scale"][g.Z][:, None] * T["readout.w"][None, :]).float()[:, None, :])
        for lay in reversed(self.layouts):
            t = lay.t
            x1, y = saved[t]
            saved[t] = None  # a layer's activations die with its backward
            gy = Blocks(lay.y, lay.y_dim, N, dev)
            self._gate(t, True, y.buf, gxb.buf, gy.buf, N)
            del gxb, y  # consumed by the gate backward
            need = t > 0
            gx1 = Blocks(lay.x, lay.x_dim, N, dev, zero=True) if need else None
            self._kern("bwd", t, need)
            for c in chunks:
                n0, Nc, Ec = c["n0"], c["n1"] - c["n0"], c["e1"] - c["e0"]
                gagg = Blocks(lay.mid, lay.mid_dim, Nc, dev)
                self._linear("lin2T", t, gy.buf, gagg.buf, modal32, N, rows=(Nc, N, Nc, n0, 0))
                h2s, h2ps = c.pop(("h2", t)) if p["cache_h2"] else radial_mlp(c, t)
                self._launch(
                    "bwd",
                    t,
                    [
                        c["dst_loc"],
                        c["src"],
                        h2s,
                        h2ps,
                        c["Y"],
                        c["J"],
                        x1.buf,
                        T[f"L{t}.wfb"],
                        T[f"L{t}.winvb"],
                        gagg.buf,
                        gx1.buf if need else x1.buf,
                        c["fr"],
                        N,
                        Nc,
                        Ec,
                    ],
                    need,
                )
            if need:
                gxb = Blocks(lay.x, lay.x_dim, N, dev)
                self._linear("lin1T", t, gx1.buf, gxb.buf, modal32, N)
                del gx1
                self.sc_t(gy.v, t, gxb.v, sp)

        G = torch.empty(p["E"], 3, device=dev, dtype=self.g_dtype)
        for c in chunks:
            Ec = c["fr"].shape[0]
            Gc = torch.empty(Ec, 3, device=dev, dtype=self.g_dtype)
            self._ek(
                "grad64" if self.g_dtype == torch.float64 else "grad",
                c["fr"],
                c["U"],
                c["R"],
                Gc,
                Ec,
            )
            G.index_copy_(0, c["order"], Gc)
        return self._outputs(p, energy, E_atom, G)

    def _fast(self, p, edge_vec, volume):
        """GPU work only (no host synchronization), so it can be captured into a CUDA Graph."""
        if p.get("clean"):
            return self._fast_lean_chunked(p, edge_vec, volume)
        if p.get("chunks") is not None:
            return self._fast_chunked(p, edge_vec, volume)
        T, dev = self.T, self.device
        N, E = p["N"], p["E"]
        nl = len(self.layouts)
        self.sb_tpb = 16
        g = Graph(
            edge_vec=None,
            dst=None,
            src=None,
            Z=p["Z"],
            batch=p["batch"],
            modal=p["modal"],
            volume=torch.cat([volume, volume.new_ones(1)]),
            n_struct=p["B"] + 1,
        )
        src32, dst32 = p["src32"], p["dst32"]
        modal_atom = p["modal_atom"]
        self._sc_tz, self._sc_nt = p["sc_tz"], p["sc_nt"]
        self._sc_tz_list = p.get("sc_tz_list")
        self._sc_keep = p.setdefault("sc_work", {})
        # per-tile self-connection weights: gathered on the plan's first call and kept with the plan
        # (unless larger than sc_cache_bytes), so later calls and the captured graph skip the gathers
        self._sc_w = p["sc_w"] if p.get("sc_w") is not None else {}
        self.conv = p["conv"]
        lean, nb = p["lean"], p["nb"]
        tiles, blocks = p.get("tiles"), p.get("blocks")

        # ---- edges: geometry, radial MLP (h2, h2′ as fp16 hi/lo) ----
        gdt = torch.float64 if self.accurate else torch.float32  # r, û (and gradient) dtype
        Y = torch.empty(E, 16, device=dev, dtype=torch.float32)
        pair, pset = None, None
        if E and lean == "table":
            # per pair: r, û, Y, ∂Y/∂û from the canonical edge, Y of both edges for the forward; the
            # tables take r directly (no radial basis), so nothing is gathered per edge
            pp = p["pair"]
            P = pp["P"]
            f32 = dict(device=dev, dtype=torch.float32)
            R, U = torch.empty(P, **f32), torch.empty(P, 3, **f32)
            Yp, Jp = torch.empty(P, 16, **f32), torch.empty(P, 48, **f32)
            self._ek(
                "prep_pair", edge_vec.float().contiguous(), pp["oc"], pp["eidx"], R, U, Yp, Jp, Y, P
            )
            pair = dict(eidx=pp["eidx_p"], src=pp["src"], dst=pp["dst"], Y=Yp, J=Jp, P=P)
            # each layer's table row and t of every edge (sorted order) and (row as a float, t, 1/h) of
            # every pair; rows padded to a multiple of 4 elements, so every layer's row starts 16-byte
            # aligned (tables.locate in one kernel)
            ts = self.tables
            Ep = p["pid32_pad"].shape[0]
            LP = 3 * P + (-3 * P) % 4
            qe = torch.empty(nl, Ep, device=dev, dtype=torch.int32)
            te = torch.empty(nl, Ep, **f32)
            lp = torch.empty(nl, LP, **f32)
            self._ek(
                "locate",
                R,
                pp["eidx"],
                ts.inner_k,
                ts.r0,
                ts.inv_h,
                ts.start,
                ts.nmax,
                ts.zero,
                ts.cut,
                qe,
                te,
                lp,
                P,
                ts.inner.numel(),
                E,
                Ep,
                LP,
            )
            tloc = [(qe[t], te[t], lp[t]) for t in range(nl)]
        elif E:
            R = torch.empty(E, device=dev, dtype=gdt)
            U = torch.empty(E, 3, device=dev, dtype=gdt)
            Jac = torch.empty(E, 48, device=dev, dtype=torch.float32)
            edt = torch.float64 if self.accurate else torch.float32
            emb = torch.empty(E, 8, device=dev, dtype=edt)
            demb = torch.empty(E, 8, device=dev, dtype=edt)
            vec = edge_vec[p["order"]].float().contiguous()
            vecp = edge_vec[p["order"]].double().contiguous() if self.accurate else vec
            self._ek("prep64" if self.accurate else "prep", vecp, R, U, Y, Jac, emb, demb, E)
            M = E
            if p["pair"] is not None:
                pp = p["pair"]
                can, P = pp["can"], pp["P"]
                pair = dict(
                    eidx=pp["eidx"],
                    src=pp["src"],
                    dst=pp["dst"],
                    Y=Y[can].contiguous(),
                    J=Jac[can].contiguous(),
                    P=P,
                )
                emb_m, demb_m, M = emb[can].contiguous(), demb[can].contiguous(), P
                pset = self._precise_set(emb_m, demb_m, R[can], pp["pk"])
                pid32 = p["pid32"]
            else:
                emb_m, demb_m = emb, demb
            # radial MLP (once per pair in v7): h2, h2′ as fp16 hi/lo rows
            hw = (
                self.rg_hw if (lean and self.radial_gemm) else 64
            )  # radial-GEMM operand rows (split3)
            h2s = torch.empty(nl, M, hw, dtype=torch.int32, device=dev)
            h2ps = torch.empty(nl, M, hw, dtype=torch.int32, device=dev)
            # one kernel for every layer where the rows are plain fp16 hi/lo splits of the fp32 MLP
            # output: the lean modes (tensor-core rows or kernels/radial.py rows) and the per-edge kernels
            one_kernel = (
                self.fused_mlp
                and emb_m.dtype == torch.float32
                and not self.mlp64
                and (lean or pair is None)
                and (hw == 64 or (hw == 96 and self.radial_precision == "fp16x3"))
                and nl * M * hw < 2**31  # the kernel indexes the rows of all layers in int32
            )
            if one_kernel:
                self._radial_mlp(emb_m, demb_m, h2s, h2ps, M)
            else:
                A1, A1p = self._mlp_first(emb_m, demb_m)
                A2 = torch.empty(M, 64, device=dev, dtype=A1.dtype)
                A2p = torch.empty(M, 64, device=dev, dtype=A1.dtype)
            for t in range(0 if one_kernel else nl):
                W1 = self._w1(t)
                torch.mm(A1[:, 64 * t : 64 * (t + 1)], W1, out=A2)
                torch.mm(A1p[:, 64 * t : 64 * (t + 1)], W1, out=A2p)
                if pair is not None and not lean:
                    self._ek("split_pair_rows", A2, A2p, h2s[t], h2ps[t], M)
                elif lean and self.radial_gemm:
                    self._gemm_rows(A2, A2p, h2s[t], h2ps[t], M)
                else:
                    self._ek(
                        "split",
                        A2.float().contiguous(),
                        A2p.float().contiguous(),
                        h2s[t],
                        h2ps[t],
                        M,
                    )
            if lean == "full":
                Wr = [
                    torch.empty(P * lay.n_w, device=dev, dtype=torch.float32)
                    for lay in self.layouts
                ]
                Wpr = [
                    torch.empty(P * lay.n_w, device=dev, dtype=torch.float32)
                    for lay in self.layouts
                ]
                side, main = self._side_stream(), torch.cuda.current_stream()
                side.wait_stream(main)
                w_ready = []
                with torch.cuda.stream(side):
                    for t in range(nl):
                        self._radial(t, h2s[t], h2ps[t], Wr[t], Wpr[t], P, pset=pset)
                        ev = torch.cuda.Event()
                        ev.record(side)
                        w_ready.append(ev)

        # ---- forward ----
        modal32 = modal_atom.to(torch.int32).contiguous()
        # node embeddings (a read-only input of layer 0), kept with the plan while small
        x0 = p.get("x0")
        if x0 is None:
            x0 = T["x0_table"][g.Z].float()
            if (
                not torch.cuda.is_current_stream_capturing()
                and x0.numel() <= self.seed_cache_floats
            ):
                p["x0"] = x0
        lx = self.layouts[0].x
        if len(lx) == 1 and lx[0].ir == "0e" and lx[0].d == 1:
            xin = Blocks(lx, self.layouts[0].x_dim, N, dev, buf=x0.view(-1))
        else:
            xin = Blocks(lx, self.layouts[0].x_dim, N, dev)
            xin.v["0e"].copy_(x0[:, None, :])
        x = xin.v
        saved = []
        for lay in self.layouts:
            t = lay.t
            x1 = Blocks(lay.x, lay.x_dim, N, dev)
            self._linear("lin1", t, xin.buf, x1.buf, modal32, N)
            agg = Blocks(lay.mid, lay.mid_dim, N, dev)
            if E and lean == "table":
                tb = self.tables[t]
                qe, te, _ = tloc[t]
                self._lean(
                    "fwd",
                    t,
                    [tiles, blocks, src32, qe, tb.flat, Y, x1.buf, None, None, agg.buf, N, N, nb],
                    table=te,
                )
            elif E and lean == "full":
                torch.cuda.current_stream().wait_event(w_ready[t])
                self._lean(
                    "fwd",
                    t,
                    [tiles, blocks, src32, pid32, Wr[t], Y, x1.buf, None, None, agg.buf, N, N, nb],
                )
            elif E and lean == "layer":
                if t == 0:
                    Wf = torch.empty(
                        P * max(lay.n_w for lay in self.layouts), device=dev, dtype=torch.float32
                    )
                self._radial(t, h2s[t], h2ps[t], Wf, Wf, P, deriv=False, pset=pset)
                self._lean(
                    "fwd",
                    t,
                    [tiles, blocks, src32, pid32, Wf, Y, x1.buf, None, None, agg.buf, N, N, nb],
                )
            elif E:
                # fused pair mode: the forward reads each edge's radial row from its pair's row
                indirect = pair is not None
                self._kern("fwd", t, indirect=indirect)
                self._launch(
                    "fwd",
                    t,
                    [
                        tiles,
                        blocks,
                        src32,
                        pid32 if indirect else src32,
                        h2s[t],
                        Y,
                        x1.buf,
                        T[f"L{t}.wf"],
                        T[f"L{t}.winv"],
                        T[f"L{t}.slots"],
                        agg.buf,
                        N,
                        N,
                        nb,
                    ],
                    indirect=indirect,
                )
            else:
                agg.buf.zero_()
            y = Blocks(lay.y, lay.y_dim, N, dev)
            for b in lay.y:
                if f"L{t}.lin2.{b.ir}" not in T:
                    y.v[b.ir].zero_()
            self._linear(
                "lin2g" if (lean in ("full", "layer") and self.radial_gemm) else "lin2",
                t,
                agg.buf,
                y.buf,
                modal32,
                N,
            )
            self.sc1(t, xin.buf, y.buf, N)
            saved.append((x1, y))
            xb, xdim = self._xnext_blocks(t)
            xn = Blocks(xb, xdim, N, dev)
            self._gate(t, False, y.buf, y.buf, xn.buf, N)
            xin = xn
            x = xn.v

        # per-atom readout terms and the backward's seed dE/dx (rows of scale[Z] * w) depend on the
        # neighbor list only: formed on a plan's eager calls and kept with it (the seed while small)
        ro = p.get("readout")
        if ro is None:
            scale_z = T["scale"][g.Z]
            ro = (
                T["readout.modal"][modal_atom],
                scale_z,
                T["shift"][modal_atom, g.Z],
                (scale_z[:, None] * T["readout.w"][None, :]).float(),
            )
            if not torch.cuda.is_current_stream_capturing():
                p["readout"] = ro if ro[3].numel() <= self.seed_cache_floats else ro[:3] + (None,)
        modal_e, scale_z, shift_z, seed = ro
        xr = x["0e"][:, 0, :].double()
        e_atom = xr @ T["readout.w"] + modal_e
        E_atom = scale_z * e_atom + shift_z
        energy = torch.zeros(g.n_struct, dtype=torch.float64, device=dev).index_add_(
            0, g.batch, E_atom
        )

        # ---- backward ----
        xb, xdim = self._xnext_blocks(len(self.layouts) - 1)
        if seed is None:
            seed = (scale_z[:, None] * T["readout.w"][None, :]).float()
        if len(xb) == 1 and xb[0].ir == "0e" and xb[0].d == 1:
            gxb = Blocks(
                xb, xdim, N, dev, buf=seed.view(-1)
            )  # read only (the gate backward's input)
        else:
            gxb = Blocks(xb, xdim, N, dev)
            gxb.v["0e"].copy_(seed[:, None, :])
        fr = torch.zeros(pair["P"] if lean == "table" else E, 4, dtype=self.fr_dtype, device=dev)
        for lay in reversed(self.layouts):
            t = lay.t
            x1, y = saved[t]
            saved[t] = None  # a layer's activations die with its backward
            gy = Blocks(lay.y, lay.y_dim, N, dev)
            self._gate(t, True, y.buf, gxb.buf, gy.buf, N)
            del gxb, y  # consumed by the gate backward
            gagg = Blocks(lay.mid, lay.mid_dim, N, dev)
            self._linear(
                "lin2Tg" if (lean in ("full", "layer") and self.radial_gemm) else "lin2T",
                t,
                gy.buf,
                gagg.buf,
                modal32,
                N,
            )
            need = t > 0
            gx1 = Blocks(lay.x, lay.x_dim, N, dev, zero=True) if need else None
            if E and lean == "table":
                tb = self.tables[t]
                self._lean(
                    "bwd",
                    t,
                    [
                        pair["dst"],
                        pair["src"],
                        pair["eidx"],
                        tb.flat,
                        tloc[t][2],
                        pair["Y"],
                        pair["J"],
                        x1.buf,
                        gagg.buf,
                        gx1.buf if need else x1.buf,
                        fr,
                        N,
                        pair["P"],
                        0,
                        N,
                        N,
                    ],
                    need,
                    table=True,
                )
            elif E and lean == "full":
                self._lean(
                    "bwd",
                    t,
                    [
                        pair["dst"],
                        pair["src"],
                        pair["eidx"],
                        Wr[t],
                        Wpr[t],
                        pair["Y"],
                        pair["J"],
                        x1.buf,
                        gagg.buf,
                        gx1.buf if need else x1.buf,
                        fr,
                        N,
                        pair["P"],
                        0,
                        N,
                        N,
                    ],
                    need,
                )
            elif E and lean == "layer":
                if t == nl - 1:
                    del Wf
                    Pc = min(P, p["pchunk"])
                    Wc = torch.empty(
                        Pc * max(lay.n_w for lay in self.layouts), device=dev, dtype=torch.float32
                    )
                    Wpc = torch.empty_like(Wc)
                for p0 in range(0, P, Pc):
                    p1 = min(P, p0 + Pc)
                    self._radial(
                        t, h2s[t][p0:p1], h2ps[t][p0:p1], Wc, Wpc, p1 - p0, pset=pset, p0=p0
                    )
                    self._lean(
                        "bwd",
                        t,
                        [
                            pair["dst"][p0:p1],
                            pair["src"][p0:p1],
                            pair["eidx"][p0:p1],
                            Wc,
                            Wpc,
                            pair["Y"][p0:p1],
                            pair["J"][p0:p1],
                            x1.buf,
                            gagg.buf,
                            gx1.buf if need else x1.buf,
                            fr,
                            N,
                            p1 - p0,
                            0,
                            N,
                            N,
                        ],
                        need,
                    )
            elif E and pair is not None:
                self._kern("bwd", t, need)
                self._launch(
                    "bwd",
                    t,
                    [
                        pair["dst"],
                        pair["src"],
                        pair["eidx"],
                        h2s[t],
                        h2ps[t],
                        pair["Y"],
                        pair["J"],
                        x1.buf,
                        T[f"L{t}.wfb"],
                        T[f"L{t}.winvb"],
                        gagg.buf,
                        gx1.buf if need else x1.buf,
                        fr,
                        N,
                        pair["P"],
                    ],
                    need,
                )
            elif E:
                if self.conv == "v7":
                    raise RuntimeError("neighbor list is not symmetric")
                self._kern("bwd", t, need)
                self._launch(
                    "bwd",
                    t,
                    [
                        dst32,
                        src32,
                        h2s[t],
                        h2ps[t],
                        Y,
                        Jac,
                        x1.buf,
                        T[f"L{t}.wfb"],
                        T[f"L{t}.winvb"],
                        gagg.buf,
                        gx1.buf if need else x1.buf,
                        fr,
                        N,
                        N,
                        E,
                    ],
                    need,
                )
            if need:
                gxb = Blocks(lay.x, lay.x_dim, N, dev)
                self._linear("lin1T", t, gx1.buf, gxb.buf, modal32, N)
                del gx1
                self.sc1(t, gy.buf, gxb.buf, N, back=True)

        G = torch.empty(E, 3, device=dev, dtype=self.g_dtype)
        if E and lean == "table":
            pp = p["pair"]
            self._ek("grad_pair", fr, U, R, pp["oc"], pp["orv"], G, pp["P"])
        elif E:
            Gs = torch.empty(E, 3, device=dev, dtype=self.g_dtype)
            self._ek("grad64" if self.accurate else "grad", fr, U, R, Gs, E)
            G.index_copy_(0, p["order"], Gs)
        if "sc_w" not in p:
            size = sum(w.numel() * w.element_size() for w in self._sc_w.values())
            p["sc_w"] = self._sc_w if size <= self.sc_cache_bytes else None
        return self._outputs(p, energy, E_atom, G)
