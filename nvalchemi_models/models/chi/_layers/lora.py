# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Merged-weight LoRA for the decoder linears (parameter-efficient fine-tuning of a finished model).

``W_eff = W.detach() + (alpha / r) * (B * m) @ A`` is registered as a PARAMETRIZATION of each target linear's ``weight``
(``torch.nn.utils.parametrize``): every reader of ``module.weight`` -- the fused QKV concat, the decoder linears' GEMMs --
sees a plain fp32 (non-leaf) weight, so the layer wrappers stay untouched. The gradient reaches ``A`` / ``B`` through the merge (a plain matmul, so the
double backward of the gradient-force loss flows through it as well). The base ``W`` is frozen.

* ``B = 0`` at init, so ``W_eff == W`` BITWISE (``W + 0`` in fp32) and step 0 does not disturb the base model.
* ``dropout`` is RANK dropout: a Bernoulli mask over the ``r`` components of ``B @ A`` (rescaled by ``1 / (1 - p)``), drawn
  per access in training mode -- the merged form has no access to the activations, so the usual input dropout of an
  adapter module does not exist here.
* The merge is recomputed on every access of ``weight`` (an ``out x r x in`` matmul per access, ~0.1 % of the layer's GEMM
  at ``r <= 32``); no step-level cache, so there is no stale-weight failure mode.
* ``merge_lora`` removes the parametrizations leaving the merged weights (a plain model with the ORIGINAL state-dict
  keys: the HF export / release pipeline); ``lora_state_dict`` / ``load_lora_state_dict`` are the adapter checkpoint.

No ``modeling_chi`` change is needed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn.utils import parametrize

# attention q / k / v / o and the MLP gate / up / down (the issue's targets); the radial-gate projections stay frozen unless named.
DEFAULT_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 16
    alpha: float = 32.0
    targets: tuple[str, ...] = DEFAULT_TARGETS
    dropout: float = 0.0
    # only modules under a decoder layer (``...layers.<i>...``) by default
    layers_only: bool = True
    # restrict the attention deltas to these heads: q / k / v output rows and
    # o input columns of the other heads stay EXACTLY zero (zeroed at init, gradient masked), so merge / export are unchanged
    heads: tuple[int, ...] | None = None
    head_dim: int = 128
    # per-target rank / alpha: ((target, rank, alpha)...); a target not listed
    # takes ``rank`` / ``alpha``. Each listed target carries its OWN alpha, so its scale is alpha_t / rank_t (stated in the config)
    per_target: tuple[tuple[str, int, float], ...] = ()

    def rank_alpha(self, target: str) -> tuple[int, float]:
        """``(rank, alpha)`` of a target leaf name (``q_proj``, ``gate_proj``, ...)."""
        for t, r, a in self.per_target:
            if t == target:
                return int(r), float(a)
        return int(self.rank), float(self.alpha)

    def spec(self) -> dict:
        """The ``lora.json`` / release-variant spec: rank, alpha, targets (+ per_target when set)."""
        d = {"rank": int(self.rank), "alpha": float(self.alpha), "targets": list(self.targets)}
        if self.per_target:
            d["per_target"] = {
                t: {"rank": int(r), "alpha": float(a)} for t, r, a in self.per_target
            }
        return d

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"lora.rank must be >= 1; got {self.rank}")
        for t, r, _a in self.per_target:
            if int(r) < 1:
                raise ValueError(f"lora.per_target[{t!r}].rank must be >= 1; got {r}")
            if t not in self.targets:
                raise ValueError(
                    f"lora.per_target names {t!r}, which is not in lora.targets {list(self.targets)}"
                )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"lora.dropout must be in [0, 1); got {self.dropout}")
        if not self.targets:
            raise ValueError("lora.targets is empty")

    @classmethod
    def from_cfg(cls, cfg) -> LoRAConfig:
        """From the ``training.finetune.lora`` block (a dict / OmegaConf node / None -> defaults)."""
        g = (lambda k, d: cfg.get(k, d)) if cfg is not None else (lambda k, d: d)
        t = g("targets", None)
        return cls(
            rank=int(g("rank", 16)),
            alpha=float(g("alpha", 32.0)),
            targets=tuple(str(x) for x in t) if t else DEFAULT_TARGETS,
            dropout=float(g("dropout", 0.0)),
            heads=tuple(int(h) for h in g("heads", None)) if g("heads", None) is not None else None,
            head_dim=int(g("head_dim", 128)),
            per_target=parse_per_target(g("per_target", None)),
        )


class LoRAWeight(nn.Module):
    """The parametrization: ``weight -> weight.detach() + scale * (B * mask) @ A`` (fp32)."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        rank: int,
        alpha: float,
        dropout: float,
        *,
        device=None,
    ):
        super().__init__()
        self.rank, self.alpha, self.dropout = int(rank), float(alpha), float(dropout)
        self.scale = self.alpha / self.rank
        self.A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        b = self.B
        if self.training and self.dropout > 0.0:
            keep = 1.0 - self.dropout
            mask = (torch.rand(self.rank, device=b.device) < keep).to(b.dtype) / keep
            b = b * mask
        delta = (b @ self.A) * self.scale
        return weight.detach() + delta.to(weight.dtype)


@dataclass
class LoRAReport:
    """What :func:`apply_lora` did."""

    modules: list[str] = field(default_factory=list)
    n_lora_params: int = 0
    n_frozen_base: int = 0


def parse_per_target(raw) -> tuple[tuple[str, int, float], ...]:
    """``{target: {rank, alpha}}`` (config / lora.json / release spec) -> the sorted ``LoRAConfig.per_target`` tuple. Both fields are
    required per target: an implicit alpha would silently change that target's scale."""
    if not raw:
        return ()
    out = []
    for t, v in dict(raw).items():
        if "rank" not in v or "alpha" not in v:
            raise ValueError(f"lora.per_target[{t!r}] needs both rank and alpha; got {dict(v)}")
        out.append((str(t), int(v["rank"]), float(v["alpha"])))
    return tuple(sorted(out))


def _matches(name: str, targets: Sequence[str]) -> bool:
    last = name.rsplit(".", 1)[-1]
    return last in targets


def lora_modules(model: nn.Module) -> dict[str, LoRAWeight]:
    """``{module path: LoRAWeight}`` of every parametrized linear (the adapter's key space)."""
    out: dict[str, LoRAWeight] = {}
    for name, mod in model.named_modules():
        if parametrize.is_parametrized(mod, "weight"):
            p = mod.parametrizations.weight[0]
            if isinstance(p, LoRAWeight):
                out[name] = p
    return out


def lora_target_linears(model: nn.Module, cfg: LoRAConfig) -> list[tuple[str, nn.Linear]]:
    """The linears ``cfg`` adapts, in module order: the one selection rule of :func:`apply_lora` and of the stored adapter layout
    (``{<name>.lora_A: (rank_t, in), <name>.lora_B: (out, rank_t)}``, :func:`lora_state_dict`)."""
    out = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or not _matches(name, cfg.targets):
            continue
        if cfg.layers_only and ".layers." not in f".{name}":
            continue
        if mod.weight.ndim != 2:
            continue
        out.append((name, mod))
    return out


def lora_adapter_shapes(model: nn.Module, cfg: LoRAConfig) -> dict[str, tuple[int, int]]:
    """``{<module path>.lora_A / .lora_B: shape}`` of the adapter ``cfg`` puts on ``model`` (per-target ranks included), without
    building it: what a stored adapter of that spec must hold."""
    shapes: dict[str, tuple[int, int]] = {}
    for name, mod in lora_target_linears(model, cfg):
        r_t, _ = cfg.rank_alpha(name.rsplit(".", 1)[-1])
        out_f, in_f = mod.weight.shape
        shapes[f"{name}.lora_A"] = (int(r_t), int(in_f))
        shapes[f"{name}.lora_B"] = (int(out_f), int(r_t))
    return shapes


def apply_lora(model: nn.Module, cfg: LoRAConfig, *, seed: int | None = None) -> LoRAReport:
    """Register the merged-weight LoRA on every target linear of ``model`` (idempotent per module: a second call raises).

    The base weight of each target is frozen (``requires_grad_(False)``); A / B are the only new parameters. ``seed`` makes
    the A initialisation reproducible (a local generator state: the global RNG is restored)."""
    if lora_modules(model):
        raise RuntimeError("apply_lora: the model already has LoRA parametrizations")
    rep = LoRAReport()
    state = torch.random.get_rng_state() if seed is not None else None
    if seed is not None:
        torch.manual_seed(int(seed))
    try:
        for name, mod in lora_target_linears(model, cfg):
            w = mod.weight
            w.requires_grad_(False)
            last = name.rsplit(".", 1)[-1]
            r_t, a_t = cfg.rank_alpha(last)
            lw = LoRAWeight(w.shape[0], w.shape[1], r_t, a_t, cfg.dropout, device=w.device)
            if cfg.heads is not None and last in ("q_proj", "k_proj", "v_proj", "o_proj"):
                n = (w.shape[0] if last != "o_proj" else w.shape[1]) // cfg.head_dim
                keep = torch.zeros(n * cfg.head_dim, device=w.device, dtype=torch.float32)
                for h in cfg.heads:
                    keep[h * cfg.head_dim : (h + 1) * cfg.head_dim] = 1.0
                with torch.no_grad():
                    if last == "o_proj":  # input columns = the heads' outputs
                        lw.A.mul_(keep[None, :])
                        lw.A.register_hook(lambda g, k=keep: g * k.to(g.device)[None, :])
                    else:  # output rows = the heads' q / k / v
                        lw.B.mul_(keep[:, None])
                        lw.B.register_hook(lambda g, k=keep: g * k.to(g.device)[:, None])
            parametrize.register_parametrization(mod, "weight", lw)
            rep.modules.append(name)
            rep.n_frozen_base += w.numel()
            rep.n_lora_params += r_t * (w.shape[0] + w.shape[1])
    finally:
        if state is not None:
            torch.random.set_rng_state(state)
    if not rep.modules:
        raise ValueError(
            f"apply_lora: no linear matched the targets {cfg.targets} (layers_only={cfg.layers_only})"
        )
    return rep


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """The adapter checkpoint: ``{<module path>.lora_A / .lora_B: tensor}`` (CPU clones)."""
    sd: dict[str, torch.Tensor] = {}
    for name, p in lora_modules(model).items():
        sd[f"{name}.lora_A"] = p.A.detach().cpu().clone()
        sd[f"{name}.lora_B"] = p.B.detach().cpu().clone()
    return sd


def load_lora_state_dict(
    model: nn.Module, sd: dict[str, torch.Tensor], *, strict: bool = True
) -> None:
    mods = lora_modules(model)
    want = {f"{n}.lora_{x}" for n in mods for x in "AB"}
    missing, unexpected = sorted(want - set(sd)), sorted(set(sd) - want)
    if strict and (missing or unexpected):
        raise KeyError(
            f"adapter state: missing {missing[:4]} unexpected {unexpected[:4]} ({len(missing)}/{len(unexpected)})"
        )
    with torch.no_grad():
        for name, p in mods.items():
            for x, t in (("A", p.A), ("B", p.B)):
                key = f"{name}.lora_{x}"
                if key in sd:
                    if tuple(sd[key].shape) != tuple(t.shape):
                        raise ValueError(f"{key}: shape {tuple(sd[key].shape)} != {tuple(t.shape)}")
                    t.copy_(sd[key].to(t.device, t.dtype))


def merge_lora(model: nn.Module) -> int:
    """Fold every adapter into its weight and drop the parametrizations (in place): the plain model with the original
    state-dict keys. Returns the number of merged modules. The result equals the adapter model's forward (eval mode)."""
    n = 0
    for name, mod in list(model.named_modules()):
        if parametrize.is_parametrized(mod, "weight") and isinstance(
            mod.parametrizations.weight[0], LoRAWeight
        ):
            # dropout is a training-only effect: merge the deterministic delta
            mod.parametrizations.weight[0].eval()
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
            mod.weight.requires_grad_(False)
            n += 1
    return n


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_except(
    model: nn.Module,
    *,
    keep: Iterable[str] = (),
    train_norms: bool = False,
    train_biases: bool = False,
) -> int:
    """Freeze every parameter that is not an adapter (A / B of a :class:`LoRAWeight`), whose name contains a ``keep``
    substring, or (optionally) a norm weight / a bias. Returns the number of frozen tensors."""
    keep = tuple(keep)
    lora_ids = {id(t) for p in lora_modules(model).values() for t in (p.A, p.B)}
    n = 0
    for name, p in model.named_parameters():
        low = name.lower()
        trainable = (
            id(p) in lora_ids
            or any(k in name for k in keep)
            or (train_norms and ("norm" in low or low.endswith("layernorm.weight")))
            or (train_biases and name.endswith(".bias"))
        )
        if not trainable and p.requires_grad:
            p.requires_grad_(False)
            n += 1
    return n


def fold_adapters(
    state: dict[str, torch.Tensor],
    adapters: dict[str, torch.Tensor],
    *,
    rank: int,
    alpha: float,
    per_target: dict | None = None,
) -> list[str]:
    """Fold a stored adapter (``{<module path>.lora_A / .lora_B}``, :func:`lora_state_dict`) into a plain state dict IN PLACE:
    ``W <- W + ((B @ A) * (alpha / rank)).to(W.dtype)``, the exact op order of :class:`LoRAWeight` (eval) and so of
    :func:`merge_lora` on the same device: the release loader's merge-at-load (checkpoint contract step 4a) equals the
    offline-merged export. Returns the folded weight keys; a half pair, an adapter without its weight or a shape mismatch raises."""
    pt = {t: (r, a) for t, r, a in parse_per_target(per_target)}
    mods = sorted(
        {k.rsplit(".lora_", 1)[0] for k in adapters if k.endswith((".lora_A", ".lora_B"))}
    )
    stray = sorted(k for k in adapters if not k.endswith((".lora_A", ".lora_B")))
    if stray:
        raise KeyError(f"adapter keys that are not lora_A / lora_B: {stray[:4]}")
    done = []
    for m in mods:
        a, b = adapters.get(f"{m}.lora_A"), adapters.get(f"{m}.lora_B")
        if a is None or b is None:
            raise KeyError(f"adapter {m!r}: lora_A and lora_B come in pairs")
        key = f"{m}.weight"
        w = state.get(key)
        if w is None:
            raise KeyError(f"adapter {m!r}: the model has no weight {key!r}")
        r_m, a_m = pt.get(m.rsplit(".", 1)[-1], (int(rank), float(alpha)))
        scale = float(a_m) / int(r_m)
        if tuple(b.shape) != (w.shape[0], int(r_m)) or tuple(a.shape) != (int(r_m), w.shape[1]):
            raise ValueError(
                f"adapter {m!r}: A {tuple(a.shape)} / B {tuple(b.shape)} do not fit {key} {tuple(w.shape)} at rank {r_m}"
            )
        delta = (
            b.to(device=w.device, dtype=torch.float32) @ a.to(device=w.device, dtype=torch.float32)
        ) * scale
        state[key] = w + delta.to(w.dtype)
        done.append(key)
    if not done:
        raise ValueError("fold_adapters: no adapter pairs")
    return done


def combine_stage_adapters(
    teacher_state: dict[str, torch.Tensor],
    stage1: tuple[dict, dict[str, torch.Tensor]],
    stage2_state: dict[str, torch.Tensor],
    stage2: tuple[dict, dict[str, torch.Tensor]],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    """Two-stage LoRA: stage 1 trained on the teacher, stage 2 on the teacher + stage 1 MERGED, on DISJOINT modules. Returns
    ``(state, adapters, spec)``: the teacher's weights under every stage-1 module (stage 2's export carries them merged), stage 2's state
    elsewhere, both adapter sets, and one spec (stage 1's rank / alpha + stage 2's targets as per_target). Folding the result on the
    returned state equals stage 2's offline merge bitwise; raises when stage 2's base under a stage-1 module is not exactly the stage-1
    fold of the teacher, or when the module sets overlap (heads / slot rows legitimately come from stage 2)."""
    (spec1, ad1), (spec2, ad2) = stage1, stage2

    def mods(ad: dict) -> set[str]:
        return {k.rsplit(".lora_", 1)[0] for k in ad if k.endswith((".lora_A", ".lora_B"))}

    m1, m2 = mods(ad1), mods(ad2)
    if m1 & m2:
        raise ValueError(
            f"combine: stage 1 and stage 2 adapt the same modules {sorted(m1 & m2)[:4]}"
        )
    want = {f"{m}.weight": teacher_state[f"{m}.weight"].clone() for m in m1}
    fold_adapters(
        want,
        ad1,
        rank=int(spec1["rank"]),
        alpha=float(spec1["alpha"]),
        per_target=spec1.get("per_target"),
    )
    bad = [k for k, v in want.items() if not torch.equal(stage2_state[k], v)]
    if bad:
        raise ValueError(
            f"combine: stage 2's base is not teacher + stage 1 merged under {bad[:4]} (wrong --finetune-base?)"
        )
    state = dict(stage2_state)
    state.update({f"{m}.weight": teacher_state[f"{m}.weight"] for m in m1})
    pt = dict(spec1.get("per_target") or {})
    t2 = sorted({m.rsplit(".", 1)[-1] for m in m2})
    for t in t2:
        r, a = LoRAConfig.from_cfg(spec2).rank_alpha(t)
        pt[t] = {"rank": int(r), "alpha": float(a)}
    spec = {"rank": int(spec1["rank"]), "alpha": float(spec1["alpha"]), "targets": sorted(set(spec1["targets"]) | set(t2)),
            "per_target": {k: pt[k] for k in sorted(pt)}}  # fmt: skip
    return state, {**ad1, **ad2}, spec
