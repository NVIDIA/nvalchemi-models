# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention "params tail" contract, CPU only."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _operations as REG
from tests.models.chi._arch import skip_unless_arch_folders

BUNDLES = REG.BUNDLES
ARCHS = ("sm80", "sm90")
# a read of params[k], k >= 8, on ANY params-like tensor name (mPar, mPrm, mParams, prm, params, ...) in either idiom: ``name[k]`` or ``ld(name, Int64(k))``
_IDX = r"(?:CM_DELTA_IDX|[89]|1[0-5])"
_NAME = r"\w*(?:[Pp]ar|[Pp]rm)\w*"
READ = re.compile(
    rf"\b{_NAME}\[\s*{_IDX}\s*\]|\bld\(\s*{_NAME}\s*,\s*Int(?:32|64)\(\s*{_IDX}\s*\)\s*\)"
)
# the call of ANY tail helper (a name containing ``tail``: cm_params_tail, _params_tail, _tail_params, _tailed, _tail_sm80, ...; the ports come from
# different ports, so the spelling is not policed: the behavioural tests below check what the entry really passes); a ``def`` does not count
CALL = re.compile(r"(?<!def )\b\w*tail\w*\(")
_NOISE = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|#[^\n]*')


# a read behind ``cute.size(mPar) > CM_DELTA_IDX`` (else the compile-time process constant) is safe on the untailed table: no tail needed
GUARD = re.compile(rf"\bcute\.size\(\s*{_NAME}\s*\)\s*>\s*CM_DELTA_IDX")


def _code(text):
    """The source without comments and docstrings (a comment that SAYS ``params[8]`` is not a read)."""
    return _NOISE.sub("", text)


def _scopes():
    """(bundle, scope, kernel files, entry files): the Blackwell files (``kernel/sm100/`` + a bundle-local ``arch_entry.py``), and one scope per H / A arch folder."""
    ops = {
        p.name
        for a in (*ARCHS, "sm100", "common")
        for p in (BUNDLES / a).glob("*/")
        if not p.name.startswith("_")
    }
    for name in sorted(ops):
        e = BUNDLES / "common" / name / "entry.py"
        entry = [e] if e.exists() else []
        arch_dirs = [a for a in ARCHS if (BUNDLES / a / name).is_dir()]
        flat = sorted(
            [*(BUNDLES / "common" / name).glob("*.py"), *(BUNDLES / "sm100" / name).glob("*.py")]
        )
        yield name, "sm100", flat, flat  # the Blackwell host is the sm100 sources themselves
        for a in arch_dirs:
            files = sorted((BUNDLES / a / name).glob("*.py"))
            yield name, a, files, files + entry


def _read(files):
    return {f: f.read_text() for f in files}


CASES = [
    (b, s, k, e)
    for b, s, k, e in _scopes()
    if any(READ.search(_code(t)) for t in _read(k).values())
]


@pytest.mark.parametrize(
    "bundle,scope,kernels,entries", CASES, ids=[f"{b}:{s}" for b, s, _, _ in CASES]
)
def test_scope_that_reads_the_tail_appends_it(bundle, scope, kernels, entries):
    readers = sorted(
        f.name
        for f, t in _read(kernels).items()
        if READ.search(_code(t)) and not GUARD.search(_code(t))
    )
    if not readers:
        pytest.skip("no read of params[8+] in this scope")
    padded = any(CALL.search(t) for t in _read(entries).values())
    assert padded, (
        f"{bundle}/{scope}: {readers} read params[8+] (the taper width) but no entry of the scope calls a tail helper "
        "(cm_params_tail / _params_tail / _tail_params): production passes the untailed (2, 4) table"
    )


def test_the_scan_sees_the_known_readers():
    """Guards the regex: the known tail readers must be found (a silent scan would pass everything)."""
    skip_unless_arch_folders("sm90", "sm80")
    seen = {(b, s) for b, s, k, _ in CASES if any(READ.search(_code(t)) for t in _read(k).values())}
    assert {
        ("list_attention_backward", "sm80"),
        ("list_attention_backward", "sm90"),
        ("list_attention_forward", "sm90"),
    } <= seen
    if (BUNDLES / "sm80/list_attention_forward").is_dir():
        assert ("list_attention_forward", "sm80") in seen
    # the spellings that slipped through before: ``mPrm[8]``, a differently named helper; comments and docstrings are not reads
    assert (
        READ.search("dl = mPrm[8]")
        and READ.search("x = ld(mPar, Int64(CM_DELTA_IDX))")
        and not READ.search("frags[8]")
    )
    assert (
        CALL.search("p = _tail_sm80(p)")
        and not CALL.search("def _params_tail(p):")
        and not CALL.search("x = f(p)")
    )
    assert not READ.search(_code('# dl = params[8]\n"""mPar[8]"""\nx = 1'))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Rec:
    def __init__(self):
        self.params = None

    def run(self, *args, **kw):
        self.args = args
        return None


def _prod_params():
    return torch.arange(8, dtype=torch.float32).reshape(2, 4) + 1.0


def test_sm80_reach_bwd_entry_appends_the_tail(monkeypatch):
    skip_unless_arch_folders("sm80")
    ent = _load(BUNDLES / "sm80/list_attention_backward/entry.py", "_t_entry")
    rec = _Rec()
    monkeypatch.setattr(ent, "_module", lambda *a, **k: rec)
    props = type("P", (), {"multi_processor_count": 108})()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: props)
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    z = torch.zeros(1, 8, 4, 16)
    names = (
        "q k v nbr_disp nbr_dist nbr_col gq gk pos amask sid params head_mask scale list_cutoff dv_cubic_scale want_geom want_params "
        "tile_rowptr tile_cols row0 o32 lse go dD d_nbr_disp_acc dpos_acc dq dk dv dgq dgk dparams d_nbr_disp dpos"
    ).split()
    for params in (
        _prod_params(),
        torch.cat([_prod_params().reshape(-1), torch.tensor([0.5] + [0.0] * 7)]),
    ):
        kw = dict.fromkeys(names, z)
        kw.update(
            params=params,
            row0=0,
            scale=1.0,
            list_cutoff=6.0,
            dv_cubic_scale=1.0,
            want_geom=0,
            want_params=0,
        )
        ent.run(**kw)
        got = rec.args[names.index("params")]
        assert got.numel() == 16, (
            f"sm80 entry passed {got.numel()} floats (from {params.numel()}) to the kernel"
        )
        assert got.reshape(-1)[8].item() == pytest.approx(0.5)
        assert torch.equal(got.reshape(-1)[:8], _prod_params().reshape(-1))


@pytest.mark.parametrize("cc", [8, 9])
def test_fwd_arch_entry_appends_the_tail(monkeypatch, cc):
    ent = _load(BUNDLES / "common/list_attention_forward/entry.py", "_t_fwd_arch_entry")
    rec = _Rec()
    monkeypatch.setattr(ent, "_module", lambda cc: rec)
    monkeypatch.setattr(ent, "_smooth_only_check", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (cc, 0))
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    args = [torch.zeros(1)] * 25
    args[1] = torch.zeros(
        1, 8, 128, 1
    )  # k (P, H, N, dh): the entry reads N to route cc 9 packs above 256 columns to the sm80 module
    args[11] = _prod_params()
    ent.run(*args)
    got = rec.args[11]
    assert got.numel() == 16 and got.reshape(-1)[8].item() == pytest.approx(0.5)


@pytest.mark.parametrize(
    "cc", [8]
)  # sm90 pads inside its kernel module (static scan above), only the sm80 entry pads in arch_entry
def test_six_term_reach_fwd_arch_entry_appends_the_tail(monkeypatch, cc):
    """The high-precision (six_term) reach forward: the sm80 port reads the taper width at ``mPrm[8]``."""
    bdir = BUNDLES / "common" / "list_attention_forward_high_precision"
    if not (BUNDLES / f"sm{cc}0" / bdir.name).is_dir():
        pytest.skip(f"no sm{cc}0 port of the x6 reach forward in this tree")
    ent = _load(bdir / "entry.py", "_t_x6_fwd_arch_entry")
    rec = _Rec()
    monkeypatch.setattr(ent, "_module", lambda cc: rec)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (cc, 0))
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    args = [torch.zeros(1)] * 25
    args[11] = _prod_params()
    ent.run(*args)
    got = rec.args[11]
    assert got.numel() == 16 and got.reshape(-1)[8].item() == pytest.approx(0.5)
