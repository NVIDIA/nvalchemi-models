# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-route probe of ``small_m_gemm_fwd/kernel/sm80`` (run as a SUBPROCESS: it replaces torch / cutlass / cuda by stubs)."""

import importlib.abc
import importlib.machinery
import json
import sys
import types
from pathlib import Path

BUNDLES = Path(__file__).resolve().parents[5] / "nvalchemi_models/models/chi/_kernels"
# the package's top-level import name, from the bundle path (an export may re-root the package under another root package)
_REL = BUNDLES.relative_to(Path(__file__).resolve().parents[5]).parts
PKG_TOP = _REL[1] if _REL[0] == "src" else _REL[0]
SM80 = BUNDLES / "sm80/layer_gemm_forward"
HOSTS = []


class _Stub:
    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        s = _Stub()
        object.__setattr__(self, a, s)
        return s

    def __call__(self, *a, **k):
        return a[0] if len(a) == 1 and callable(a[0]) and not k else _Stub()

    def __getitem__(self, k):
        return _Stub()

    def __mro_entries__(self, bases):
        return (object,)


def _compile(host, *a, **k):
    h = host if isinstance(host, types.FunctionType) else type(host)
    HOSTS.append(f"{h.__module__}.{h.__qualname__}")
    return _Stub()


class _StubModule(types.ModuleType):
    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        v = _compile if a == "compile" else _Stub()
        setattr(self, a, v)
        return v


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("torch", "cutlass", "cuda", PKG_TOP):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        if spec.name.split(".")[0] == PKG_TOP:
            raise ImportError(
                spec.name
            )  # the bundle's standalone BundleUnsupported (same signature)
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, m):
        pass


class _T:
    def __init__(self, shape, dtype="f32", row_stride=None):
        self.shape, self.dtype, self.device = tuple(int(x) for x in shape), dtype, "cuda"
        self.row_stride = row_stride

    def dim(self):
        return len(self.shape)

    def stride(self, i=None):
        st, acc = [], 1
        for d in reversed(self.shape):
            st.insert(0, acc)
            acc *= d
        if self.row_stride is not None:
            st[0] = self.row_stride
        return tuple(st) if i is None else st[i]

    def element_size(self):
        return 2 if self.dtype == "bf16" else 4

    def is_contiguous(self):
        return self.row_stride is None

    def storage_offset(self):
        return 0

    def __getitem__(self, idx):  # slices of workspaces: the host code only passes them on
        return self

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def view(self, *shape):
        return _T((self.numel(),), self.dtype) if shape == (-1,) else _T(shape, self.dtype)

    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        return _Stub()


def _setup(nsm, kdir=SM80):
    sys.meta_path.insert(0, _Finder())
    import torch

    torch.bfloat16, torch.float32 = "bf16", "f32"
    props = types.SimpleNamespace(multi_processor_count=nsm)
    torch.cuda.get_device_properties = lambda *a: props
    torch.cuda.current_device = lambda: 0
    torch.empty = torch.zeros = lambda shape, dtype="f32", **k: _T(shape, dtype)
    sys.path.insert(0, str(kdir))
    if (kdir.parent.parent / "common" / kdir.name).is_dir():
        sys.path.insert(
            1, str(kdir.parent.parent / "common" / kdir.name)
        )  # the op's shared siblings
    import entry as main

    for mod in list(sys.modules.values()):
        if str(getattr(mod, "__file__", "")).startswith(str(kdir)):
            for a in ("_compiled", "_cache"):
                if isinstance(mod.__dict__.get(a), dict):
                    mod.__dict__[a] = type(
                        "NoStore", (dict,), {"__setitem__": lambda s, k, v: None}
                    )()
    return main


def _p2(pro, m, d):
    if not pro:
        return None
    return (pro, 1e-6, _T((m, d)), _T((m, d)), _T((d,)), _T((d,)), _T((1,)), _T((m,)), _T((m, d)))


def _call(main, case):
    kind, *a = case
    if kind == "qkv":
        m, d, n, hq, scatter, save, pro = a
        qd = hq * 128
        y = _T((m, n + (3 * qd if scatter else 0)), "bf16")
        sv = _T((m, 2 * qd)) if save else None
        main.run_qkv_norm(
            _T((m, d), "bf16"),
            _T((n, d), "bf16"),
            _T((128,)),
            _T((128,)),
            hq,
            1e-6,
            y,
            scatter=scatter,
            save=sv,
            p2=_p2(pro, m, d),
        )
    elif kind == "gu":
        m, d, n, save, pro = a
        main.run_gate_up(
            _T((m, d), "bf16"),
            _T((n, d), "bf16"),
            _T((m, n // 2), "bf16"),
            save=_T((m, n), "bf16") if save else None,
            p2=_p2(pro, m, d),
        )
    elif kind == "down":
        m, k, n = a
        main.run_down(_T((m, k), "bf16"), _T((n, k), "bf16"), _T((m, n)))
    elif (
        kind == "bwd_gemm"
    ):  # small_m_gemm_three_term_bwd main._gemm(a, w0, y0) with y0 row stride n0 + pad (pad 0: contiguous)
        m, kr, n0, pad = a
        main._gemm(
            _T((m, kr)), _T((kr, n0), "bf16"), _T((m, n0), row_stride=n0 + pad if pad else None)
        )
    elif kind == "odv":
        m, k, n, k2 = a
        main.run_o_dv(
            _T((m, k), "bf16"), _T((m, k2)), _T((n, k), "bf16"), _T((n, k2), "bf16"), _T((m, n))
        )
    else:
        raise SystemExit(f"unknown case {case}")


def main_():
    main = _setup(int(sys.argv[1]), BUNDLES / "sm80" / sys.argv[3] if len(sys.argv) > 3 else SM80)
    for case in json.loads(Path(sys.argv[2]).read_text()):
        HOSTS.clear()
        try:
            _call(main, case)
            r = {"hosts": sorted(set(HOSTS))}
        except Exception as e:  # noqa: BLE001 - reported, the test decides
            code = getattr(e, "code", None)
            r = (
                {"refused": code}
                if type(e).__name__ == "BundleUnsupported"
                else {"error": f"{type(e).__name__}: {e}"}
            )
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main_()
