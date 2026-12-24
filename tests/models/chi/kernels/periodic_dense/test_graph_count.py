# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The live-graph count and the bundles' workspace release."""

import ast
import gc
import re
import types
from pathlib import Path

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as TL
from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as BS
from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as GC

SRC = Path(__file__).resolve().parents[5] / "nvalchemi_models" / "models" / "chi"
ARENA_FILES = [
    BS.BUNDLES
    / "sm100/periodic_dense_attention_backward_high_precision/periodic_bwd_six_term_large_n.py",
    BS.BUNDLES
    / "sm100/periodic_dense_attention_backward_high_precision/periodic_bwd_six_term_small_n.py",
]


_REAL_PACKAGE_RETIRED = BS.PACKAGE_RETIRED


@pytest.fixture(autouse=True)
def _zero_live():
    old = GC._LIVE[0]
    GC._LIVE[0] = 0
    yield
    GC._LIVE[0] = old


@pytest.fixture(autouse=True)
def _only_the_fakes(monkeypatch, tmp_path):
    """The walk sees only this file's fake bundle modules: the bundles root is a temporary directory, and the package-level lists / arenas and the cuBLAS
    workspaces are left alone (``_zero_live`` forces no live graph: releasing the real ones could free what a later test's graph records)."""
    monkeypatch.setattr(BS, "BUNDLES", tmp_path / "bundles")
    monkeypatch.setattr(BS, "PACKAGE_RETIRED", ())
    monkeypatch.setattr(BS, "PACKAGE_ARENAS", ())
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None, raising=False)


class _G:  # a weak-referenceable stand-in for torch.cuda.CUDAGraph
    pass


@pytest.fixture
def fake_bundles(monkeypatch):
    sib = types.ModuleType("fake_sibling")
    sib.__file__ = str(
        BS.BUNDLES / "sm90/periodic_dense_attention_backward_high_precision/fake_sibling.py"
    )
    sib._retired = [
        torch.empty(256, dtype=torch.float32),
        {"a": torch.empty(64, dtype=torch.int32)},
    ]
    sib._ARENA = {("w", "cpu"): torch.empty(16, dtype=torch.float32)}
    entry = types.ModuleType("fake_entry")
    entry.__file__ = str(
        BS.BUNDLES / "sm90/periodic_dense_attention_backward_high_precision/dispatch.py"
    )
    entry._d = sib  # reached through the entry's globals, not sys.modules
    entry._retired = [torch.empty(32, dtype=torch.float64)]
    monkeypatch.setattr(TL, "_MOD", {"bwd": entry, "bwd_file": "sm90/dispatch.py"})
    return entry, sib


def test_nothing_is_freed_while_a_counted_graph_is_live(fake_bundles):
    entry, sib = fake_bundles
    g = _G()
    GC.count_graph(g)
    assert GC.live() == 1
    assert BS.release_retired() == 0 and BS.release_all() == 0
    assert len(entry._retired) == 1 and len(sib._retired) == 2 and sib._ARENA
    del g


def test_the_last_drop_frees_retired_but_keeps_the_arena(fake_bundles):
    entry, sib = fake_bundles
    g1, g2 = _G(), _G()
    GC.count_graph(g1)
    GC.count_graph(g2)
    del g1
    gc.collect()
    assert GC.live() == 1 and len(entry._retired) == 1  # one graph still live
    del g2
    gc.collect()
    assert GC.live() == 0
    assert entry._retired == [] and sib._retired == []
    assert sib._ARENA  # the live workspaces stay for the next call; release_all frees them


def test_release_all_frees_retired_and_arena(fake_bundles):
    entry, sib = fake_bundles
    assert BS.release_all() == 256 * 4 + 64 * 4 + 32 * 8 + 16 * 4
    assert entry._retired == [] and sib._retired == [] and sib._ARENA == {}


def test_the_count_never_goes_negative():
    GC.dropped()
    assert GC.live() == 0
    GC.held()
    assert GC.live() == 1


def test_modules_outside_the_bundles_are_not_walked(fake_bundles):
    entry, _ = fake_bundles
    other = types.ModuleType("other")
    other.__file__ = "/somewhere/else.py"
    other._retired = [torch.empty(8)]
    entry.other = other
    BS.release_all()
    assert len(other._retired) == 1


def test_a_sibling_reached_only_through_an_imported_function_is_walked(monkeypatch):
    """``from periodic_bwd_six_term_large_n import run as run_periodic_bwd_six_term_large_n`` puts the sibling in the entry's globals as a FUNCTION only; its module dict (holding
    ``_retired``) must still be walked, through ``fn.__globals__``."""
    sib_globals = {
        "__name__": "fake_periodic_bwd_six_term_large_n",
        "_retired": [torch.empty(128, dtype=torch.float32)],
    }
    fname = str(
        BS.BUNDLES
        / "sm100/periodic_dense_attention_backward_high_precision/fake_periodic_bwd_six_term_large_n.py"
    )
    exec(compile("def run(*a):\n    return None\n", fname, "exec"), sib_globals)  # noqa: S102
    entry = types.ModuleType("fake_dispatch")
    entry.__file__ = str(
        BS.BUNDLES / "sm100/periodic_dense_attention_backward_high_precision/dispatch.py"
    )
    entry.run_tc_ws = sib_globals["run"]
    monkeypatch.setattr(TL, "_MOD", {"bwd": entry})
    assert any(d is sib_globals for d in BS.bundle_module_dicts())
    assert BS.held_cuda() == {}  # CPU tensors are not CUDA memory
    assert BS.release_retired() == 128 * 4
    assert sib_globals["_retired"] == []


def test_a_module_held_in_a_registry_tuple_is_walked(monkeypatch):
    """embedding_forward's arch_entry keeps the per-arch module only in ``_ENTRY = {cc: (module, fn)}``."""
    fwd_module = types.ModuleType("_fused_embedding_embed_fwd_bw")
    fwd_module.__file__ = str(BS.BUNDLES / "sm100/embedding_forward/kernel.py")
    fwd_module._retired = [torch.empty(64, dtype=torch.float32)]
    entry = types.ModuleType("fake_arch_entry")
    entry.__file__ = str(BS.BUNDLES / "common/embedding_forward/entry.py")
    entry._ENTRY = {10: (fwd_module, lambda: None)}
    monkeypatch.setattr(TL, "_MOD", {"fwd": entry})
    assert any(d is vars(fwd_module) for d in BS.bundle_module_dicts())
    assert BS.release_retired() == 64 * 4 and fwd_module._retired == []


def test_a_process_hold_blocks_every_release(fake_bundles, monkeypatch):
    """Inductor cudagraph trees are not watchable: ``hold_for_process`` counts one graph for good (once per reason)."""
    entry, _ = fake_bundles
    monkeypatch.setattr(GC, "_HELD_FOR_PROCESS", set())
    GC.hold_for_process("trees")
    GC.hold_for_process("trees")
    assert GC.live() == 1
    assert BS.release_all() == 0 and len(entry._retired) == 1


def test_megatron_graphs_block_every_release(fake_bundles, monkeypatch):
    import sys

    rec = types.SimpleNamespace(cudagraph_created=True)
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.transformer.cuda_graphs",
        types.SimpleNamespace(_CudagraphGlobalRecord=rec),
    )
    entry, _ = fake_bundles
    assert GC.foreign_graphs() and BS.release_all() == 0 and len(entry._retired) == 1
    rec.cudagraph_created = False
    assert not GC.foreign_graphs() and BS.release_all() > 0


def test_package_retired_lists_are_released(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm

    monkeypatch.setattr(BS, "PACKAGE_RETIRED", _REAL_PACKAGE_RETIRED)
    monkeypatch.setattr(dm, "_DM_FWD_WS_RETIRED", [torch.empty(32, dtype=torch.float32)])
    assert BS.release_retired() >= 32 * 4 and dm._DM_FWD_WS_RETIRED == []


def test_every_cudagraph_tree_compile_holds_the_bundles():
    """``triton.cudagraphs`` turned on in ``src/chi`` must be followed (within 6 lines) by ``hold_for_process(``."""
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if re.search(r"""\[["']triton\.cudagraphs["']\]\s*=\s*True""", line.split("#", 1)[0]):
                if not any("hold_for_process(" in x for x in lines[i + 1 : i + 7]):
                    bad.append(f"{path.relative_to(SRC)}:{i + 1}")
    assert bad == [], bad


def test_every_cuda_graph_construction_site_counts_its_graph():
    """A ``torch.cuda.CUDAGraph(`` in ``src/chi`` must be followed (within 3 lines) by ``count_graph(``: an uncounted graph lets
    ``release_*`` free a workspace the graph recorded (use-after-free on the next replay)."""
    sites, bad = 0, []
    for path in sorted(SRC.rglob("*.py")):
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            code = line.split("#", 1)[0]
            if re.search(r"torch\.cuda\.CUDAGraph\(", code) and "->" not in code:
                sites += 1
                if not any("count_graph(" in x for x in lines[i + 1 : i + 4]):
                    bad.append(f"{path.relative_to(SRC)}:{i + 1}")
    assert sites >= 3, (
        sites
    )  # the release DAG and the two periodic dense graphs (the path-1 capture and the MD graph are not shipped)
    assert bad == [], f"CUDAGraph constructed without graph_count.count_graph: {bad}"


# ``torch.cuda.Stream(`` sites outside ``graph_count.side_stream``: a new stream per call / capture leaks one cached cuBLAS workspace each (32 MiB
# on sm90+; A ratchet: the per-call sites below await their owners; a new
# site fails. The cached ones are listed too.
STREAM_SITES_KNOWN = {
    "_backends/cute/planning/dag.py": 2,  # run_branched (eager default) / capture_dag: one per branch per call
    "_backends/cute/planning/kernel_state.py": 1,  # side_stream: the cached one
    # the H / A tiles backward's dQ fork streams: cached per device in the module (created once per process, reused by every call
    # and capture), not per call
    "_kernels/sm90/periodic_dense_attention_backward_high_precision/tensor_core.py": 1,  # _cache["side"]
    "_kernels/sm80/periodic_dense_attention_backward_high_precision/persistent_common.py": 1,  # _side[str(dev)]
}


def test_no_new_per_call_cuda_stream_sites():
    found: dict[str, int] = {}
    for path in sorted(SRC.rglob("*.py")):
        for line in path.read_text().splitlines():
            if re.search(r"torch\.cuda\.Stream\(", line.split("#", 1)[0]):
                rel = str(path.relative_to(SRC))
                found[rel] = found.get(rel, 0) + 1
    new = {k: v for k, v in found.items() if v > STREAM_SITES_KNOWN.get(k, 0)}
    assert new == {}, (
        f"new torch.cuda.Stream( sites (use graph_count.side_stream for capture warmups): {new}"
    )
    assert "_backends/cute/periodic_dense/route.py" not in found


def _load_grow(path: Path):
    """The bundle file's ``_grow`` / ``_ARENA`` / ``_retired``, executed alone (the bundle itself needs the CuTe DSL)."""
    tree = ast.parse(path.read_text())
    keep = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "_grow")
        or (
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") in ("_ARENA", "_retired") for t in n.targets)
        )
    ]
    assert len(keep) == 3, f"{path.name}: _grow / _ARENA / _retired not found"
    ns = {"torch": torch}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    return ns


@pytest.mark.parametrize("path", ARENA_FILES, ids=lambda p: p.name)
def test_the_arena_is_bounded_across_shapes_with_graphs_held(path):
    """The bound must hold while graphs stay LIVE (a serving runtime never reaches ``live == 0``). A sweep
    of 200 distinct sizes with a graph held throughout: live buffer < 2x the largest need, retired < live (power-of-two growth),
    a smaller shape reuses the live buffer (no allocation), and nothing is freed until the graph is dropped."""
    ns = _load_grow(path)
    grow, arena, retired = ns["_grow"], ns["_ARENA"], ns["_retired"]
    g = _G()
    GC.count_graph(g)
    sizes = [
        int(s) for s in torch.randint(1, 50_000, (200,), generator=torch.Generator().manual_seed(0))
    ]
    for n in sizes:
        v = grow("a", (3, n), torch.float32, "cpu")
        assert v.shape == (3, n)
    biggest = 3 * max(sizes)
    live = arena[("a", "cpu")].numel()
    assert biggest <= live < 2 * biggest
    assert sum(t.numel() for t in retired) < live
    before = arena[("a", "cpu")].data_ptr()
    grow("a", (2, 7), torch.float32, "cpu")
    assert arena[("a", "cpu")].data_ptr() == before
    assert (
        BS.release_retired() == 0 and BS.release_all() == 0
    )  # a graph is live: nothing is released
    del g
    gc.collect()
    assert GC.live() == 0


def test_the_arena_helpers_are_identical():
    """One ``_grow`` (the bundles cannot import the package): every copy is the same source."""
    srcs = set()
    for path in ARENA_FILES:
        tree = ast.parse(path.read_text())
        srcs |= {
            ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_grow"
        }
    assert len(srcs) == 1


def test_the_package_root_is_this_package_not_a_literal_name():
    """The module walk keys on the package the kernel package ships in, from ``__name__``."""
    import sys

    assert BS.__name__.startswith(BS._ROOT + ".") and BS._ROOT in sys.modules
    assert ".cute_kernels" not in BS._ROOT and not BS._ROOT.endswith("._impl")
