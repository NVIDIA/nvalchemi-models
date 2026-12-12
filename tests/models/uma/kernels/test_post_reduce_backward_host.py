# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Host dispatch and empty-input contracts for the post-reduction adjoint."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.uma._kernels.common import post_reduce_backward as backward
from nvalchemi_models.models.uma._kernels.post_reduce_layout import make_post_reduce_layout
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S


@pytest.mark.parametrize("nodes", [0, 3])
@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=["uma-s", "uma-m"])
def test_empty_edges_return_without_compiling(monkeypatch, nodes, spec):
    def forbidden(*args, **kwargs):
        pytest.fail("an empty edge set must not reach the device compiler")

    monkeypatch.setattr(
        backward, "_validate_inputs", lambda *a, **k: (nodes, 0, torch.device("cpu"))
    )
    monkeypatch.setattr(backward, "_get_compiled", forbidden)
    monkeypatch.setattr(backward, "_availability_reason", forbidden)
    result = backward.run_fused_target_gate_backward(
        torch.empty(nodes, spec.post_reduce_logical_paths * spec.hidden_channels),
        torch.empty(nodes, spec.full_rows, spec.sphere_channels),
        torch.empty(0, spec.conv1_activated_width),
        torch.empty(spec.conv2_output_widths[0]),
        torch.empty(0, spec.compact_wigner_width),
        torch.zeros(nodes + 1, dtype=torch.int32),
        torch.empty(0, spec.conv1_auxiliary_width),
        spec=spec,
    )
    assert [tuple(t.shape) for t in result] == [
        *((0, width) for width in spec.conv1_raw_output_widths),
        (0, spec.compact_wigner_width),
    ]


@pytest.mark.parametrize(
    "architecture,spec,private,wanted,kwargs",
    [
        ((8, 0), UMA_S, 4, "sm80", {"private_aggregate_blocks": 4}),
        ((8, 0), UMA_M, 0, "tiled", {}),
    ],
)
def test_device_selection_keeps_sm80_and_medium_schedules(
    monkeypatch, architecture, spec, private, wanted, kwargs
):
    def operation(name):
        return lambda *args, **kw: (name, args, kw)

    modules = {
        "sm80.post_reduce_backward": SimpleNamespace(
            _PostReduceTargetGateBackward=operation("sm80")
        ),
        "common.post_reduce_backward_tiled": SimpleNamespace(
            _TiledPostReduceTargetGateBackward=operation("tiled")
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, "nvalchemi_models.models.uma._kernels." + name, module)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=132),
    )
    key = backward._CompileKey(0, architecture, private, spec.cache_key, ())
    layout = make_post_reduce_layout(spec)
    actual, args, actual_kwargs = backward._make_operation(key, spec=spec, layout=layout)
    assert actual == wanted
    assert actual_kwargs == kwargs
    assert args == ((layout,) if wanted == "tiled" else ())


@pytest.mark.parametrize(
    "nodes,edges,wanted",
    [
        (1023, 100000, False),
        (1024, 32767, False),
        (1024, 32768, True),
        (6000, 468012, True),
        (10, 3, False),
    ],
)
def test_sm90_schedule_uses_node_count_and_density(nodes, edges, wanted):
    from nvalchemi_models.models.uma._kernels.sm90.post_reduce_backward import uses_node_schedule

    assert uses_node_schedule(nodes, edges) is wanted


@pytest.mark.parametrize("row_scaled", [False, True])
def test_sm90_operation_retains_wide_addresses_and_variable_sm_count(monkeypatch, row_scaled):
    from nvalchemi_models.models.uma._kernels.sm90.post_reduce_backward import prepare_operation

    prefix = "nvalchemi_models.models.uma._kernels.sm90."
    monkeypatch.setitem(
        sys.modules,
        prefix + "post_reduce_backward_node",
        SimpleNamespace(_NodeVectorClassCache=lambda *a, **k: (a, k), _TABLE=(1, 2)),
    )
    monkeypatch.setitem(
        sys.modules,
        prefix + "post_reduce_backward_persistent",
        SimpleNamespace(_PostReduceGate=lambda *a, **k: (a, k), _TABLE=(3, 4)),
    )
    assert prepare_operation(node_owned=True, sms=114, emit_row_scale=row_scaled) == (
        ((), {"stagger_cap": 114, "emit_row_scale": row_scaled}),
        (1, 2),
    )
    assert prepare_operation(node_owned=False, sms=114, emit_row_scale=row_scaled) == (
        ((), {"grid_cap": 228, "wide_offsets": True, "emit_row_scale": row_scaled}),
        (3, 4),
    )


def test_sm90_reuses_compiled_schedules_and_coefficient_tables(monkeypatch):
    from nvalchemi_models.models.uma._kernels.sm90 import post_reduce_backward as sm90

    prepared = []
    allocations = []

    def prepare(*, node_owned, sms, emit_row_scale):
        prepared.append((node_owned, sms, emit_row_scale))
        return object(), (int(node_owned),)

    def make_table(values, *, dtype, device):
        allocations.append((values, dtype, device))
        return object()

    monkeypatch.setattr(backward, "_CACHE", {})
    monkeypatch.setattr(backward, "_TABLES", {})
    monkeypatch.setattr(backward, "_DEVICE_SMS", {})
    monkeypatch.setattr(
        backward, "cute", SimpleNamespace(sym_int32=object, compile=object), raising=False
    )
    monkeypatch.setattr(
        backward, "cutlass", SimpleNamespace(Float32=object(), Int32=object()), raising=False
    )
    monkeypatch.setattr(backward, "make_fake_stream", lambda **kwargs: object(), raising=False)
    monkeypatch.setattr(backward, "_fake_tensor", lambda *args, **kwargs: object())
    monkeypatch.setattr(backward, "compile_kernel", lambda compiler, operation, *a, **k: operation)
    monkeypatch.setattr(sm90, "prepare_operation", prepare)
    monkeypatch.setattr(torch, "tensor", make_table)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=114),
    )

    key = backward._CompileKey(0, (9, 0), 0, UMA_S.cache_key, ((1,),) * 11)
    alternate_layout = replace(key, layouts=((2,), *key.layouts[1:]))
    layout = make_post_reduce_layout(UMA_S)

    def get(compile_key, nodes, edges):
        return backward._get_compiled(
            compile_key, spec=UMA_S, layout=layout, nodes_count=nodes, edges_count=edges
        )

    persistent = get(key, 1, 1)
    assert get(key, 16, 228) == persistent
    dense = get(key, 1024, 32768)
    assert get(key, 6000, 468012) == dense

    for original, nodes, edges in ((persistent, 2, 3), (dense, 2048, 65536)):
        compiled, (table,) = get(alternate_layout, nodes, edges)
        assert compiled is not original[0]
        assert table is original[1][0]

    # Scaling adds a runtime output and therefore needs another executable, but
    # it neither specializes the edge count nor duplicates immutable tables.
    scaled_key = replace(key, layouts=(*key.layouts, (1,)))
    scaled_persistent = get(scaled_key, 1, 1)
    scaled_dense = get(scaled_key, 1024, 32768)
    assert get(scaled_key, 16, 228) == scaled_persistent
    assert get(scaled_key, 6000, 468012) == scaled_dense
    for unscaled, scaled in ((persistent, scaled_persistent), (dense, scaled_dense)):
        assert scaled[0] is not unscaled[0]
        assert scaled[1][0] is unscaled[1][0]

    assert dense[1][0] is not persistent[1][0]
    assert prepared == [
        (False, 114, False),
        (True, 114, False),
        (False, 114, False),
        (True, 114, False),
        (False, 114, True),
        (True, 114, True),
    ]
    assert allocations == [
        ((0,), torch.int32, torch.device("cuda:0")),
        ((1,), torch.int32, torch.device("cuda:0")),
    ]
