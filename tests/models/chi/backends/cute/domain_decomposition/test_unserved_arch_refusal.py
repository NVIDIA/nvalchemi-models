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
"""The domain-decomposed path is refused on an architecture where an internal it calls still runs on torch, naming the GPU and its compute capability, instead of
taking a silent torch-reference route. The device capability is faked on CPU (``pipe.arch`` / monkeypatched ``torch.cuda``)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition import step as step_module
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    ArchitectureRefused,
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (
    CHUNK_ROWS_CAP_BY_ARCH,
    CUTE_DSL_GAP,
    DomainStep,
    arch_error,
    chunk_rows_cap,
    served_gaps,
)
from nvalchemi_models.models.chi._backends.cute.planning import kernel_table
from nvalchemi_models.models.chi._backends.cute.planning.contracts import MAX_ROWS
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (
    SPEC,
    crystal_pipeline,
)


@pytest.fixture(autouse=True)
def _dsl_importable(monkeypatch):
    """These cases judge the ROUTE DATA: the process-level CuTe DSL probe is pinned to 'imports' (its own cases below unpin it)."""
    monkeypatch.setattr(step_module, "_DSL_PROBE", [True])


def _pipe(arch):
    pipe = crystal_pipeline(SPEC)
    pipe.arch = arch
    return pipe


@pytest.mark.parametrize("arch", [(8, 6), (8, 9)])
def test_domain_step_refuses_the_unported_archs(arch):
    with pytest.raises(ArchitectureRefused) as e:
        DomainStep(_pipe(arch), 0, 1)
    msg = str(e.value)
    gaps = served_gaps(
        arch, _pipe(arch).precision
    )  # the route data reports gaps here (no arch test)
    assert "is not served on" in msg and f"compute capability {arch[0]}.{arch[1]}" in msg
    assert gaps and "optimized kernels it needs are not available for this device" in msg
    assert "single-GPU serving runtime" in msg and f"{MAX_ROWS:,}" in msg
    assert isinstance(
        e.value, NotImplementedError
    )  # callers that handle NotImplementedError still see it


@pytest.mark.parametrize("arch", [(10, 0), (10, 3), (9, 0), (8, 0)])
def test_the_served_archs_are_admitted(arch):
    DomainStep(_pipe(arch), 0, 1)


def test_a_pipeline_without_a_native_arch_on_cpu_is_never_refused():
    pipe = _pipe(None)  # the torch reference on CPU (the gloo reference runs of the tests)
    assert arch_error(pipe) is None
    DomainStep(pipe, 0, 1)


def test_the_message_names_the_gpu_and_its_memory(monkeypatch):
    fake = SimpleNamespace(device=torch.device("cuda", 0), arch=(8, 9), precision="high_precision")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: "NVIDIA L40S")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda d=None: SimpleNamespace(total_memory=80 * 2**30)
    )
    msg = str(arch_error(fake, "DomainStep"))
    assert msg.startswith(
        "DomainStep: domain-decomposed large-system inference is not served on NVIDIA L40S"
    )
    assert "compute capability 8.9, 80 GiB" in msg


def test_a_cuda_pipeline_without_arch_is_judged_by_its_device_capability(monkeypatch):
    """The torch-reference pipeline on an unported (sm89) GPU has no ``arch`` but must be refused all the same."""
    fake = SimpleNamespace(device=torch.device("cuda", 0), arch=None, precision="high_precision")
    monkeypatch.setattr(step_module, "device_arch", lambda d=None: (8, 9))
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: False
    )  # the name / memory lines need CUDA: absent here, the refusal still stands
    err = arch_error(fake)
    assert err is not None and "compute capability 8.9" in str(err)
    monkeypatch.setattr(step_module, "device_arch", lambda d=None: (10, 0))
    assert arch_error(fake) is None


def test_the_error_carries_the_fields_of_a_reason_record():
    """The shared refusal report adopts the error: code, entry, arch and gpu are attributes."""
    err = arch_error(_pipe((8, 9)), "DomainStep.__init__")
    assert err.code == "architecture_unsupported" and err.entry == "DomainStep.__init__"
    assert err.arch == "sm_89" and err.fields == {
        "arch": "sm_89",
        "gpu": None,
    }  # no CUDA device in this test: the name is absent
    assert arch_error(_pipe((10, 0))) is None


def test_the_gaps_are_read_from_route_data_not_an_arch_test():
    """Blackwell and, since the row stages are all-native there, Hopper / Ampere: no gap. An unported arch (sm86 / sm89): the internals the step calls that still run on torch,
    named from the kernel table rows and the bundles' declared archs; a closed row or a landed bundle empties the list."""
    for arch in ((10, 0), (10, 3), (9, 0), (8, 0)):
        assert served_gaps(arch, "high_precision") == [] and served_gaps(arch, "default") == []
    assert served_gaps((8, 9), "high_precision")  # an unported arch is still refused
    # the attention of the OTHER precision class is not a gap of this one
    high = served_gaps((8, 9), "high_precision")
    default = served_gaps((8, 9), "default")
    assert any("attn_fwd_high_precision:" in g for g in high) and not any(
        "/attn_fwd:" in g for g in high
    )
    assert any("/attn_fwd:" in g for g in default) and not any(
        "attn_fwd_high_precision:" in g for g in default
    )
    # closing the rows empties the table-derived gaps (no arch branch anywhere): every row native for every bundle
    saved = dict(kernel_table.SPECS)
    try:
        for key, spec in list(kernel_table.SPECS.items()):
            if key[1] == (9, 0):
                kernel_table.SPECS[key] = dataclasses.replace(
                    spec, available=True, bundles=None, native_ops=None
                )
        assert served_gaps((9, 0), "high_precision") == []
    finally:
        kernel_table.SPECS.clear()
        kernel_table.SPECS.update(saved)


def test_the_layer_chunk_cap_is_the_table_value_on_hopper_and_ampere_only():
    for arch in ((9, 0), (8, 0)):
        assert chunk_rows_cap(arch) == CHUNK_ROWS_CAP_BY_ARCH[arch]
    assert (
        chunk_rows_cap((10, 0)) is None
        and chunk_rows_cap((10, 3)) is None
        and chunk_rows_cap(None) is None
    )


def test_without_the_cute_dsl_every_arch_is_one_typed_gap(monkeypatch):
    """A process where ``cutlass.cute`` does not import: ONE gap whatever the route data says, and the refusal carries code ``cute_dsl_unavailable`` (the route was
    admitted on such a process and every stage planned its torch reference)."""
    monkeypatch.setattr(step_module, "_DSL_PROBE", [False])
    for arch in ((10, 0), (10, 3), (9, 0), (8, 0)):
        assert served_gaps(arch, "default") == [CUTE_DSL_GAP]
        err = arch_error(_pipe(arch))
        assert (
            isinstance(err, ArchitectureRefused)
            and err.code == "cute_dsl_unavailable"
            and "cannot be imported" in str(err)
        )
        with pytest.raises(ArchitectureRefused):
            DomainStep(_pipe(arch), 0, 1)
    assert arch_error(_pipe(None)) is None  # the CPU torch reference (no arch) is never refused


def test_a_process_with_the_cute_dsl_removed_refuses_typed():
    """The real thing: a fresh interpreter where ``cutlass`` cannot import (``sys.modules`` blocks it, i.e. the DSL path removed)."""
    code = (
        "import sys; sys.modules['cutlass'] = None; sys.modules['cutlass.cute'] = None\n"
        "from types import SimpleNamespace\n"
        "from nvalchemi_models.models.chi._backends.cute.domain_decomposition import step as S\n"
        "assert S.served_gaps((10, 3), 'high_precision') == [S.CUTE_DSL_GAP], S.served_gaps((10, 3), 'high_precision')\n"
        "e = S.arch_error(SimpleNamespace(device='cuda', arch=(10, 3), precision='high_precision'))\n"
        "assert e is not None and e.code == 'cute_dsl_unavailable', e\n"
        "print('DSL_REMOVED_OK')\n"
    )
    argv = [sys.executable, "-c", code]  # fixed argv, no untrusted input
    r = subprocess.run(argv, capture_output=True, text=True, timeout=600, check=False)  # noqa: S603
    assert r.returncode == 0 and "DSL_REMOVED_OK" in r.stdout, r.stdout + r.stderr
