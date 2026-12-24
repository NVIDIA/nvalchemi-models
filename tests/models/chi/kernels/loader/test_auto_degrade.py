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

"""``kernel_impl='auto'`` on a CUDA device no bundle loads on resolves to the plain-torch reference, logged once (CPU test: the device facts are monkeypatched); a bundle that loads leaves ``auto`` alone; an explicit ``reference`` is untouched."""

from __future__ import annotations

import logging

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _operations as ck


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    monkeypatch.setattr(ck, "_WARNED", set())
    monkeypatch.setattr(ck, "_FILE_PRESENT", {})
    monkeypatch.setattr(ck, "_AUTO_REFERENCE", False)
    old = ck.kernel_impl()
    yield
    ck.set_kernel_impl(old)


def test_absent_bundles_resolve_auto_to_reference_and_log_once(fake_cuda, monkeypatch, caplog):
    monkeypatch.setattr(
        ck,
        "bundle_arch_refusal",
        lambda *a, **k: "bundle x: no kernel for sm_103a (declared: nothing)",
    )
    assert ck.no_bundle_reason(0) is not None
    ck.set_kernel_impl("auto")
    with caplog.at_level(logging.WARNING):
        assert ck.resolve_auto_impl() == "reference"
        assert (
            ck.configured_kernel_impl() == "auto"
        )  # the switch snapshot keeps the configured mode (a conftest reset to auto still matches)
        ck.set_kernel_impl("auto")
        assert ck.kernel_impl() == "reference"
        assert ck.resolve_auto_impl() == "reference"
    lines = [r for r in caplog.records if "kernel_impl_auto_reference" in r.getMessage()]
    assert len(lines) == 1


def test_missing_bundle_files_resolve_auto_to_reference(fake_cuda, monkeypatch):
    class _Gone:
        def is_file(self):
            return False

    for spec in ck.CUTE_SPECS.values():
        monkeypatch.setattr(type(spec), "path", property(lambda self: _Gone()), raising=False)
    ck.set_kernel_impl("auto")
    assert ck.resolve_auto_impl() == "reference"


def test_installed_bundles_keep_auto(fake_cuda, monkeypatch, tmp_path):
    entry = tmp_path / "entry.py"
    entry.touch()  # a bundle entry file that exists (the test does not depend on this tree shipping bundles)
    for spec in ck.CUTE_SPECS.values():
        monkeypatch.setattr(type(spec), "path", property(lambda self: entry), raising=False)
    monkeypatch.setattr(ck, "bundle_arch_refusal", lambda *a, **k: None)
    assert ck.no_bundle_reason(0) is None
    ck.set_kernel_impl("auto")
    assert ck.resolve_auto_impl() == "auto"


def test_explicit_reference_is_untouched_and_cpu_is_not_resolved(monkeypatch):
    monkeypatch.setattr(
        ck, "_AUTO_REFERENCE", False
    )  # a process-wide install fact of an earlier resolution does not leak in
    monkeypatch.setattr(ck, "_WARNED", set())
    old = ck.kernel_impl()
    try:
        ck.set_kernel_impl("reference")
        assert ck.resolve_auto_impl() == "reference"
        ck.set_kernel_impl("auto")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert ck.no_bundle_reason() is None
        assert ck.resolve_auto_impl() == "auto"
    finally:
        ck.set_kernel_impl(old)
