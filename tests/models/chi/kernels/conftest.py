# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kernel tests run the same tiny fixtures as the release-bundle tests (16 / 32-row packs, small slot counts): they share its
small-envelope fixture."""

from tests.models.chi.backends.cute.conftest import _small_fixture_envelope  # noqa: F401
