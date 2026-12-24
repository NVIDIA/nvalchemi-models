# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The release contract's typed plan refusal for the shapes this folder does not serve (``reason`` + stable ``code``)."""

try:
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
except ImportError:  # pragma: no cover

    class BundleUnsupported(Exception):
        def __init__(self, reason, code="unsupported"):
            super().__init__(reason)
            self.reason, self.code = reason, code
