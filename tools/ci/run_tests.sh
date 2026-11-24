#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the tests of one CI job.
#
#     bash tools/ci/run_tests.sh
#
# PYTEST_MARKERS is the -m expression ("" selects everything). CUDA_EXTRA and
# the EXPECTED_* variables come from the CI job. JUnit goes to the
# project directory.

set -euo pipefail

bash tools/ci/gpu_check.sh
# shellcheck source=tools/ci/install_env.sh
source tools/ci/install_env.sh
bash tools/ci/gpu_check.sh --torch

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1

case "${NVALCHEMI_CHECK_NUMERICAL_REFERENCES:-0}" in
    1)
        .venv/bin/python -m tools.generate_numerical_references --check
        ;;
    0)
        ;;
    *)
        echo "NVALCHEMI_CHECK_NUMERICAL_REFERENCES must be 0 or 1" >&2
        exit 2
        ;;
esac

echo "pytest_markers='${PYTEST_MARKERS:-}'"
pytest_args=(
    -m "${PYTEST_MARKERS:-}"
    --require-cuda
    --junitxml=report.xml
    -v -rs
    -n 8
    --dist=load
    --max-worker-restart=0
)
case "${NVALCHEMI_COLLECT_COVERAGE:-0}" in
    1)
        pytest_args+=(
            --cov=nvalchemi_models
            --cov-report=term-missing
            --cov-report=xml:nvalchemi_models.coverage.xml
            --cov-report=html:htmlcov
            --cov-fail-under="${COVERAGE_FAIL_UNDER:-70}"
        )
        ;;
    0)
        ;;
    *)
        echo "NVALCHEMI_COLLECT_COVERAGE must be 0 or 1" >&2
        exit 2
        ;;
esac
.venv/bin/python -m pytest "${pytest_args[@]}"
