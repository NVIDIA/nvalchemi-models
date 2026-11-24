#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build the test environment of a CI job. run_tests.sh sources this file:
#
#     source tools/ci/install_env.sh
#
# CUDA_EXTRA (cu12 or cu13) picks the torch build. The CUDA image has no Python,
# so the file installs a pinned uv, and uv installs CPython (UV_PYTHON) and the
# environment from uv.lock.
#
# After the sync, never call a bare "uv run": it syncs again without the extra
# and swaps torch to the cu130 build. Use "uv run --no-sync" or .venv/bin/python.
#
# Sets VIRTUAL_ENV and PATH. Exits 76 when the install stalls
# past INSTALL_LIMIT_SECONDS, which the CI job retries once.

: "${CUDA_EXTRA:?CUDA_EXTRA must be cu12 or cu13}"

UV_VERSION="0.12.6"
UV_SHA256="8681d8921e7d520fb368991dcf5f9c1905b80f5bf2a265a0ed085c8d8e342477" # uv-x86_64-unknown-linux-gnu.tar.gz

# The build directory belongs to another user ID in the container, so git
# refuses it. This marks it safe for this job without writing to a home directory.
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=safe.directory
export GIT_CONFIG_VALUE_0="$PWD"

if ! command -v uv >/dev/null 2>&1; then
    _uv_dir="$PWD/.uv-bin"
    mkdir -p "$_uv_dir"
    curl -fsSL -o "$_uv_dir/uv.tar.gz" \
        "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
    echo "${UV_SHA256}  $_uv_dir/uv.tar.gz" | sha256sum -c -
    tar -xzf "$_uv_dir/uv.tar.gz" -C "$_uv_dir" --strip-components=1
    export PATH="$_uv_dir:$PATH"
fi
uv --version

_install_limit="${INSTALL_LIMIT_SECONDS:-1200}"
set +e
timeout -k 60 "$_install_limit" bash -c '
    uv sync --frozen --extra dev --extra "$CUDA_EXTRA" &&
    uv pip install -r tools/bench_requirements.txt
'
_install_status=$?
set -e
if [[ $_install_status -eq 124 || $_install_status -eq 137 ]]; then
    # 124 is the timeout, 137 the kill that -k 60 sends if uv ignores TERM.
    echo "FAIL: the package install did not finish in ${_install_limit} s (stalled download)." >&2
    return 76 2>/dev/null || exit 76
elif [[ $_install_status -ne 0 ]]; then
    # A real install error is not a stall, so it keeps its exit code and does not retry.
    exit "$_install_status"
fi

export VIRTUAL_ENV="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}"
export PATH="$VIRTUAL_ENV/bin:$PATH"
