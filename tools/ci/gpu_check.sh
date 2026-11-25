#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Check the GPU of a CI job.
#
#     bash tools/ci/gpu_check.sh            # before the install: nvidia-smi only
#     bash tools/ci/gpu_check.sh --torch    # after the install: print and probe torch
#
# The job variables name the SKU: EXPECTED_GPU (a bash glob on the name),
# EXPECTED_PCI_ID, EXPECTED_MEMORY_MIB (a glob) and EXPECTED_CAPABILITY (for
# example 9.0). A name alone does not give the platform, so all four are checked.
#
# Exit 75: no GPU, more than one GPU, or a failed probe. That is a node fault,
# and the CI job retries it once. Exit 1: the node is the wrong SKU.
# A wrong SKU is a query or pin error, so it never retries.

set -euo pipefail

_expected_gpu="${EXPECTED_GPU:-*}"
_expected_pci_id="${EXPECTED_PCI_ID:-}"
_expected_memory="${EXPECTED_MEMORY_MIB:-*}"
_expected_capability="${EXPECTED_CAPABILITY:-}"

fault() { echo "FAIL: $1 on $(hostname), node fault" >&2; exit 75; }
wrong() { echo "FAIL: $1 (wrong SKU)" >&2; exit 1; }

echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
command -v nvidia-smi >/dev/null 2>&1 || fault "nvidia-smi is not on PATH"

if [[ "${1:-}" != "--torch" ]]; then
    nvidia-smi --query-gpu=index,name,pci.device_id,memory.total,compute_cap,driver_version --format=csv \
        || fault "nvidia-smi failed"
    mapfile -t _gpus < <(nvidia-smi --query-gpu=name --format=csv,noheader)
    [[ "${#_gpus[@]}" -eq 1 ]] || fault "expected 1 GPU, found ${#_gpus[@]}"
    # shellcheck disable=SC2053  # the right side is a glob on purpose
    [[ "${_gpus[0]}" == $_expected_gpu ]] || wrong "GPU '${_gpus[0]}' does not match '$_expected_gpu'"
    # pci.device_id is "0x" plus 4 hex digits of the device and 4 of the vendor.
    _pci_id="$(nvidia-smi --query-gpu=pci.device_id --format=csv,noheader)"
    _pci_id="${_pci_id,,}"
    _pci_id="${_pci_id:0:6}"
    if [[ -n "$_expected_pci_id" && "$_pci_id" != "${_expected_pci_id,,}" ]]; then
        wrong "PCI device id '$_pci_id' is not '$_expected_pci_id'"
    fi
    _memory="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"
    _memory="${_memory//[[:space:]]/}"
    # shellcheck disable=SC2053  # the right side is a glob on purpose
    [[ "$_memory" == $_expected_memory ]] || wrong "GPU memory '$_memory' MiB does not match '$_expected_memory'"
    _capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '[:space:]')"
    if [[ -n "$_expected_capability" && "$_capability" != "$_expected_capability" ]]; then
        wrong "compute capability '$_capability' is not '$_expected_capability'"
    fi
    echo "gpu_check: nvidia-smi OK (${_gpus[0]}, $_pci_id, $_memory MiB, sm $_capability)"
    exit 0
fi

# The probe runs the job's own torch, so a wheel without kernels for this
# architecture fails here and not in the middle of the tests.
# Exit 3 from the probe is a wrong capability (no retry). Any other failure is
# a node or driver fault (exit 75, retried once).
set +e
EXPECTED_CAPABILITY="$_expected_capability" .venv/bin/python - <<'PY'
import os
import sys

import torch

name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
props = torch.cuda.get_device_properties(0)
print("gpu_check device:", name, f"capability={major}.{minor}", f"memory={props.total_memory // 2**20} MiB")
print("gpu_check torch:", torch.__version__, "torch.version.cuda:", torch.version.cuda)
print("gpu_check arch_list:", torch.cuda.get_arch_list())
expected = os.environ.get("EXPECTED_CAPABILITY")
if expected and expected != f"{major}.{minor}":
    print(f"torch reports capability {major}.{minor}, expected {expected}", file=sys.stderr)
    sys.exit(3)
x = torch.ones(256, 256, device="cuda")
print("gpu_check matmul probe:", float((x @ x).sum()))
PY
_probe_status=$?
set -e
case "$_probe_status" in
    0) ;;
    3) wrong "torch reports a compute capability other than '$_expected_capability'" ;;
    *) fault "torch GPU probe failed (exit $_probe_status)" ;;
esac
