#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run and verify the four trained MACE parity cases for one exact GPU family.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash tools/ci/qualify_mace_gpu.sh --architecture sm80|sm90 --junitxml PATH

Requires NVALCHEMI_MACE_GPU_CHECKPOINT and NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256.
EOF
}

architecture=""
junitxml=""
while (($#)); do
    case "$1" in
        --architecture)
            (($# >= 2)) || { usage >&2; exit 2; }
            architecture="$2"
            shift 2
            ;;
        --junitxml)
            (($# >= 2)) || { usage >&2; exit 2; }
            junitxml="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$architecture" in
    sm80|sm90) ;;
    *)
        echo "--architecture must be sm80 or sm90" >&2
        exit 2
        ;;
esac
if [[ -z "$junitxml" ]]; then
    echo "--junitxml is required" >&2
    exit 2
fi

checkpoint="${NVALCHEMI_MACE_GPU_CHECKPOINT:-}"
expected_sha256="${NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256:-}"
if [[ -z "$checkpoint" || ! -f "$checkpoint" ]]; then
    echo "NVALCHEMI_MACE_GPU_CHECKPOINT must name an existing file" >&2
    exit 2
fi
if [[ ! "$expected_sha256" =~ ^[0-9a-f]{64}$ ]]; then
    echo "NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256 must be lowercase SHA256 hex" >&2
    exit 2
fi

actual_sha256="$(sha256sum -- "$checkpoint" | cut -d ' ' -f 1)"
if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    echo "trained MPA0 checkpoint SHA256 $actual_sha256 does not match the supplied digest" >&2
    exit 1
fi
printf 'checkpoint_path=%s\ncheckpoint_sha256=%s\n' "$checkpoint" "$actual_sha256"

# Run the same full checkpoint preflight used by ordinary pytest before any model load.
python - <<'PY'
from tests.models.mace.test_optimized_gpu import _verified_trained_checkpoint

identity = _verified_trained_checkpoint()
print(f"checkpoint_path={identity.path}")
print(f"checkpoint_sha256={identity.sha256}")
print(f"upstream_source_sha256={identity.source_sha256}")
PY

node_ids=()
for outputs in ef efs; do
    for derivatives in separate complete; do
        node_ids+=(
            "tests/models/mace/test_optimized_gpu.py::test_real_mpa_stack_live_periodic_graphs_match_native[${architecture}-${outputs}-${derivatives}]"
        )
    done
done

mkdir -p "$(dirname "$junitxml")"
temporary_junit="$(mktemp "${junitxml}.tmp.XXXXXX")"
set +e
env -u PYTEST_ADDOPTS python -m pytest \
    --require-cuda -n 0 -v -rs --junitxml "$temporary_junit" "${node_ids[@]}"
pytest_status=$?
set -e
if [[ -s "$temporary_junit" ]]; then
    mv -- "$temporary_junit" "$junitxml"
else
    rm -- "$temporary_junit"
    if ((pytest_status == 0)); then
        echo "trained MACE pytest produced no JUnit report" >&2
        exit 1
    fi
fi
if ((pytest_status != 0)); then
    echo "trained MACE pytest exited with status $pytest_status" >&2
    exit "$pytest_status"
fi

python - "$junitxml" "$architecture" <<'PY'
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1])
architecture = sys.argv[2]
try:
    root = ET.parse(path).getroot()
except (OSError, ET.ParseError) as error:
    raise SystemExit(f"invalid trained MACE JUnit report: {error}") from error
testcases = root.findall(".//testcase")
expected = Counter(
    f"test_real_mpa_stack_live_periodic_graphs_match_native[{architecture}-{outputs}-{derivatives}]"
    for outputs in ("ef", "efs")
    for derivatives in ("separate", "complete")
)
actual = Counter(testcase.attrib.get("name", "") for testcase in testcases)
if actual != expected:
    raise SystemExit(f"JUnit cases differ: expected={sorted(expected.elements())}, actual={sorted(actual.elements())}")
for testcase in testcases:
    if any(testcase.find(tag) is not None for tag in ("skipped", "failure", "error")):
        raise SystemExit(f"JUnit case did not pass: {testcase.attrib.get('name')}")
for suite in ([root] if root.tag == "testsuite" else root.findall(".//testsuite")):
    for attribute in ("failures", "errors", "skipped"):
        if int(suite.attrib.get(attribute, "0")) != 0:
            raise SystemExit(f"JUnit suite reports {attribute}={suite.attrib[attribute]}")
print(f"verified_junit_passes={len(testcases)} verified_junit_skips=0 architecture={architecture}")
PY
