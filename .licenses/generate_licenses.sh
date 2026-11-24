#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Regenerate the dependency license inventory from the locked default (no CUDA
# extra), CUDA 12 and CUDA 13 project environments and the locked upstream
# conversion environments under tools/upstream_envs.

set -euo pipefail

LICENSE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$LICENSE_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-3.14}"
REUSE_ENV="${REUSE_ENV:-0}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/nvalchemi-models-licenses.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
ENV_ROOT="${LICENSE_ENV_ROOT:-$TMP_DIR/environments}"
DEFAULT_ENV="${DEFAULT_ENV:-$ENV_ROOT/default}"
CU12_ENV="${CU12_ENV:-$ENV_ROOT/cu12}"
CU13_ENV="${CU13_ENV:-$ENV_ROOT/cu13}"
UPSTREAM_PYTHON="${UPSTREAM_PYTHON:-3.12}"
UPSTREAM_ENV_ROOT="${UPSTREAM_ENV_ROOT:-$ENV_ROOT/upstream}"
UPSTREAM_FAMILIES=(aimnet2 mace sevennet uma)

if [[ "$REUSE_ENV" != "1" ]]; then
    echo ">>> syncing locked default environment (no CUDA extra) at $DEFAULT_ENV"
    UV_PROJECT_ENVIRONMENT="$DEFAULT_ENV" uv sync --locked --extra dev --python "$PYTHON"
    echo ">>> syncing locked CUDA 12 environment at $CU12_ENV"
    UV_PROJECT_ENVIRONMENT="$CU12_ENV" uv sync --locked --extra dev --extra cu12 --python "$PYTHON"
    echo ">>> syncing locked CUDA 13 environment at $CU13_ENV"
    UV_PROJECT_ENVIRONMENT="$CU13_ENV" uv sync --locked --extra dev --extra cu13 --python "$PYTHON"
    for family in "${UPSTREAM_FAMILIES[@]}"; do
        echo ">>> syncing locked upstream $family environment at $UPSTREAM_ENV_ROOT/$family"
        UV_PROJECT_ENVIRONMENT="$UPSTREAM_ENV_ROOT/$family" \
            uv sync --locked --project "tools/upstream_envs/$family" --python "$UPSTREAM_PYTHON"
    done
else
    [[ -x "$DEFAULT_ENV/bin/python" ]] || { echo "missing Python in DEFAULT_ENV=$DEFAULT_ENV" >&2; exit 2; }
    [[ -x "$CU12_ENV/bin/python" ]] || { echo "missing Python in CU12_ENV=$CU12_ENV" >&2; exit 2; }
    [[ -x "$CU13_ENV/bin/python" ]] || { echo "missing Python in CU13_ENV=$CU13_ENV" >&2; exit 2; }
    for family in "${UPSTREAM_FAMILIES[@]}"; do
        [[ -x "$UPSTREAM_ENV_ROOT/$family/bin/python" ]] || {
            echo "missing Python in UPSTREAM_ENV_ROOT/$family=$UPSTREAM_ENV_ROOT/$family" >&2; exit 2;
        }
    done
fi

ENV_ARGS=("default=$DEFAULT_ENV/bin/python" "cu12=$CU12_ENV/bin/python" "cu13=$CU13_ENV/bin/python")
for family in "${UPSTREAM_FAMILIES[@]}"; do
    ENV_ARGS+=("upstream-$family=$UPSTREAM_ENV_ROOT/$family/bin/python")
done

echo ">>> collecting pip-licenses inventory for ${#ENV_ARGS[@]} environments"
# --with-system keeps locked packages that pip-licenses otherwise hides as its
# own tooling (setuptools, prettytable, wcwidth, pip, wheel).
for entry in "${ENV_ARGS[@]}"; do
    uvx pip-licenses@4.2.0 --python "${entry#*=}" --format=json --with-license-file --with-urls --with-system > "$TMP_DIR/${entry%%=*}.json"
done

python - "$TMP_DIR" "$LICENSE_DIR" "${ENV_ARGS[@]}" <<'PY'
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

tmp_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
environments = dict(argument.split("=", 1) for argument in sys.argv[3:])
# Project environments: the default install and the two CUDA extras. Records
# with any of these labels are runtime/dev records.
project_environments = {"default", "cu12", "cu13"}
normalise = lambda name: re.sub(r"[-_.]+", "-", (name or "").lower())

# First-party NVIDIA projects in this repository are not third-party records.
first_party = {"nvalchemi-models"}
for project in sorted((out_dir.parent / "tools" / "upstream_envs").glob("*/pyproject.toml")):
    match = re.search(r'(?m)^name\s*=\s*"([^"]+)"', project.read_text(encoding="utf-8"))
    if match:
        first_party.add(normalise(match.group(1)))

override_config = json.loads((out_dir / "license-overrides.json").read_text(encoding="utf-8"))
overrides = override_config["overrides"]
url_overrides = {normalise(name): url for name, url in override_config.get("url_overrides", {}).items()}
summary_license_displays = {
    normalise(name): value
    for name, value in override_config.get("summary_license_displays", {}).items()
}
raw_rows = {
    env: json.loads((tmp_dir / f"{env}.json").read_text(encoding="utf-8"))
    for env in environments
}

# pip-licenses 4.2 reads metadata from the locked interpreter, while this
# supplement preserves PEP 639 expressions and files it does not discover.
metadata_reader = r'''import hashlib, importlib.metadata as md, json, re, sys
rows = []
for dist in md.distributions():
    name = dist.metadata.get("Name")
    version = dist.version
    documents = []
    for entry in sorted(dist.files or [], key=str):
        relative = str(entry).replace("\\", "/")
        lowered = relative.lower()
        if ".dist-info/licenses/" not in lowered and not re.search(
            r"\.dist-info/(?:license|licence|copying|notice)(?:\.[^/]*)?$", lowered
        ):
            continue
        path = dist.locate_file(entry)
        if not path.is_file():
            continue
        try:
            content = path.read_bytes()
            text = content.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        documents.append({
            "path": relative,
            "sha256": hashlib.sha256(content).hexdigest(),
            "text": text,
        })
    rows.append({
        "name": name,
        "version": version,
        "license_expression": dist.metadata.get("License-Expression"),
        "legacy_license": dist.metadata.get("License"),
        "description": dist.metadata.get("Description", ""),
        "documents": documents,
    })
print(json.dumps(rows))'''

def stable_license_path(value, env_python):
    if not value or value.strip().upper() == "UNKNOWN":
        return "UNKNOWN"
    normalized = value.replace("\\", "/")
    marker = "/site-packages/"
    if marker in normalized:
        return normalized.split(marker, 1)[1]
    return normalized

merged = {}
unresolved = []
counts = {}
for env, python in environments.items():
    rows = raw_rows[env]
    counts[env] = sum(normalise(row["Name"]) not in first_party for row in rows)
    installed = json.loads(subprocess.check_output([python, "-c", metadata_reader], text=True))
    metadata = {
        (normalise(row["name"]), row["version"]): row
        for row in installed
        if row.get("name") and row.get("version")
    }
    for original in rows:
        row = dict(original)
        name = row["Name"]
        version = row["Version"]
        key = (normalise(name), version)
        if key[0] in first_party:
            continue
        package_meta = metadata.get(key, {})
        expression = package_meta.get("license_expression")
        docs = package_meta.get("documents", [])
        override = overrides.get(key[0], {}).get("versions", {}).get(version)
        url_override = url_overrides.get(key[0])

        if expression:
            row["License"] = expression
            row["LicenseExpression"] = expression
            row["LicenseSource"] = "License-Expression from installed distribution METADATA"
        elif override:
            row["License"] = override["license"]
            row["LicenseSource"] = override["evidence"]
            if row.get("URL", "UNKNOWN").strip().upper() == "UNKNOWN":
                row["URL"] = override["url"]
            if (row.get("LicenseText") or "").strip().upper() == "UNKNOWN":
                row["LicenseText"] = override["license_text"]
            if (row.get("LicenseFile") or "").strip().upper() == "UNKNOWN":
                row["LicenseFile"] = override["license_file"]
        else:
            candidates = [row.get("License"), package_meta.get("legacy_license")]
            lic = next((value.strip() for value in candidates if value and value.strip().upper() != "UNKNOWN" and "\n" not in value and len(value.strip()) <= 100), "")
            if not lic:
                unresolved.append(f"{name}=={version} ({env}): no SPDX expression or exact-version override")
            else:
                row["License"] = lic
            row["LicenseSource"] = "pip-licenses package metadata"

        if url_override:
            row["URL"] = url_override

        row["LicenseFile"] = stable_license_path(row.get("LicenseFile"), python)
        text = (row.get("LicenseText") or "").strip()
        if docs:
            row["LicenseFile"] = "; ".join(document["path"] for document in docs)
            row["LicenseText"] = "\n\n".join(
                f"[{document['path']} | SHA256 {document['sha256']}]\n{document['text'].rstrip()}"
                for document in docs
            )
            text = row["LicenseText"].strip()
        if not text or text.upper() == "UNKNOWN":
            if override and override.get("license_text"):
                row["LicenseText"] = override["license_text"]
            elif package_meta.get("description"):
                match = re.search(
                    r"(?ims)^COPYRIGHT\s*\n[-]+\s*\n(?P<notice>.*?)(?=^RELEASE NOTES\s*\n[-]+|\Z)",
                    package_meta["description"],
                )
                if match and (package_meta.get("legacy_license") or "").strip().upper() == "BSD":
                    row["LicenseText"] = (
                        "Versioned package description (installed distribution METADATA, "
                        f"{name}=={version}):\n" + match.group("notice").strip()
                    )
                    row["LicenseFile"] = "METADATA: Description (BSD notice and license)"
                else:
                    unresolved.append(f"{name}=={version} ({env}): no bundled license text or sourced notice")
            else:
                unresolved.append(f"{name}=={version} ({env}): no bundled license text or sourced notice")
        row["Environments"] = [env]
        if docs:
            row["LicenseDocuments"] = docs

        # Merge only identical name/version records. Distinct CUDA wheel versions
        # remain separate; conflicting metadata for the same identity stays visible.
        signature_row = dict(row)
        signature_row.pop("Environments", None)
        signature = json.dumps(signature_row, sort_keys=True, ensure_ascii=False)
        merge_key = (key[0], version, signature)
        if merge_key in merged:
            merged[merge_key]["Environments"].append(env)
        else:
            merged[merge_key] = row

# Packages locked only behind another platform's marker (for example Windows)
# are absent from these Linux environments. Their exact-version evidence comes
# from license-overrides.json and must match an entry in each labelled lock.
installed = {(normalise(row["Name"]), row["Version"]) for row in merged.values()}
for name, spec in override_config.get("platform_records", {}).items():
    for version, record in spec["versions"].items():
        if (normalise(name), version) in installed:
            continue
        for env in record["environments"]:
            family = env.removeprefix("upstream-")
            lock = out_dir.parent / ("uv.lock" if env in project_environments else f"tools/upstream_envs/{family}/uv.lock")
            if f'name = "{name}"\nversion = "{version}"' not in lock.read_text(encoding="utf-8"):
                raise SystemExit(f"platform record {name}=={version} is not locked for {env}")
        merged[(normalise(name), version, "platform")] = {
            "Name": name,
            "Version": version,
            "Environments": list(record["environments"]),
            "EnvironmentNote": record["environment_note"],
            "License": record["license"],
            "LicenseSource": record["evidence"],
            "LicenseFile": record["license_file"],
            "LicenseText": record["license_text"],
            "LicenseDocuments": [dict(document) for document in record["license_documents"]],
            "URL": record["url"],
        }

if unresolved:
    raise SystemExit("Unresolved license inventory entries:\n" + "\n".join(sorted(set(unresolved))))

data = list(merged.values())
for row in data:
    row["Environments"] = sorted(set(row["Environments"]))
    if (row.get("License") or "").strip().upper() == "UNKNOWN":
        raise SystemExit(f"UNKNOWN license remains for {row['Name']}=={row['Version']}")
    if (row.get("LicenseText") or "").strip().upper() == "UNKNOWN":
        raise SystemExit(f"UNKNOWN license text remains for {row['Name']}=={row['Version']}")
data.sort(key=lambda row: (row["License"].lower(), row["Name"].lower(), row["Version"], row["Environments"]))

# LicenseText already contains the selected full license/notice text. Keep the
# document path and digest as provenance without duplicating every document's
# full text in the emitted JSON.
for row in data:
    for document in row.get("LicenseDocuments", []):
        document.pop("text", None)

runtime_data = [
    row for row in data if project_environments.intersection(row["Environments"])
]
upstream_data = [
    row for row in data if not project_environments.intersection(row["Environments"])
]

def details_file(row):
    if project_environments.intersection(row["Environments"]):
        return "details.json"
    return "details-upstream.json"

def short(value, row):
    value = (value or "").strip()
    if "\n" in value or len(value) > 60:
        return f"<full text; see {details_file(row)}>"
    return value or "UNKNOWN"

def environment_label(row):
    label = ", ".join(row["Environments"])
    return f"{label} ({row['EnvironmentNote']})" if row.get("EnvironmentNote") else label

columns = ["Name", "Version", "Environments", "License", "URL"]
def summary_license(row):
    override = summary_license_displays.get(normalise(row["Name"]))
    if override and row["License"] == override["expression"]:
        return override["display"]
    return short(row["License"], row)

summary_rows = [
    [row["Name"], row["Version"], environment_label(row), summary_license(row), row.get("URL") or "UNKNOWN"]
    for row in data
]
widths = [max(len(columns[i]), *(len(row[i]) for row in summary_rows)) for i in range(len(columns))]
render = lambda row: "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(columns))) + " |"
summary_content = "\n".join([
    render(columns),
    "|" + "|".join("-" * (width + 2) for width in widths) + "|",
    *(render(row) for row in summary_rows),
]) + "\n"

def render_attributions(rows):
    blocks = []
    for row in rows:
        blocks.append("\n".join([
            row["Name"],
            row["Version"],
            "Environments: " + environment_label(row),
            row["License"],
            row.get("LicenseFile") or "UNKNOWN",
            row.get("LicenseText") or "UNKNOWN",
        ]))
    return "\n\n".join(blocks) + "\n"

generated_files = {
    "details.json": json.dumps(runtime_data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    "details-upstream.json": json.dumps(upstream_data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    "Third_party_attr.txt": render_attributions(runtime_data),
    "Third_party_attr_upstream.txt": render_attributions(upstream_data),
}
(out_dir / "summary.md").write_text(summary_content, encoding="utf-8")
for filename, content in generated_files.items():
    (out_dir / filename).write_text(content, encoding="utf-8")

print(
    f">>> done: {len(data)} third-party package/version records; "
    + f"runtime/dev={len(runtime_data)}; upstream-only={len(upstream_data)}; "
    + "; ".join(f"{env}={counts[env]} rows" for env in environments)
)
print(">>> each row retains its environment labels; no UNKNOWN license or license text remains")
PY
