# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot successful capacity-benchmark JSONL rows without model dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from ._protocol import AIMNET2_COMPARISON_VARIANTS, AIMNET2_NSE_MODEL

_MODEL_STYLE = {
    "sevennet-omni-i8": ("SevenNet-Omni-I8", "*", "#3b3d7f"),
    "sevennet-omni-i12": ("SevenNet-Omni-I12", "h", "#22b8c7"),
    "sevennet-omni": ("SevenNet-Omni", ">", "#9aa000"),
    "sevennet-mf-ompa": ("SevenNet-MF-OMPA", "^", "#2ca02c"),
    "sevennet-omat": ("SevenNet-OMAT", "<", "#7f7f7f"),
    "sevennet-l3i5": ("SevenNet-l3i5", "s", "#ff7f0e"),
    "mace-mpa-0": ("MACE-MPA-0", "p", "#304e80"),
    "sevennet-0-2024-07": ("SevenNet-0", "o", "#1f77b4"),
    "sevennet-nano-6.0": ("SevenNet-Nano-6.0", "X", "#df70c3"),
    "sevennet-nano-5.5": ("SevenNet-Nano-5.5", "P", "#8c564b"),
    "sevennet-nano-5.0": ("SevenNet-Nano-5.0", "D", "#9467bd"),
    "sevennet-nano-4.5": ("SevenNet-Nano-4.5", "v", "#d62728"),
    "aimnet2-wB97M-member-0": ("AIMNet2", "h", "#6a3d9a"),
    AIMNET2_NSE_MODEL: ("AIMNet2-NSE", "H", "#b159a4"),
    "uma-s-1p2p1-omat": ("UMA-S-1.2.1 OMAT", "d", "#164a41"),
    "uma-m-1p1-omat": ("UMA-M-1.1 OMAT", "d", "#228b68"),
}

_UMA_S_MODEL = "uma-s-1p2p1-omat"
_UMA_M_MODEL = "uma-m-1p1-omat"

_MODE_TITLE = {"EFS": "Inference", "training": "Training"}
_EXECUTION_PATHS = {
    ("upstream", "eager"): ("Upstream (eager)", ":"),
    ("upstream", "compiled"): ("Upstream (compiled)", "--"),
    ("native", "eager"): ("Eager", "-"),
    ("native", "compiled"): ("Compiled", "-."),
    ("fastf32", "compiled"): ("FastF32 (compiled)", "-"),
    ("aimnet2-canonical", "compiled"): ("AIMNet2 canonical Warp", "--"),
    ("aimnet2-cute", "compiled"): ("AIMNet2 CuTe", "-"),
    ("aimnet2-fallback", "compiled"): ("AIMNet2 CuTe → Warp fallback", ":"),
}


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse the benchmark JSONL input and plot output directory.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    argparse.Namespace
        Parsed ``input`` and ``output_dir`` paths.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Benchmark JSONL output")
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args(arguments)


def _number(value: object) -> float | None:
    """Convert a finite non-boolean numeric JSON value to a Python float.

    Parameters
    ----------
    value : object
        Candidate value from a benchmark result row.

    Returns
    -------
    float or None
        Finite numeric value as a float, or ``None`` for booleans, non-numbers,
        infinities, and NaNs.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def read_rows(path: Path) -> list[dict[str, object]]:
    """Read object rows from a JSON Lines benchmark result file.

    Parameters
    ----------
    path : pathlib.Path
        UTF-8 JSONL input file. Blank lines are ignored.

    Returns
    -------
    list[dict[str, object]]
        Parsed JSON objects in file order.

    Raises
    ------
    ValueError
        If a nonblank line contains a JSON value other than an object.
    json.JSONDecodeError
        If a nonblank line is not valid JSON.
    OSError
        If the file cannot be read.
    """
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object")
        rows.append(row)
    return rows


def successful_series(rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    """Group passing points by model, mode, execution, representation, and path.

    Supplied conditioning and provenance must agree within a series. A model
    cannot mix represented and unrepresented points.
    """
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, float]]] = defaultdict(list)
    sizes: dict[tuple[str, str, str, str, str], set[float]] = defaultdict(set)
    metadata: dict[tuple[str, str, str, str, str], dict[tuple[str, str], object]] = defaultdict(
        dict
    )
    model_representations: dict[str, str] = {}
    for row in rows:
        if row.get("status") != "PASS":
            continue
        _require_capacity_row(row)
        model = row.get("model")
        mode = row.get("mode")
        execution = row.get("execution", "")
        atom_count = _number(row.get("atom_count"))
        median_ms = _number(row.get("median_ms"))
        memory = _number(row.get("incremental_allocated_bytes"))
        representation = _representation(row)
        if (
            not all(isinstance(value, str) and value for value in (model, mode))
            or not isinstance(execution, str)
            or atom_count is None
            or median_ms is None
            or memory is None
            or atom_count <= 0
            or median_ms <= 0
            or memory < 0
        ):
            continue
        previous_representation = model_representations.setdefault(model, representation)
        if previous_representation != representation:
            raise ValueError(f"conflicting representation metadata for model {model!r}")
        identity = (model, mode, execution, representation)
        path = "upstream" if row.get("implementation") == "upstream" else "native"
        if row.get("variant") == "fastf32":
            path = "fastf32"
        elif row.get("variant") in AIMNET2_COMPARISON_VARIANTS:
            path = _aimnet2_path(row)
        key = (*identity, path)
        observations: dict[tuple[str, str], object] = {
            ("row", name): row[name]
            for name in (
                "variant",
                "task",
                "device",
                "charge",
                "spin_multiplicity",
                "unpaired_spin",
            )
            if name in row
        }
        observations[("row", "representation")] = representation
        for section in ("provenance", "versions"):
            values = row.get(section)
            if isinstance(values, dict):
                observations.update(
                    {
                        (section, name): value
                        for name, value in values.items()
                        if section != "provenance"
                        or name
                        in {
                            "source_sha256",
                            "native_sha256",
                            "git_commit",
                            "git_dirty",
                            "conditioning",
                            "measurement_runtime",
                        }
                    }
                )
        known = metadata[key]
        for name, value in observations.items():
            if name in known and known[name] != value:
                raise ValueError(f"conflicting {name[1]} metadata for capacity series {identity}")
            known[name] = value
        if atom_count in sizes[key]:
            raise ValueError(f"duplicate atom count {atom_count:g} for capacity series {identity}")
        sizes[key].add(atom_count)
        point = {
            "atom_count": atom_count,
            "time_us_per_atom": median_ms * 1000.0 / atom_count,
            "memory_gib": memory / 1024**3,
        }
        peak = _number(row.get("peak_allocated_bytes"))
        if peak is not None and peak >= 0:
            point["peak_memory_gib"] = peak / 1024**3
        first_call = _number(row.get("first_call_wall_ms"))
        if first_call is not None and first_call > 0:
            point["first_call_wall_ms"] = first_call
        grouped[key].append(point)

    series = []
    for key, points in sorted(grouped.items()):
        series.append(
            {
                "identity": key[:4],
                "path": key[4],
                "variant": metadata[key].get(("row", "variant"), ""),
                "points": sorted(points, key=lambda point: point["atom_count"]),
            }
        )
    return series


def _aimnet2_path(row: dict[str, object]) -> str:
    """Label the observed AIMNet2 backend and distinguish fallback requests."""
    proof = row.get("execution_proof")
    if (
        row.get("family") != "aimnet2"
        or row.get("implementation") != "native"
        or row.get("execution") != "compiled"
        or row.get("mode") != "EFS"
        or not isinstance(proof, dict)
        or proof.get("compile_derivatives") is not True
        or proof.get("cuda_graphs") is not False
    ):
        raise ValueError("AIMNet2 plot rows require observed backend and matched compiled EFS")
    route = (row["variant"], proof.get("backend"), proof.get("fallback"))
    if route == ("aimnet2-canonical", "canonical_warp", False):
        return "aimnet2-canonical"
    if route == ("aimnet2-cute", "cute", False):
        return "aimnet2-cute"
    if route == ("aimnet2-cute", "canonical_warp", True):
        return "aimnet2-fallback"
    raise ValueError("AIMNet2 plot row has inconsistent backend or fallback metadata")


def _representation(row: dict[str, object]) -> str:
    """Resolve an optional representation from the row or its provenance."""
    provenance = row.get("provenance")
    provenance_representation = (
        provenance.get("representation") if isinstance(provenance, dict) else None
    )
    row_representation = row.get("representation")
    values = [
        value
        for value in (row_representation, provenance_representation)
        if value not in (None, "")
    ]
    if any(not isinstance(value, str) for value in values):
        raise ValueError("representation metadata must be a string")
    if len(values) == 2 and values[0] != values[1]:
        raise ValueError("conflicting representation metadata between row and provenance")
    representation = values[0] if values else ""
    model = row.get("model")
    if model == _UMA_S_MODEL:
        representation = representation or "unmerged"
        if representation != "unmerged":
            raise ValueError("UMA-S plot rows must use the unmerged representation")
    elif model == _UMA_M_MODEL:
        proof = row.get("representation_proof")
        if (
            representation != "merged"
            or not isinstance(proof, dict)
            or proof.get("active_representation") != "merged"
        ):
            raise ValueError("UMA-M plot rows must prove the merged representation")
    return representation


def _require_capacity_row(row: dict[str, object]) -> None:
    """Check that a row identifies a supported capacity workload and execution.

    Parameters
    ----------
    row : dict[str, object]
        Candidate benchmark result row.

    Raises
    ------
    ValueError
        If the schema version, workload, mode, or execution is unsupported.
    """
    if (
        row.get("schema_version") not in (1, 2)
        or row.get("workload") != "alpha_quartz"
        or row.get("mode") not in {"EFS", "training"}
        or row.get("execution") not in {"eager", "compiled"}
        or (
            row.get("schema_version") == 2
            and row.get("implementation") not in {"upstream", "native"}
        )
    ):
        raise ValueError("plot input does not match the capacity contract")
    if row.get("model") == _UMA_M_MODEL and row.get("mode") != "EFS":
        raise ValueError("UMA-M plot rows support EFS inference only")
    if row.get("variant") == "fastf32" and (
        row.get("model") not in {_UMA_S_MODEL, _UMA_M_MODEL}
        or row.get("implementation") != "native"
        or row.get("execution") != "compiled"
        or row.get("mode") != "EFS"
    ):
        raise ValueError("FastF32 plot rows require compiled native UMA EFS")


def _model_styles(models: Iterable[str]) -> dict[str, tuple[str, str, str]]:
    """Return catalog styles and stable, distinct styles for selected other models."""
    selected = sorted(set(models))
    styles = {model: _MODEL_STYLE[model] for model in selected if model in _MODEL_STYLE}
    used = {(marker, color) for _, marker, color in styles.values()}
    markers = ("o", "s", "^", "v", "D", "P", "X", "*", "h", "<", ">", "8")
    colors = (
        "#e41a1c",
        "#377eb8",
        "#4daf4a",
        "#984ea3",
        "#ff7f00",
        "#a65628",
        "#f781bf",
        "#66c2a5",
        "#fc8d62",
        "#8da0cb",
    )
    choices = [(marker, color) for marker in markers for color in colors]
    available = [choice for choice in choices if choice not in used]
    for model in (value for value in selected if value not in _MODEL_STYLE):
        if not available:
            raise ValueError("too many unlisted models for distinct plot styles")
        digest = hashlib.sha256(model.encode("utf-8")).digest()
        start = int.from_bytes(digest[:8], "big") % len(choices)
        for offset in range(len(choices)):
            choice = choices[(start + offset) % len(choices)]
            if choice in available:
                available.remove(choice)
                styles[model] = (model, choice[0], choice[1])
                break
    return styles


def _plot_metric(
    series: list[dict[str, object]],
    *,
    mode: Literal["EFS", "training"],
    metric: Literal["time_us_per_atom", "memory_gib", "peak_memory_gib", "first_call_wall_ms"],
    output: Path,
    model_styles: dict[str, tuple[str, str, str]],
) -> None:
    """Render one mode/metric chart, skipping points without that metric."""
    selected = [
        item
        for item in series
        if item["identity"][1] == mode
        and any(_number(point.get(metric)) is not None for point in item["points"])
    ]
    if not selected:
        return

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sizes = sorted(
        {
            point["atom_count"]
            for item in selected
            for point in item["points"]
            if isinstance(point, dict) and _number(point.get(metric)) is not None
        }
    )
    positions = {size: index for index, size in enumerate(sizes)}
    with plt.style.context("seaborn-v0_8-whitegrid"):
        figure, axis = plt.subplots(figsize=(12, 7.5))
        figure.subplots_adjust(left=0.11, right=0.72, bottom=0.14, top=0.88)
        for item in sorted(
            selected,
            key=lambda item: (
                item["path"] != "upstream",
                item["path"] == "fastf32",
            ),
        ):
            points = [point for point in item["points"] if _number(point.get(metric)) is not None]
            identity = item["identity"]
            model, _, execution, _ = identity
            _, marker, color = model_styles[model]
            _, linestyle = _EXECUTION_PATHS[item["path"], execution]
            axis.plot(
                [positions[point["atom_count"]] for point in points],
                [point[metric] for point in points],
                color=color,
                marker=marker,
                markersize=8,
                markerfacecolor="none" if item["path"] == "upstream" else color,
                markeredgewidth=1.8,
                linewidth=2.3,
                linestyle=linestyle,
            )
        axis.set_xticks(range(len(sizes)), [f"{int(size):,}" for size in sizes])
        axis.set_xlabel("System size (atoms)", fontsize=16)
        if metric == "time_us_per_atom":
            axis.set_yscale("log")
            axis.set_ylabel("Time (µs/atom)", fontsize=16)
            title = f"{_MODE_TITLE[mode]} Time"
        elif metric == "first_call_wall_ms":
            axis.set_yscale("log")
            axis.set_ylabel("Synchronized first call (ms)", fontsize=16)
            title = "AIMNet2 New Padded Neighbor Capacity"
        elif metric == "peak_memory_gib":
            axis.set_ylabel("Peak allocated GPU memory (GiB)", fontsize=16)
            title = f"{_MODE_TITLE[mode]} Peak Memory"
        else:
            axis.set_ylabel("Incremental allocated GPU memory (GiB)", fontsize=16)
            title = f"{_MODE_TITLE[mode]} Incremental Memory"
        axis.set_title(title, fontsize=25, fontweight="bold")
        axis.tick_params(axis="both", labelsize=13)
        axis.grid(True, which="both", alpha=0.35)

        model_handles = []
        used_models = sorted({(item["identity"][0], item["identity"][3]) for item in selected})
        for model_id, representation in used_models:
            label, marker, color = model_styles[model_id]
            if representation:
                label = f"{label} ({representation})"
            model_handles.append(
                Line2D(
                    [],
                    [],
                    color=color,
                    marker=marker,
                    linestyle="None",
                    markersize=8,
                    label=label,
                )
            )
        model_legend = axis.legend(
            handles=model_handles,
            title="Model",
            fontsize=13,
            title_fontsize=16,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            borderaxespad=0,
        )
        axis.add_artist(model_legend)

        has_fastf32 = any(item["path"] == "fastf32" for item in selected)
        observed_paths = {(item["path"], item["identity"][2]) for item in selected}
        path_handles = [
            Line2D(
                [],
                [],
                color="#333333",
                linestyle=style,
                linewidth=2.3,
                label="Native canonical (compiled)"
                if has_fastf32 and path == ("native", "compiled")
                else label,
            )
            for path, (label, style) in _EXECUTION_PATHS.items()
            if path in observed_paths
        ]
        axis.legend(
            handles=path_handles,
            title="Execution path",
            fontsize=13,
            title_fontsize=16,
            bbox_to_anchor=(1.02, 0),
            loc="lower left",
            borderaxespad=0,
        )
        caption = "Execution paths are shown in the legend."
        if any(str(item["path"]).startswith("aimnet2-") for item in selected):
            caption = "AIMNet2 series show the backend observed in a separate warmed replay."
        if metric == "first_call_wall_ms":
            caption = "The first call uses 16 extra padded slots at unchanged geometry and includes any compilation."
        if has_fastf32:
            caption = (
                "FastF32 uses the same native checkpoint and is qualified against canonical E/F/S."
            )
        if mode == "training":
            caption += " Training includes E/F/S, loss, backward, gradient clearing, and optimizer updates."
        figure.text(0.5, 0.025, caption, ha="center", va="bottom", fontsize="small")
        figure.savefig(output, dpi=180)
        plt.close(figure)


def plot_benchmark(input_path: Path, output_dir: Path) -> list[Path]:
    """Write timing and memory plots for successful inference/training rows.

    Parameters
    ----------
    input_path : pathlib.Path
        JSONL benchmark result file.
    output_dir : pathlib.Path
        Directory in which generated PNG plots are written; created if needed.

    Returns
    -------
    list[pathlib.Path]
        Paths of the plots created for modes with successful rows.

    Raises
    ------
    ValueError
        If no rows have usable passing timing and memory metrics.
    OSError
        If the input or output paths cannot be accessed.
    """
    rows = read_rows(input_path)
    series = successful_series(rows)
    if not series:
        raise ValueError("no successful rows with timing and memory metrics to plot")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    model_styles = _model_styles(item["identity"][0] for item in series)
    for mode, metric, name in (
        ("EFS", "time_us_per_atom", "inference_time.png"),
        ("training", "time_us_per_atom", "training_time.png"),
        ("EFS", "memory_gib", "inference_memory.png"),
        ("training", "memory_gib", "training_memory.png"),
        ("EFS", "peak_memory_gib", "inference_peak_memory.png"),
        ("training", "peak_memory_gib", "training_peak_memory.png"),
    ):
        if not any(
            item["identity"][1] == mode
            and any(_number(point.get(metric)) is not None for point in item["points"])
            for item in series
        ):
            continue
        output = output_dir / name
        _plot_metric(
            series,
            mode=mode,
            metric=metric,
            output=output,
            model_styles=model_styles,
        )
        outputs.append(output)
    probe_rows = []
    for row in rows:
        probe = row.get("neighbor_capacity_probe")
        if (
            row.get("status") == "PASS"
            and isinstance(probe, dict)
            and probe.get("status") == "PASS"
        ):
            probe_rows.append(
                {
                    **row,
                    "execution_proof": probe["execution_proof"],
                    "first_call_wall_ms": probe["first_call_wall_ms"],
                    "median_ms": probe["warm_median_ms"],
                }
            )
    if probe_rows:
        output = output_dir / "aimnet2_neighbor_capacity_first_call.png"
        _plot_metric(
            successful_series(probe_rows),
            mode="EFS",
            metric="first_call_wall_ms",
            output=output,
            model_styles=model_styles,
        )
        outputs.append(output)
    return outputs


def main() -> int:
    """Render the benchmark plots from a previously written JSONL result.

    Returns
    -------
    int
        Zero after all requested plots have been written.

    Raises
    ------
    ValueError
        If the input contains no successful rows matching the capacity schema.
    """
    args = parse_args()
    plot_benchmark(args.input, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
