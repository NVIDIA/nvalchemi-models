# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The capacity plotter consumes plain runner JSONL without model runtimes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("matplotlib")

from tools._checkpoints import ResolvedCheckpoint, load_manifest
from tools.capacity import run as capacity_run
from tools.capacity.plot import _model_styles, plot_benchmark, read_rows, successful_series


def _row(
    *,
    atom_count: int,
    mode: str = "EFS",
    status: str = "PASS",
    model: str = "unlisted-model",
    representation: str | None = None,
    peak_allocated_bytes: int | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "schema_version": 1,
        "model": model,
        "mode": mode,
        "variant": "nvalchemi_models",
        "execution": "compiled",
        "workload": "alpha_quartz",
        "status": status,
        "atom_count": atom_count,
        "median_ms": 2.0,
        "incremental_allocated_bytes": 1024**2,
    }
    if representation is not None:
        row["provenance"] = {"representation": representation}
    if model == "uma-m-1p1-omat" and representation == "merged":
        row["representation_proof"] = {"active_representation": "merged"}
    if peak_allocated_bytes is not None:
        row["peak_allocated_bytes"] = peak_allocated_bytes
    return row


def test_plotter_groups_generic_successful_rows_and_writes_four_outputs(tmp_path) -> None:
    input_path = tmp_path / "results.jsonl"
    input_path.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                _row(atom_count=576),
                _row(atom_count=1125),
                _row(atom_count=576, mode="training"),
                _row(atom_count=1125, mode="training"),
                _row(atom_count=2268, status="FAIL"),
                _row(atom_count=4608, status="UNAVAILABLE"),
                _row(atom_count=9000, status="OOM"),
                _row(atom_count=18252, status="COMPILE_FAILED"),
            )
        ),
        encoding="utf-8",
    )

    outputs = plot_benchmark(input_path, tmp_path / "plots")

    assert [path.name for path in outputs] == [
        "inference_time.png",
        "training_time.png",
        "inference_memory.png",
        "training_memory.png",
    ]
    assert all(path.is_file() for path in outputs)
    series = successful_series([_row(atom_count=576), _row(atom_count=1125)])
    assert series[0]["identity"] == ("unlisted-model", "EFS", "compiled", "")


def test_plotter_rejects_input_without_usable_success_rows(tmp_path) -> None:
    input_path = tmp_path / "results.jsonl"
    input_path.write_text(json.dumps(_row(atom_count=576, status="OOM")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no successful rows"):
        plot_benchmark(input_path, tmp_path / "plots")


def test_plotter_keeps_fastf32_separate_from_canonical_and_mole_representation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from matplotlib.axes import Axes

    canonical = _row(atom_count=576, model="uma-m-1p1-omat", representation="merged")
    canonical["implementation"] = "native"
    fast = {**canonical, "variant": "fastf32", "median_ms": 1.0}
    series = successful_series([canonical, fast])
    assert len(series) == 2
    assert all(
        item["identity"] == ("uma-m-1p1-omat", "EFS", "compiled", "merged") for item in series
    )
    assert {item["variant"] for item in series} == {"nvalchemi_models", "fastf32"}
    labels, styles = [], []
    original_legend, original_plot = Axes.legend, Axes.plot

    def legend(self, *args, **kwargs):
        if kwargs.get("title") == "Execution path":
            labels.append([handle.get_label() for handle in kwargs["handles"]])
        return original_legend(self, *args, **kwargs)

    def plot(self, *args, **kwargs):
        styles.append(kwargs["linestyle"])
        return original_plot(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "legend", legend)
    monkeypatch.setattr(Axes, "plot", plot)
    path = tmp_path / "fastf32.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in (canonical, fast)))
    assert plot_benchmark(path, tmp_path / "plots")
    assert all(
        set(value) == {"Native canonical (compiled)", "FastF32 (compiled)"} for value in labels
    )
    assert len(set(styles)) == 2


def test_plotter_accepts_archived_upstream_and_fastf32_rows(tmp_path) -> None:
    input_path = tmp_path / "comparison.jsonl"
    canonical = _row(atom_count=576, model="uma-s-1p2p1-omat")
    canonical.update(schema_version=2, implementation="native")
    upstream = dict(canonical)
    upstream.update(implementation="upstream", variant="upstream")
    fast = {**canonical, "variant": "fastf32", "median_ms": 1.0}
    rows = [canonical, upstream, fast]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert len(successful_series(rows)) == 3
    assert plot_benchmark(input_path, tmp_path / "plots")


def test_plotter_uses_observed_aimnet2_backend_and_separate_first_call(tmp_path) -> None:
    canonical = _row(atom_count=576, model="aimnet2-wB97M-member-0")
    warp = {
        "backend": "canonical_warp",
        "fallback": False,
        "compile_derivatives": True,
        "cuda_graphs": False,
    }
    canonical.update(
        family="aimnet2", implementation="native", variant="aimnet2-canonical", execution_proof=warp
    )
    fallback = {**warp, "fallback": True}
    cute = {
        **canonical,
        "variant": "aimnet2-cute",
        "execution_proof": {**warp, "backend": "cute"},
        "neighbor_capacity_probe": {
            "status": "PASS",
            "execution_proof": fallback,
            "first_call_wall_ms": 713.0,
            "warm_median_ms": 3.0,
        },
    }
    rows = [canonical, cute, {**cute, "atom_count": 1125, "execution_proof": fallback}]
    rows[-1].pop("neighbor_capacity_probe")
    assert {item["path"] for item in successful_series(rows)} == {
        "aimnet2-canonical",
        "aimnet2-cute",
        "aimnet2-fallback",
    }
    assert all(
        "first_call_wall_ms" not in point
        for series in successful_series(rows)
        for point in series["points"]
    )
    input_path = tmp_path / "aimnet2.jsonl"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert [path.name for path in plot_benchmark(input_path, tmp_path / "plots")] == [
        "inference_time.png",
        "inference_memory.png",
        "aimnet2_neighbor_capacity_first_call.png",
    ]


def test_plotter_adds_peak_memory_only_for_rows_that_record_it(tmp_path) -> None:
    input_path = tmp_path / "merged-uma.jsonl"
    input_path.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                _row(
                    atom_count=576,
                    model="uma-m-1p1-omat",
                    representation="merged",
                    peak_allocated_bytes=3 * 1024**3,
                ),
                _row(
                    atom_count=1125,
                    model="uma-m-1p1-omat",
                    representation="merged",
                    peak_allocated_bytes=4 * 1024**3,
                ),
                _row(
                    atom_count=576,
                    mode="training",
                    model="uma-s-1p2p1-omat",
                    peak_allocated_bytes=5 * 1024**3,
                ),
            )
        ),
        encoding="utf-8",
    )

    outputs = plot_benchmark(input_path, tmp_path / "plots")
    series = successful_series(
        [
            _row(
                atom_count=576,
                model="uma-m-1p1-omat",
                representation="merged",
                peak_allocated_bytes=3 * 1024**3,
            )
        ]
    )

    assert [path.name for path in outputs] == [
        "inference_time.png",
        "training_time.png",
        "inference_memory.png",
        "training_memory.png",
        "inference_peak_memory.png",
        "training_peak_memory.png",
    ]
    assert series[0]["identity"] == (
        "uma-m-1p1-omat",
        "EFS",
        "compiled",
        "merged",
    )
    assert series[0]["points"][0]["peak_memory_gib"] == 3.0


def test_plotter_keeps_uma_s_training_and_inference_unmerged_when_rep_is_absent() -> None:
    series = successful_series(
        [
            _row(atom_count=576, model="uma-s-1p2p1-omat", mode="EFS"),
            _row(atom_count=576, model="uma-s-1p2p1-omat", mode="training"),
        ]
    )

    assert {item["identity"][1] for item in series} == {"EFS", "training"}
    assert {item["identity"][3] for item in series} == {"unmerged"}


def test_plotter_rejects_mixed_or_unmerged_uma_m_rows() -> None:
    merged = _row(atom_count=576, model="uma-m-1p1-omat", representation="merged")
    unmerged = _row(atom_count=1125, model="uma-m-1p1-omat", representation="unmerged")

    with pytest.raises(ValueError, match="prove the merged representation"):
        successful_series([unmerged])
    with pytest.raises(ValueError, match="prove the merged representation"):
        successful_series([merged, unmerged])


def test_plotter_rejects_mixed_representation_for_other_model_ids() -> None:
    merged = _row(atom_count=576, model="some-uma-model", representation="merged")
    unmerged = _row(atom_count=1125, model="some-uma-model", representation="unmerged")

    with pytest.raises(ValueError, match="conflicting representation metadata for model"):
        successful_series([merged, unmerged])


@pytest.mark.parametrize("fastf32", [False, True])
def test_capacity_run_rows_keep_merged_proof_and_join_shared_plot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fastf32: bool
) -> None:
    model = "uma-m-1p1-omat"
    spec = next(spec for spec in load_manifest() if spec.model == model)
    source = tmp_path / spec.source_filename
    native = tmp_path / f"{model}.safetensors"
    source.write_bytes(b"source")
    native.write_bytes(b"native")
    upstream_python = tmp_path / "upstream-python"
    upstream_python.touch()
    monkeypatch.setattr(
        capacity_run,
        "ensure_artifacts",
        lambda selected, **_kwargs: ResolvedCheckpoint(selected, source, native),
    )
    monkeypatch.setattr(
        capacity_run,
        "_git_provenance",
        lambda: {"git_commit": "test", "git_dirty": False},
    )
    measured: list[tuple[str, str]] = []
    referenced: list[dict[str, Any]] = []
    outputs: dict[str, Any] = {
        "energy": [1.0],
        "forces": [[0.0, 1.0, 0.0]],
        "stress": [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
    }
    canonical_outputs = {**outputs, "energy": [1.001]}

    def measure(
        _python: Path,
        request: capacity_run.BenchmarkRequest,
        _atoms: tuple[int, ...],
        *,
        expected: dict[str, Any] | None = None,
        tolerances: dict[str, dict[str, float]] | None = None,
    ) -> list[dict[str, Any]]:
        variant = request.execution.variant
        measured.append((variant, request.execution.mode))
        if request.execution.implementation != "native":
            raise AssertionError("only native requests may be measured")
        if request.model != model or request.representation != "merged":
            raise AssertionError("capacity runner sent an unexpected UMA-M request")
        assert expected == (canonical_outputs if variant == "fastf32" else outputs)
        assert tolerances is not None
        return [
            {
                "status": "PASS",
                "validation_outputs": canonical_outputs,
                "validation": {"status": "PASS", "metrics": {}},
                "samples_ms": [1.0],
                "median_ms": 1.0,
                "throughput_atoms_per_s": 576000.0,
                "baseline_allocated_bytes": 1024,
                "peak_allocated_bytes": 4 * 1024**3,
                "incremental_allocated_bytes": 1024**2,
                "versions": {"uma_representation": "merged"},
                "representation_proof": {
                    "active_representation": "merged",
                    "merge_enabled": "true",
                },
                "error": None,
                "reason": None,
            }
        ]

    def reference(_python: Path, requests, **_kwargs):
        assert len(requests) == 1
        request = requests[0]
        assert request["model"] == model
        assert request["implementation"] == "upstream"
        assert request["mode"] == "EFS"
        assert request["atom_count"] == 576
        referenced.append(request)
        return [
            {
                "status": "PASS",
                "validation_outputs": outputs,
                "versions": {"uma_representation": "merged"},
                "representation_proof": {
                    "active_representation": "merged",
                    "merge_enabled": "true",
                },
            }
        ]

    monkeypatch.setattr(capacity_run, "_measure", measure)
    monkeypatch.setattr(capacity_run, "run_child_batch", reference)
    arguments = capacity_run.parse_args(
        [
            "--output",
            str(tmp_path / "unused.jsonl"),
            "--models",
            model,
            "--atoms",
            "576",
            "--cache-dir",
            str(tmp_path),
            "--upstream-python",
            f"uma={upstream_python}",
            *(["--fastf32"] if fastf32 else []),
        ]
    )

    rows = capacity_run.run(arguments)

    assert len(referenced) == 1
    variants = ["nvalchemi_models", "fastf32"] if fastf32 else ["nvalchemi_models"]
    assert measured == [(variant, "EFS") for variant in variants]
    assert [row["variant"] for row in rows] == variants
    assert {row["schema_version"] for row in rows} == {1}
    assert {row["implementation"] for row in rows} == {"native"}
    assert {row["mode"] for row in rows} == {"EFS"}
    assert {row["provenance"]["representation"] for row in rows} == {"merged"}
    assert all(row["representation_proof"]["active_representation"] == "merged" for row in rows)

    existing_model_row = _row(atom_count=576, model="mace-mpa-0")
    input_path = tmp_path / "combined.jsonl"
    input_path.write_text(
        "".join(json.dumps(row) + "\n" for row in (*rows, existing_model_row)),
        encoding="utf-8",
    )
    series = successful_series([*rows, existing_model_row])
    assert {item["identity"][0] for item in series} == {model, "mace-mpa-0"}
    assert {item["identity"][1] for item in series} == {"EFS"}
    plotted = plot_benchmark(input_path, tmp_path / "plots")
    assert [path.name for path in plotted] == [
        "inference_time.png",
        "inference_memory.png",
        "inference_peak_memory.png",
    ]


def test_plotter_consumes_jsonl_and_groups_successful_capacity_rows(tmp_path) -> None:
    input_path = tmp_path / "results.jsonl"
    rows = [_row(atom_count=576), _row(atom_count=1125), _row(atom_count=2268, status="OOM")]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    parsed = read_rows(input_path)
    series = successful_series(parsed)

    assert len(parsed) == 3
    assert len(series) == 1
    assert series[0]["identity"] == ("unlisted-model", "EFS", "compiled", "")
    assert [point["atom_count"] for point in series[0]["points"]] == [576, 1125]


def test_plotter_rejects_duplicate_atom_counts_even_when_rows_match() -> None:
    rows = [_row(atom_count=576), _row(atom_count=576)]

    with pytest.raises(ValueError, match="duplicate atom count 576"):
        successful_series(rows)


@pytest.mark.parametrize(
    ("section", "key", "left", "right"),
    (
        ("row", "variant", None, "other-variant"),
        ("row", "task", None, "OMAT"),
        ("row", "device", "cuda:0", "cuda:1"),
        ("row", "charge", -1, 0),
        ("row", "spin_multiplicity", 1, 2),
        ("row", "unpaired_spin", 0, 1),
        ("provenance", "source_sha256", "a" * 64, "b" * 64),
        ("provenance", "native_sha256", "c" * 64, "d" * 64),
        ("provenance", "git_commit", "commit-a", "commit-b"),
        ("provenance", "git_dirty", False, True),
        ("versions", "torch", "2.8", "2.9"),
        ("versions", "gpu_uuid", "GPU-a", "GPU-b"),
        (
            "provenance",
            "measurement_runtime",
            {"triton_resolved_ptxas": {"version": "12.9.86"}},
            {"triton_resolved_ptxas": {"version": "13.3.33"}},
        ),
    ),
)
@pytest.mark.parametrize("reverse", [False, True])
def test_plotter_rejects_mixed_series_identity_in_either_order(
    section: str,
    key: str,
    left: object,
    right: object,
    reverse: bool,
) -> None:
    first = _row(atom_count=576)
    second = _row(atom_count=1125)
    if section == "row":
        first[key] = left
        second[key] = right
    else:
        first[section] = {key: left}
        second[section] = {key: right}
    rows = [second, first] if reverse else [first, second]

    with pytest.raises(ValueError, match=f"conflicting {key} metadata"):
        successful_series(rows)


def test_plotter_allows_missing_provenance_but_compares_keys_present_on_both_rows() -> None:
    first = _row(atom_count=576)
    first.pop("variant")
    first["task"] = None
    first["provenance"] = {"source_sha256": "a" * 64, "source_checkpoint": "/cache/a"}
    second = _row(atom_count=1125)
    second.pop("variant")
    second["provenance"] = {"source_checkpoint": "/other/cache/a"}

    series = successful_series([first, second])

    assert len(series) == 1
    assert [point["atom_count"] for point in series[0]["points"]] == [576, 1125]


def test_plotter_accepts_rows_with_optional_device_metadata() -> None:
    first = _row(atom_count=576)
    first["device"] = "cuda:0"
    second = _row(atom_count=1125)

    series = successful_series([first, second])

    assert len(series) == 1
    assert [point["atom_count"] for point in series[0]["points"]] == [576, 1125]


@pytest.mark.parametrize("reverse", (False, True))
def test_plotter_compares_whole_provenance_conditioning_mapping(reverse: bool) -> None:
    first = _row(atom_count=576)
    first["provenance"] = {
        "conditioning": {
            "charge": -1,
            "spin_multiplicity": 1,
            "details": {"representation": "periodic"},
        }
    }
    second = _row(atom_count=1125)
    second["provenance"] = {
        "conditioning": {
            "charge": -1,
            "spin_multiplicity": 1,
            "details": {"representation": "molecule"},
        }
    }
    rows = [second, first] if reverse else [first, second]

    with pytest.raises(ValueError, match="conflicting conditioning metadata"):
        successful_series(rows)


def test_plotter_accepts_matching_and_missing_optional_conditioning_mappings() -> None:
    first = _row(atom_count=576)
    conditioning = {"charge": -1, "spin_multiplicity": 1, "source": "manifest"}
    first["provenance"] = {"conditioning": conditioning}
    matching = _row(atom_count=1125)
    matching["provenance"] = {"conditioning": conditioning.copy()}
    missing_conditioning = _row(atom_count=2268)

    series = successful_series([first, matching, missing_conditioning])

    assert len(series) == 1
    assert [point["atom_count"] for point in series[0]["points"]] == [576, 1125, 2268]


def test_plotter_ignores_checkpoint_cache_history_when_identity_matches() -> None:
    first = _row(atom_count=576)
    first["provenance"] = {
        "source_url": "https://example.test/source-a",
        "source_sha256": "a" * 64,
        "native_sha256": "b" * 64,
        "git_commit": "commit-a",
        "git_dirty": False,
        "source_checkpoint": "/cache/source-a",
        "native_checkpoint": "/cache/native-a",
        "native_checkpoint_status": "reused",
    }
    second = _row(atom_count=1125)
    second["provenance"] = {
        "source_url": "https://example.test/source-b",
        "source_sha256": "a" * 64,
        "native_sha256": "b" * 64,
        "git_commit": "commit-a",
        "git_dirty": False,
        "source_checkpoint": "/other-cache/source-b",
        "native_checkpoint": "/other-cache/native-b",
        "native_checkpoint_status": "rebuilt",
    }

    series = successful_series([first, second])

    assert len(series) == 1
    assert [point["atom_count"] for point in series[0]["points"]] == [576, 1125]


@pytest.mark.parametrize("location", ("row", "provenance"))
def test_plotter_resolves_optional_representation_to_series_identity(location: str) -> None:
    row = _row(atom_count=576)
    if location == "row":
        row["representation"] = "periodic"
    else:
        row["provenance"] = {"representation": "periodic"}

    series = successful_series([row])

    assert series[0]["identity"] == ("unlisted-model", "EFS", "compiled", "periodic")


def test_plotter_accepts_matching_row_and_provenance_representations() -> None:
    row = _row(atom_count=576)
    row["representation"] = "periodic"
    row["provenance"] = {"representation": "periodic"}

    assert successful_series([row])[0]["identity"][-1] == "periodic"


def test_plotter_matches_representation_across_row_and_provenance_locations() -> None:
    first = _row(atom_count=576)
    first["representation"] = "periodic"
    second = _row(atom_count=1125)
    second["provenance"] = {"representation": "periodic"}

    series = successful_series([first, second])

    assert len(series) == 1
    assert series[0]["identity"][-1] == "periodic"
    assert [point["atom_count"] for point in series[0]["points"]] == [576, 1125]


def test_plotter_rejects_conflicting_row_and_provenance_representations() -> None:
    row = _row(atom_count=576)
    row["representation"] = "periodic"
    row["provenance"] = {"representation": "molecule"}

    with pytest.raises(ValueError, match="conflicting representation metadata"):
        successful_series([row])


@pytest.mark.parametrize("reverse", (False, True))
def test_plotter_rejects_mixed_present_and_absent_representations(reverse: bool) -> None:
    represented = _row(atom_count=576)
    represented["representation"] = "periodic"
    absent = _row(atom_count=1125)
    rows = [absent, represented] if reverse else [represented, absent]

    with pytest.raises(ValueError, match="conflicting representation metadata for model"):
        successful_series(rows)


def test_plotter_allows_rows_missing_supplied_conditioning() -> None:
    first = _row(atom_count=576)
    first["charge"] = -1
    second = _row(atom_count=1125)

    series = successful_series([first, second])

    assert series[0]["identity"][-1] == ""
    assert [point["atom_count"] for point in series[0]["points"]] == [576, 1125]


def test_plotter_keeps_timing_and_incremental_memory_when_peak_is_missing_or_invalid() -> None:
    first = _row(atom_count=576)
    first["peak_allocated_bytes"] = None
    second = _row(atom_count=1125)
    second["peak_allocated_bytes"] = -1

    series = successful_series([first, second])

    assert len(series[0]["points"]) == 2
    assert all(
        "time_us_per_atom" in point and "memory_gib" in point for point in series[0]["points"]
    )
    assert all("peak_memory_gib" not in point for point in series[0]["points"])


@pytest.mark.parametrize(
    ("peak_mode", "peak_image"),
    (("EFS", "inference_peak_memory.png"), ("training", "training_peak_memory.png")),
)
def test_plotter_emits_peak_image_only_for_modes_with_peak_points(
    tmp_path, peak_mode: str, peak_image: str
) -> None:
    pytest.importorskip("matplotlib")
    input_path = tmp_path / "results.jsonl"
    inference = _row(atom_count=576)
    training = _row(atom_count=1125, mode="training")
    peak_row = inference if peak_mode == "EFS" else training
    peak_row["peak_allocated_bytes"] = 4 * 1024**2
    input_path.write_text(
        "".join(json.dumps(row) + "\n" for row in (inference, training)), encoding="utf-8"
    )

    outputs = plot_benchmark(input_path, tmp_path / "plots")

    assert [path.name for path in outputs] == [
        "inference_time.png",
        "training_time.png",
        "inference_memory.png",
        "training_memory.png",
        peak_image,
    ]
    assert all(path.is_file() for path in outputs)
    series = successful_series([inference, training])
    peak_series = next(item for item in series if item["identity"][1] == peak_mode)
    missing_series = next(item for item in series if item["identity"][1] != peak_mode)
    assert peak_series["points"][0]["peak_memory_gib"] == pytest.approx(4 / 1024)
    assert "peak_memory_gib" not in missing_series["points"][0]


def test_plotter_uses_distinct_unknown_styles_and_includes_them_in_legend(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes

    styles = _model_styles(("unknown-a", "unknown-b"))
    assert styles == _model_styles(("unknown-b", "unknown-a"))
    assert styles["unknown-a"][1:] != styles["unknown-b"][1:]

    input_path = tmp_path / "results.jsonl"
    first = _row(atom_count=576)
    first["model"] = "unknown-a"
    first["representation"] = "periodic"
    second = _row(atom_count=576)
    second["model"] = "unknown-b"
    input_path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    labels: list[str] = []
    original_legend = Axes.legend

    def record_legend(self, *args, **kwargs):
        if kwargs.get("title") == "Model" and not labels:
            labels.extend(handle.get_label() for handle in kwargs["handles"])
        return original_legend(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "legend", record_legend)
    plot_benchmark(input_path, tmp_path / "plots")

    assert labels == ["unknown-a (periodic)", "unknown-b"]


def test_plotter_distinguishes_observed_execution_paths_and_training_scope(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    input_path = tmp_path / "results.jsonl"
    rows = []
    for atom_count, execution in (
        (576, "eager"),
        (1125, "compiled"),
        (2268, "eager"),
        (4608, "compiled"),
    ):
        row = _row(atom_count=atom_count)
        row.update(model="generic-model", execution=execution)
        rows.append(row)
    training = _row(atom_count=576, mode="training")
    training.update(model="generic-model", execution="compiled")
    rows.append(training)
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    execution_labels: list[list[str]] = []
    line_styles: list[str] = []
    captions: list[str] = []
    original_legend = Axes.legend
    original_plot = Axes.plot
    original_text = Figure.text

    def record_legend(self, *args, **kwargs):
        if kwargs.get("title") == "Execution path":
            execution_labels.append([handle.get_label() for handle in kwargs["handles"]])
        return original_legend(self, *args, **kwargs)

    def record_plot(self, *args, **kwargs):
        line_styles.append(kwargs["linestyle"])
        return original_plot(self, *args, **kwargs)

    def record_text(self, x, y, value, *args, **kwargs):
        captions.append(value)
        return original_text(self, x, y, value, *args, **kwargs)

    monkeypatch.setattr(Axes, "legend", record_legend)
    monkeypatch.setattr(Axes, "plot", record_plot)
    monkeypatch.setattr(Figure, "text", record_text)

    plot_benchmark(input_path, tmp_path / "plots")

    assert execution_labels == [
        ["Eager", "Compiled"],
        ["Compiled"],
        ["Eager", "Compiled"],
        ["Compiled"],
    ]
    assert {"-", "-."}.issubset(line_styles)
    assert any(
        "Training includes E/F/S, loss, backward, gradient clearing, and optimizer updates."
        in caption
        for caption in captions
    )
