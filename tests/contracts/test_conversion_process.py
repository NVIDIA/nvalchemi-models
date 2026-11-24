# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real subprocess checks for conversion diagnostics and its standalone worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import venv
from pathlib import Path

import pytest

from tools.converter import _process
from tools.converter._process import run_upstream


def _write_worker(path: Path, source: str) -> None:
    path.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")


def test_run_upstream_forwards_both_streams_and_passes_json_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    worker = tmp_path / "worker.py"
    result_path = tmp_path / "result.txt"
    (tmp_path / "worker_helper.py").write_text("VALUE = 17\n", encoding="utf-8")
    _write_worker(
        worker,
        """
        import pathlib
        import sys
        import worker_helper

        def run(job):
            print('worker stdout diagnostic')
            print('worker stderr diagnostic', file=sys.stderr)
            pathlib.Path(job['result_path']).write_text(str(job['value'] + worker_helper.VALUE))
        """,
    )

    run_upstream(
        sys.executable,
        entry=f"{worker}:run",
        job={"value": 17, "result_path": str(result_path)},
        work_dir=tmp_path / "work",
    )

    captured = capsys.readouterr()
    assert "worker stdout diagnostic" in captured.err
    assert "worker stderr diagnostic" in captured.err
    assert result_path.read_text(encoding="utf-8") == "34"

    with pytest.raises(ValueError, match="dotted Python module name"):
        run_upstream(
            sys.executable,
            entry="./worker.py:run",
            job={},
            work_dir=tmp_path / "work",
        )


def test_run_upstream_preserves_selected_venv_interpreter_symlink(tmp_path: Path) -> None:
    environment_dir = tmp_path / "selected-venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment_dir)
    selected_python = environment_dir / "bin" / "python"
    assert selected_python.is_symlink()
    result_path = tmp_path / "prefix.txt"
    worker = tmp_path / "prefix_worker.py"
    _write_worker(
        worker,
        """
        import pathlib
        import sys

        def run(job):
            pathlib.Path(job['result_path']).write_text(sys.prefix)
        """,
    )

    run_upstream(
        selected_python,
        entry=f"{worker}:run",
        job={"result_path": str(result_path)},
        work_dir=tmp_path / "work",
    )

    assert Path(result_path.read_text(encoding="utf-8")).resolve() == environment_dir.resolve()


def test_run_upstream_preserves_nonzero_exit_and_bounded_stderr_tail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    worker = tmp_path / "failure.py"
    _write_worker(
        worker,
        """
        import sys

        def run(job):
            print('O' * 100000)
            print('E' * 100000, file=sys.stderr)
            print('bounded-tail-marker', file=sys.stderr)
            raise SystemExit(23)
        """,
    )

    with pytest.raises(subprocess.CalledProcessError) as captured_error:
        run_upstream(
            sys.executable,
            entry=f"{worker}:run",
            job={},
            work_dir=tmp_path / "work",
        )
    captured = capsys.readouterr()
    tail = captured_error.value.stderr
    assert captured_error.value.returncode == 23
    assert isinstance(tail, str)
    assert len(tail.encode("utf-8")) <= 4096
    assert tail.endswith("bounded-tail-marker\n")
    assert "O" * 100 in captured.err
    assert "E" * 100 in captured.err


def test_worker_failure_survives_temporary_directory_cleanup_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = tmp_path / "cleanup_failure.py"
    _write_worker(
        worker,
        """
        import sys

        def run(job):
            print('worker-failure-tail', file=sys.stderr)
            raise SystemExit(29)
        """,
    )
    cleanup_paths: list[Path] = []

    def fail_cleanup(path: str | Path, **kwargs: object) -> None:
        cleanup_paths.append(Path(path))
        raise OSError("controlled cleanup failure")

    monkeypatch.setattr(_process.shutil, "rmtree", fail_cleanup)

    with pytest.raises(subprocess.CalledProcessError) as error:
        run_upstream(
            sys.executable,
            entry=f"{worker}:run",
            job={},
            work_dir=tmp_path / "work",
        )

    captured = capsys.readouterr()
    assert error.value.returncode == 29
    assert "worker-failure-tail" in error.value.stderr
    assert "could not remove temporary conversion job directory" in captured.err
    assert cleanup_paths and cleanup_paths[0].is_dir()


def test_bootstrap_runs_by_file_with_standard_library_only(tmp_path: Path) -> None:
    worker = tmp_path / "standalone_worker.py"
    result_path = tmp_path / "result.json"
    job_path = tmp_path / "job.json"
    _write_worker(
        worker,
        """
        import importlib.util
        import json
        import pathlib

        def run(job):
            assert importlib.util.find_spec('nvalchemi_models') is None
            pathlib.Path(job['result_path']).write_text(json.dumps(job['payload']))
        """,
    )
    job_path.write_text(
        json.dumps({"result_path": str(result_path), "payload": [3, "ok"]}),
        encoding="utf-8",
    )
    bootstrap = Path(_process.__file__).with_name("_bootstrap.py")
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)

    completed = subprocess.run(  # noqa: S603 -- fixed local interpreter and bootstrap path
        [
            sys.executable,
            "-S",
            str(bootstrap),
            "--entry",
            f"{worker}:run",
            "--job",
            str(job_path),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(result_path.read_text(encoding="utf-8")) == [3, "ok"]
