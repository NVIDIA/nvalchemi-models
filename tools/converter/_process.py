# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private bounded launcher for explicitly selected upstream workers."""

from __future__ import annotations

import codecs
import contextlib
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tools.converter._identity import _canonical_json, _copy_json_object
from tools.converter._records import _validate_worker_entry

_CHUNK_SIZE = 8192
_STDERR_TAIL_BYTES = 4096
_BOOTSTRAP = Path(__file__).with_name("_bootstrap.py")


def _validate_entry(entry: str) -> None:
    """Validate a launcher entry before writing a job or starting a process."""
    if not isinstance(entry, str):
        raise TypeError("entry must be a string")
    _validate_worker_entry(entry)
    target, _ = entry.split(":", 1)
    if target.startswith("/"):
        path = Path(target).expanduser()
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"entry file is unavailable: {target}")


def _cleanup_job_directory(path: Path, *, preserve_error: bool) -> None:
    """Remove a temporary job directory without masking an earlier failure.

    Parameters
    ----------
    path : pathlib.Path
        Temporary directory containing the serialized worker job.
    preserve_error : bool
        If true, report cleanup failure and return so the original exception
        remains active. Otherwise, raise because the worker cannot report success
        while leaving its temporary job directory behind.
    """
    try:
        shutil.rmtree(path)
    except Exception as error:
        message = f"could not remove temporary conversion job directory {path}: {error}"
        try:
            sys.stderr.write(message + "\n")
            sys.stderr.flush()
        except (OSError, ValueError):
            pass
        if not preserve_error:
            raise RuntimeError(message) from error


def _run_bounded_process(
    arguments: Sequence[str],
    *,
    cwd: Path | None,
    capture_stdout: bool,
) -> subprocess.CompletedProcess[str]:
    """Drain both child streams, retaining stderr's final 4096 bytes.

    Parameters
    ----------
    arguments : Sequence[str]
        Argument vector executed directly without a shell.
    cwd : pathlib.Path or None
        Child process working directory.
    capture_stdout : bool
        Capture stdout in the result when true; otherwise forward it to stderr.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Return code, captured stdout when requested, and the bounded stderr tail.

    Raises
    ------
    RuntimeError
        If either child output stream cannot be drained.
    """
    process = subprocess.Popen(  # noqa: S603
        list(arguments),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdout is None or process.stderr is None:
        raise RuntimeError("subprocess output pipes were not created")

    stderr_tail = bytearray()
    stdout_chunks: list[bytes] = []
    output_lock = threading.Lock()
    forwarding_enabled = True
    read_errors: list[BaseException] = []
    parent_stderr = sys.stderr

    def forward(text: str) -> None:
        nonlocal forwarding_enabled
        if not text:
            return
        with output_lock:
            if not forwarding_enabled:
                return
            try:
                parent_stderr.write(text)
                parent_stderr.flush()
            except (OSError, ValueError):
                forwarding_enabled = False

    def drain(stream: Any, *, capture_output: bool, retain_tail: bool) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while chunk := stream.read1(_CHUNK_SIZE):
                if retain_tail:
                    stderr_tail.extend(chunk)
                    if len(stderr_tail) > _STDERR_TAIL_BYTES:
                        del stderr_tail[:-_STDERR_TAIL_BYTES]
                if capture_output:
                    stdout_chunks.append(chunk)
                else:
                    forward(decoder.decode(chunk))
            if not capture_output:
                forward(decoder.decode(b"", final=True))
        except BaseException as error:
            read_errors.append(error)
            with contextlib.suppress(OSError):
                process.kill()
        finally:
            with contextlib.suppress(OSError):
                stream.close()

    readers = (
        threading.Thread(
            target=drain,
            args=(process.stdout,),
            kwargs={"capture_output": capture_stdout, "retain_tail": False},
            daemon=True,
        ),
        threading.Thread(
            target=drain,
            args=(process.stderr,),
            kwargs={"capture_output": False, "retain_tail": True},
            daemon=True,
        ),
    )
    try:
        for reader in readers:
            reader.start()
        returncode = process.wait()
    except BaseException:
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(BaseException):
            process.wait()
        for reader in readers:
            if reader.ident is not None:
                reader.join()
        raise
    for reader in readers:
        reader.join()

    if read_errors:
        raise RuntimeError("failed while draining subprocess output") from read_errors[0]
    stdout = b"".join(stdout_chunks).decode("utf-8", errors="replace") if capture_stdout else None
    stderr = bytes(stderr_tail).decode("utf-8", errors="replace")
    return subprocess.CompletedProcess(list(arguments), returncode, stdout, stderr)


def _run_bounded(arguments: Sequence[str], cwd: Path) -> str:
    """Forward worker streams and raise with a bounded stderr tail on failure.

    Raises
    ------
    subprocess.CalledProcessError
        If the worker exits with a non-zero status; ``stderr`` holds its bounded
        final diagnostic tail.
    RuntimeError
        If worker output cannot be drained.
    """
    completed = _run_bounded_process(arguments, cwd=cwd, capture_stdout=False)
    if completed.returncode:
        raise subprocess.CalledProcessError(
            completed.returncode,
            list(arguments),
            stderr=completed.stderr,
        )
    return completed.stderr or ""


def run_upstream(
    python: str | Path,
    *,
    entry: str,
    job: Mapping[str, object],
    work_dir: str | Path,
) -> None:
    """Run one explicit upstream callable with bounded diagnostic forwarding.

    Parameters
    ----------
    python : str or pathlib.Path
        Selected upstream Python interpreter.
    entry : str
        Explicit ``module:callable`` or absolute ``file:callable`` worker entry.
    job : Mapping[str, object]
        JSON-compatible object passed as the worker's only argument.
    work_dir : str or pathlib.Path
        Existing or creatable directory used as the worker's current directory
        and for its temporary JSON job file.

    Returns
    -------
    None
        Worker stdout and stderr are forwarded to this process' standard error.

    Raises
    ------
    TypeError
        If the job or one of its values is not JSON-compatible.
    ValueError
        If the entry or selected paths are invalid.
    OSError
        If the work directory or temporary job file cannot be created or written.
    subprocess.CalledProcessError
        If the worker exits with a non-zero status; ``stderr`` contains its
        bounded final diagnostic tail.
    RuntimeError
        If the worker succeeds but its temporary job directory cannot be
        removed. When the worker already failed, cleanup errors are reported
        while preserving the original worker exception and its stderr tail.
    """
    _validate_entry(entry)
    if not isinstance(python, (str, Path)):
        raise TypeError("python must be a path string or pathlib.Path")
    interpreter = Path(python).expanduser().absolute()
    if not interpreter.is_file():
        raise ValueError(f"upstream interpreter is unavailable: {interpreter}")

    if not isinstance(work_dir, (str, Path)):
        raise TypeError("work_dir must be a path string or pathlib.Path")
    working_directory = Path(work_dir).expanduser().resolve()
    working_directory.mkdir(parents=True, exist_ok=True)
    if not working_directory.is_dir():
        raise ValueError(f"work_dir is not a directory: {working_directory}")

    canonical_job = _copy_json_object(job)
    serialized_job = _canonical_json(canonical_job)
    temporary = Path(tempfile.mkdtemp(prefix=".conversion-job-", dir=working_directory))
    try:
        job_path = temporary / "job.json"
        job_path.write_bytes(serialized_job)
        arguments = (
            str(interpreter),
            str(_BOOTSTRAP),
            "--entry",
            entry,
            "--job",
            str(job_path),
        )
        _run_bounded(arguments, working_directory)
    except BaseException:
        _cleanup_job_directory(temporary, preserve_error=True)
        raise
    else:
        _cleanup_job_directory(temporary, preserve_error=False)
