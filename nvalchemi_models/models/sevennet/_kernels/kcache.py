# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent cache of the compiled CuTe DSL kernels of the SevenNet engine.

A kernel compiled by one process is exported as an object file (the host launch
entry with the cubin inside); a later process loads that file instead of
compiling. Only the first process on a machine pays the compile time.

Location: ``<root>/compiled/sevennet``, where ``<root>`` is
``NVALCHEMI_MODELS_CACHE_DIR`` or the platform cache directory of
``nvalchemi_models``. ``NVALCHEMI_MODELS_COMPILE_CACHE=0`` turns the cache off;
``NVALCHEMI_MODELS_COMPILE_CACHE_MAX_GB`` (default 2, 0 = unbounded) bounds its
size, removing the least recently used entries above it.

An entry is machine code that the process loads and runs, so the directory is
private: it must belong to the current user and must not be writable by group or
others, and so must every entry. A directory that fails the test, or cannot be
created, switches the cache off for the process with one ``RuntimeWarning``.

Key of an entry: every source file of this subpackage, the CuTe DSL, TVM-FFI and
torch versions, the GPU model and compute capability, the ``CUTE_DSL_*``
settings, the caller's kernel key (the engine's architecture digest and the call
site) and the argument types. Entries are written atomically with a checksum; a
damaged or unloadable entry is removed and the kernel is compiled again.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import tempfile
import threading
import time
import warnings
from pathlib import Path

import torch

__all__ = ("STATS", "cache_dir", "clear", "digest", "load", "reset", "store")

_LOCK = threading.RLock()
_STATE: dict = {"dir": None, "checked": False, "salt": None, "keep": [], "warned": False}
STATS = {"hits": 0, "misses": 0, "stored": 0, "load_s": 0.0, "compile_s": 0.0}
_PACKAGE = Path(__file__).resolve().parents[1]  # the SevenNet package: kernels and their engine
_OFF = ("0", "off", "false", "no")


def reset() -> None:
    """Forget the resolved directory and key salt (after changing the environment)."""
    with _LOCK:
        _STATE.update(dir=None, checked=False, salt=None, warned=False)


def _warn(message: str) -> None:
    if not _STATE["warned"]:
        _STATE["warned"] = True
        warnings.warn(
            f"SevenNet compiled-kernel cache is off: {message}", RuntimeWarning, stacklevel=3
        )


def _private(path: str | os.PathLike, *, directory: bool) -> bool:
    """Owned by this user, not writable by group or others, and a plain file or directory."""
    try:
        status = os.lstat(path)
    except OSError:
        return False
    kind = stat.S_ISDIR(status.st_mode) if directory else stat.S_ISREG(status.st_mode)
    return (
        kind and status.st_uid == os.getuid() and not status.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    )


def cache_dir() -> Path | None:
    """Return the cache directory in use, or ``None`` when the cache is off."""
    with _LOCK:
        if _STATE["checked"]:
            return _STATE["dir"]
        _STATE["checked"] = True
        if os.environ.get("NVALCHEMI_MODELS_COMPILE_CACHE", "1").lower() in _OFF:
            return None
        root = os.environ.get("NVALCHEMI_MODELS_CACHE_DIR")
        if not root:
            from platformdirs import user_cache_path

            root = user_cache_path("nvalchemi_models", appauthor=False)
        directory = Path(root).expanduser() / "compiled" / "sevennet"
        try:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as error:
            _warn(f"cannot create {directory} ({error})")
            return None
        if not _private(directory, directory=True):
            _warn(f"{directory} must belong to you and not be writable by group or others")
            return None
        _STATE["dir"] = directory
        return directory


def _salt() -> str:
    """Everything that is the same for every kernel of the process."""
    with _LOCK:
        if _STATE["salt"] is None:
            sha = hashlib.sha256()
            for path in sorted(_PACKAGE.rglob("*.py")):
                sha.update(f"{path.relative_to(_PACKAGE)}\0".encode())
                sha.update(path.read_bytes())
            import cutlass

            try:
                import tvm_ffi

                ffi = getattr(tvm_ffi, "__version__", "?")
            except ImportError:
                ffi = "none"
            device = torch.cuda.current_device()
            settings = sorted(
                (name, value)
                for name, value in os.environ.items()
                if name.startswith("CUTE_DSL_") and not name.endswith(("_DIR", "_KEEP"))
            )
            identity = (
                getattr(cutlass, "__version__", "?"),
                ffi,
                torch.__version__,
                torch.version.cuda,
                torch.cuda.get_device_name(device),
                torch.cuda.get_device_capability(device),
                settings,
            )
            sha.update(repr(identity).encode())
            _STATE["salt"] = sha.hexdigest()
        return _STATE["salt"]


def digest(key: object, signature: object) -> str:
    """Return the entry name for a kernel key (any repr-stable value) and its argument signature."""
    return hashlib.sha256(f"{_salt()}\0{key!r}\0{signature!r}".encode()).hexdigest()


def _paths(name: str) -> tuple[Path, Path]:
    directory = cache_dir()
    return directory / f"{name}.o", directory / f"{name}.sum"


def _remove(*paths: Path) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink()


def load(name: str, *, ffi: bool = True):
    """Return the cached kernel named ``name`` as a callable, or ``None``."""
    if cache_dir() is None:
        return None
    obj, checksum = _paths(name)
    if not (obj.exists() and checksum.exists()):
        return None
    start = time.perf_counter()
    try:
        if not (_private(obj, directory=False) and _private(checksum, directory=False)):
            raise OSError("entry is not private")
        data = obj.read_bytes()
        if checksum.read_text().strip() != hashlib.sha256(data).hexdigest():
            raise OSError("checksum mismatch")
        import cutlass.cute as cute

        module = cute.runtime.load_module(str(obj), enable_tvm_ffi=ffi)
        function = getattr(module, "k" + name[:32])
    except Exception:  # a damaged or stale entry is rebuilt by the caller
        _remove(obj, checksum)
        return None
    with _LOCK:
        _STATE["keep"].append(module)  # the execution engine must outlive the function
    with contextlib.suppress(OSError):
        os.utime(obj)
    STATS["hits"] += 1
    STATS["load_s"] += time.perf_counter() - start
    return function


def store(name: str, compiled, *, ffi: bool = True) -> None:
    """Export a freshly compiled kernel as ``name`` (best effort: a failure leaves no entry)."""
    directory = cache_dir()
    if directory is None:
        return
    obj, checksum = _paths(name)
    temporary: list[Path] = []
    try:
        handle, path = tempfile.mkstemp(suffix=".o", prefix=".tmp-", dir=directory)
        os.close(handle)
        temporary.append(Path(path))
        if ffi:
            compiled.export_to_c(path, function_name="k" + name[:32])
            data = Path(path).read_bytes()
        else:
            data = compiled.dump_to_object("k" + name[:32])
            Path(path).write_bytes(data)
        os.chmod(path, 0o600)
        handle, sum_path = tempfile.mkstemp(suffix=".sum", prefix=".tmp-", dir=directory)
        temporary.append(Path(sum_path))
        with os.fdopen(handle, "w") as stream:
            stream.write(hashlib.sha256(data).hexdigest())
        os.replace(path, obj)
        os.replace(sum_path, checksum)
        temporary.clear()
        STATS["stored"] += 1
        _trim(directory)
    except Exception:  # the cache is an optimization: the compiled kernel is still used
        _remove(*temporary)


def _trim(directory: Path) -> None:
    """Keep the directory under its size bound: the least recently used entries go first."""
    limit = float(os.environ.get("NVALCHEMI_MODELS_COMPILE_CACHE_MAX_GB", "2")) * (1 << 30)
    entries = []
    for path in directory.iterdir():
        with contextlib.suppress(OSError):
            status = path.lstat()
            if path.name.startswith(".tmp-"):
                if time.time() - status.st_mtime > 3600:  # left by a killed process
                    path.unlink()
            elif path.suffix == ".o":
                entries.append((status.st_mtime, status.st_size, path))
    total = sum(size for _, size, _ in entries)
    if limit <= 0 or total <= limit:
        return
    for _, size, path in sorted(entries):
        if total <= 0.75 * limit:
            break
        _remove(path, path.with_suffix(".sum"))
        total -= size


def clear() -> int:
    """Remove every entry and return the number of kernels removed."""
    directory = cache_dir()
    if directory is None:
        return 0
    removed = 0
    for path in list(directory.iterdir()):
        if path.suffix in (".o", ".sum") or path.name.startswith(".tmp-"):
            removed += path.suffix == ".o" and not path.name.startswith(".tmp-")
            _remove(path)
    return removed
