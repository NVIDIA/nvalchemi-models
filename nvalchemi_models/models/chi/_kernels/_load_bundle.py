# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loading of a per-architecture kernel entry with its sibling files private to it.

Kernel bundles import their sibling files by bare name (``import kernel``), and several bundles ship a file of the same name. A
bare name left in ``sys.modules`` after one bundle loaded would answer the next bundle's ``import kernel`` with the first
bundle's module. :func:`load_bundle` therefore gives every sibling a module name of its own, ``_chi_<tag>_<name>``: the sibling
is created under that name (so its ``__name__``, the ``__module__`` of its functions and ``sys.modules[__name__]`` agree), stays
registered under it for the life of the process, and is the module the bare ``import`` inside the bundle resolves to while the
entry loads. No bare name is left behind: a module of the same bare name that was resident is set aside during the load and
put back afterwards.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any


def _inside(file: str, dirs: list[str]) -> bool:
    return any(file.startswith(d + os.sep) for d in dirs)


def check_siblings(siblings: dict[str, Any], dirs: list[str]) -> None:
    """Raise ``ImportError`` for a sibling module whose file is not in one of ``dirs`` (it would be another bundle's file)."""
    for name, mod in siblings.items():
        file = os.path.abspath(getattr(mod, "__file__", None) or "")
        if not _inside(file, dirs):
            raise ImportError(
                f"sibling module {name!r} resolved to {file!r}, outside the bundle directories {dirs}"
            )


class _SiblingLoader(importlib.machinery.SourceFileLoader):
    """Creates the module under its private name and registers it there before its code runs."""

    def __init__(self, name: str, path: str, private: str) -> None:
        super().__init__(name, path)
        self._private = private

    def create_module(self, spec):  # noqa: ANN001
        mod = types.ModuleType(self._private)
        sys.modules[self._private] = mod
        return mod

    def exec_module(self, module):  # noqa: ANN001
        exec(self.get_code(self.name), module.__dict__)  # noqa: S102  the bundle's own source file


class _SiblingFinder(importlib.abc.MetaPathFinder):
    """Answers the bare import of a sibling file of the bundle with that file, as a module of the private name."""

    def __init__(self, tag: str, files: dict[str, str]) -> None:
        self._tag = tag.lstrip("_")
        self._files = files

    def find_spec(self, fullname, path=None, target=None):  # noqa: ANN001
        file = self._files.get(fullname) if path is None else None
        if file is None:
            return None
        loader = _SiblingLoader(fullname, file, f"_chi_{self._tag}_{fullname}")
        return importlib.util.spec_from_file_location(fullname, file, loader=loader)


def load_bundle(
    tag: str, path: str | os.PathLike, *dirs: str | os.PathLike, resident: tuple[str, ...] = ()
) -> Any:
    """Import the entry file ``path`` under the module name ``tag`` with ``dirs`` on ``sys.path`` and return the module.

    The sibling files in ``dirs`` (the first directory that has a name wins) load under private names, see the module docstring;
    the entry keeps them in ``_chi_bundle_siblings`` under their bare names. ``resident``: sibling modules the bundle imports
    inside functions at call time; they are imported now and stay in ``sys.modules`` under their bare names (those names are not
    shared with another bundle); a name this architecture does not ship is skipped.
    """
    dirs_s = [os.path.abspath(str(d)) for d in dirs]
    files: dict[str, str] = {}
    for d in dirs_s:
        for p in sorted(Path(d).glob("*.py")):
            files.setdefault(p.stem, str(p))
    own = {n: f for n, f in files.items() if n not in resident}
    shadowed = {n: sys.modules.pop(n) for n in files if n in sys.modules}
    finder = _SiblingFinder(tag, own)
    sys.meta_path.insert(0, finder)
    sys.path[:0] = dirs_s
    before = set(sys.modules)
    siblings: dict[str, Any] = {}
    try:
        spec = importlib.util.spec_from_file_location(tag, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[tag] = mod
        try:
            spec.loader.exec_module(mod)
            for name in resident:
                if name in files:
                    importlib.import_module(name)
        except BaseException:
            sys.modules.pop(tag, None)
            for name in own:
                sys.modules.pop(f"_chi_{tag.lstrip('_')}_{name}", None)
            raise
    finally:
        sys.meta_path.remove(finder)
        for name in set(files) & (set(sys.modules) - before):
            siblings[name] = sys.modules[name]
            if name not in resident:
                del sys.modules[name]  # the private name stays registered
        for name, old in shadowed.items():
            sys.modules.setdefault(name, old)
        for d in dirs_s:
            if d in sys.path:
                sys.path.remove(d)
    check_siblings(siblings, dirs_s)
    mod._chi_bundle_siblings = siblings
    return mod
