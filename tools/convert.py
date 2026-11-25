# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Convert a maintained model or an explicit custom source through Models."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse a maintained-model or custom-recipe conversion command.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Argument vector excluding the program name; ``None`` reads
        ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed model/source selector, custom recipe/output/options, native module
        imports, upstream interpreter, cache directory and conversion flags.

    Raises
    ------
    SystemExit
        If arguments are malformed or the required mutually exclusive selector
        and upstream interpreter are missing.

    Notes
    -----
    ``--model`` selects the repository manifest workflow. ``--source`` requires
    a custom recipe and output path; its options file is a JSON object.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--model", help="manifest model identifier")
    selector.add_argument("--source", type=Path, help="trusted local source checkpoint")
    parser.add_argument("--recipe", help="custom module:factory or file.py:factory")
    parser.add_argument("--output", type=Path, help="custom native safetensors destination")
    parser.add_argument("--options", type=Path, help="JSON object passed to the recipe")
    parser.add_argument(
        "--native-module",
        action="append",
        default=[],
        help="application module imported before registered target lookup; repeatable",
    )
    parser.add_argument("--upstream-python", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="manifest source and native cache")
    parser.add_argument("--reconvert", action="store_true", help="force a fresh conversion")
    parser.add_argument(
        "--skip-numerical-validation",
        action="store_true",
        help="explicitly record that numerical qualification was skipped",
    )
    return parser.parse_args(arguments)


def _load_custom_recipe(entry: str) -> Any:
    """Import and call a factory named by a custom recipe entry.

    Parameters
    ----------
    entry : str
        ``module:factory`` or ``file.py:factory`` entry. The factory attribute
        may be dotted within the imported module.

    Returns
    -------
    Any
        Value returned by the explicitly selected callable; the conversion
        driver later validates that it is a ``ConversionRecipe``.

    Raises
    ------
    TypeError
        If the selected attribute is not callable.
    ValueError
        If the entry syntax or file loader is invalid.
    ImportError, OSError, AttributeError
        If the requested module, file, or dotted factory cannot be imported or
        resolved. Exceptions raised by the factory propagate unchanged.
    """
    target, separator, attribute = entry.partition(":")
    if not separator or not target or not attribute:
        raise ValueError("--recipe must be module:factory or file.py:factory")
    if "." in attribute and not all(part.isidentifier() for part in attribute.split(".")):
        raise ValueError("--recipe factory must be a dotted Python identifier")
    if target.endswith(".py") or "/" in target or "\\" in target:
        path = Path(target).expanduser().resolve(strict=True)
        module_spec = importlib.util.spec_from_file_location("_nvalchemi_custom_recipe", path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"could not load custom recipe file: {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_spec.name] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    value: Any = module
    for name in attribute.split("."):
        value = getattr(value, name)
    if not callable(value):
        raise TypeError("custom recipe entry must name a callable factory")
    return value()


def _read_options(path: Path | None) -> dict[str, object]:
    """Read an optional UTF-8 JSON object without evaluating source code."""
    if path is None:
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("--options must contain a JSON object with string keys")
    return value


def _convert(arguments: argparse.Namespace) -> Path:
    """Resolve CLI inputs and invoke the shared conversion transaction.

    Parameters
    ----------
    arguments : argparse.Namespace
        Namespace returned by :func:`parse_args`.

    Returns
    -------
    pathlib.Path
        Absolute path returned by the generic checkpoint converter.

    Raises
    ------
    FileNotFoundError
        If the selected upstream interpreter is unavailable.
    ValueError
        If maintained/custom modes are mixed or required custom arguments are
        missing.
    RuntimeError
        If the shared conversion transaction fails at a named stage.

    Notes
    -----
    Repository checkpoint, recipe, and converter imports are delayed until after
    parsing so ``--help`` does not load those workflows.
    """
    if arguments.model is not None:
        if (
            any(
                value is not None
                for value in (
                    arguments.source,
                    arguments.recipe,
                    arguments.output,
                    arguments.options,
                )
            )
            or arguments.native_module
        ):
            raise ValueError(
                "manifest mode does not accept source, recipe, output, options or native modules"
            )
        from tools._checkpoints import (
            download_verified,
            load_manifest,
            resolve_cache_dir,
            select_models,
        )
        from tools.conversion import get_recipe

        spec = select_models((arguments.model,), manifest=load_manifest())[0]
        cache_dir = resolve_cache_dir(arguments.cache_dir)
        source = download_verified(spec, cache_dir)
        output = cache_dir / f"{spec.model}.safetensors"
        options = {"task": spec.task} if spec.task is not None else {}
        recipe = get_recipe(spec.family)
    else:
        if arguments.recipe is None or arguments.output is None:
            raise ValueError("custom conversion requires --source, --recipe and --output")
        if arguments.cache_dir is not None:
            raise ValueError("--cache-dir is available only with --model")
        for module_name in arguments.native_module:
            importlib.import_module(module_name)
        recipe = _load_custom_recipe(arguments.recipe)
        source = arguments.source
        output = arguments.output
        options = _read_options(arguments.options)

    from tools.converter import convert_checkpoint

    return convert_checkpoint(
        source,
        output,
        recipe=recipe,
        upstream_python=arguments.upstream_python,
        options=options,
        reconvert=arguments.reconvert,
        skip_numerical_validation=arguments.skip_numerical_validation,
    )


def main(arguments: list[str] | None = None) -> int:
    """Run one conversion and reserve standard output for the result path.

    Parameters
    ----------
    arguments : list[str] or None, optional
        CLI arguments excluding the program name, or ``None`` to read
        ``sys.argv[1:]``.

    Returns
    -------
    int
        Zero after a successful conversion and path report.

    Raises
    ------
    SystemExit
        If argument parsing fails.
    Exception
        Conversion, recipe-loading, or input errors propagate to the CLI caller.

    Notes
    -----
    Recipe and conversion diagnostics are redirected to standard error; success
    prints only the absolute native checkpoint path to standard output.
    """
    args = parse_args(arguments)
    with contextlib.redirect_stdout(sys.stderr):
        output = _convert(args)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
