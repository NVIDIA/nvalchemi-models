# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small public vocabulary shared by atomistic potential families.

This module deliberately describes only atomistic potentials.  Generative
models have different inputs, execution lifecycles, and results, so they do
not inherit this interface.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

__all__ = ("PotentialOutputs", "PotentialRequest")


PotentialOutputs = dict[str, torch.Tensor]
"""Plain tensor mapping produced by an atomistic potential evaluation.

Standard keys follow the Toolkit model-output vocabulary:

=====================  ============  ================
Key                    Shape         Units
=====================  ============  ================
``energy``             ``[B,1]``     eV
``atomic_energies``     ``[N]``       eV
``forces``             ``[N,3]``     eV/Angstrom
``stress``             ``[B,3,3]``   eV/Angstrom^3
=====================  ============  ================

A model may declare
additional keys; callers must not assume a closed set of properties. The
alias does not impose a key order. Raw model outputs retain the producer's
insertion order; shared runners and the output resolver select requested keys
in sorted name order.
"""


@dataclass(frozen=True, slots=True)
class PotentialRequest:
    """Immutable selection of potential output keys.

    Parameters
    ----------
    outputs : iterable of str, optional
        Requested property names.  The default requests total ``"energy"``.
        The request is normalized to a :class:`frozenset`, so it is suitable as
        a cache key for a specialized execution runner.  Pass a one-element
        iterable such as ``("energy",)`` to request one property.

    Raises
    ------
    ValueError
        If no outputs are requested or a requested key is empty.
    TypeError
        If ``outputs`` is a string instead of an iterable of names.

    Examples
    --------
    >>> request = PotentialRequest(("energy", "forces"))
    >>> request.requires("forces")
    True

    Notes
    -----
    Gradient retention is an execution contract, not an output key.
    Inference predictors return detached tensors. Models'
    ``make_training_runner`` methods retain parameter-gradient graphs in
    either train or eval mode; module mode controls layer behavior
    independently of autograd.
    """

    outputs: frozenset[str] = frozenset({"energy"})

    def __init__(self, outputs: Iterable[str] = ("energy",)) -> None:
        """Normalize and validate requested output names."""
        if isinstance(outputs, str):
            raise TypeError(
                "outputs must be an iterable of names, not a string; "
                "use ('energy',) to request one output"
            )
        normalized = frozenset(outputs)
        if not normalized:
            raise ValueError("a potential request must select at least one output")
        if any(not isinstance(name, str) or not name for name in normalized):
            raise ValueError("potential output names must be non-empty strings")
        object.__setattr__(self, "outputs", normalized)

    def requires(self, name: str) -> bool:
        """Return whether ``name`` is requested.

        Parameters
        ----------
        name : str
            Output name to inspect.

        Returns
        -------
        bool
            Whether the output is selected.
        """
        return name in self.outputs
