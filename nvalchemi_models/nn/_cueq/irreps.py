# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversions between local and cuEquivariance irrep representations."""

from __future__ import annotations

import cuequivariance as cue

from nvalchemi_models.nn._o3.irreps import Irrep, Irreps

__all__ = ("cue_irreps", "local_irreps")


def cue_irreps(group: type, irreps: Irreps) -> cue.Irreps:
    """Convert local irreps to cuEquivariance irreps for ``group``.

    SO3 irreps have no parity label, so local parity is intentionally erased for
    that group while preserving multiplicity, angular degree, and ordering.

    Parameters
    ----------
    group : type
        cuEquivariance group class, such as ``cue.SO3`` or ``cue.O3``.
    irreps : Irreps
        Local irreps to convert.

    Returns
    -------
    cue.Irreps
        Equivalent cuEquivariance irreps, with parity omitted for SO3.
    """
    if group is cue.SO3:
        return cue.Irreps(
            group,
            [(multiplicity, group(irrep.ell)) for multiplicity, irrep in irreps],
        )
    return cue.Irreps(group, str(irreps))


def local_irreps(irreps: cue.Irreps, template: Irreps, *, group: type) -> Irreps:
    """Convert descriptor output irreps to local irreps using ``template`` parity.

    For SO3, ``template`` supplies the parity label for each angular degree.
    A degree with conflicting labels is ambiguous and therefore rejected.

    Parameters
    ----------
    irreps : cue.Irreps
        cuEquivariance irreps to convert.
    template : Irreps
        Local irreps supplying parity labels when ``group`` is SO3.
    group : type
        cuEquivariance group class associated with ``irreps``.

    Returns
    -------
    Irreps
        Local irreps preserving multiplicity and degree, with parity recovered
        from ``template`` for SO3.

    Raises
    ------
    ValueError
        If the SO3 template assigns conflicting parity to one degree or lacks a
        parity label needed by the converted irreps.
    """
    if group is not cue.SO3:
        return Irreps([(multiplicity, Irrep(irrep.l, irrep.p)) for multiplicity, irrep in irreps])

    parity_by_ell: dict[int, int] = {}
    for _, irrep in template.items:
        if irrep.ell in parity_by_ell and parity_by_ell[irrep.ell] != irrep.p:
            raise ValueError("SO3 conversion requires one parity label per angular degree")
        parity_by_ell[irrep.ell] = irrep.p
    try:
        return Irreps(
            [
                (multiplicity, Irrep(irrep.l, parity_by_ell[irrep.l]))
                for multiplicity, irrep in irreps
            ]
        )
    except KeyError as error:
        raise ValueError(
            "SO3 template is missing a parity label for descriptor output degree"
        ) from error
