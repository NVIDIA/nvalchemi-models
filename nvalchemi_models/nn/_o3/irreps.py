# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight O3 irreps algebra for equivariant neural networks.

This module parses compact irreps strings such as ``"16x0e + 16x1o"``, computes
feature dimensions and slices, and combines irreps by direct sum (``+``) and
tensor product (``*``).

An *irrep* of O3 is identified by its degree ``ell`` (``l``) and parity ``p``
(``+1`` for even/``e``, ``-1`` for odd/``o``) and has dimension ``2 * ell + 1``.
An :class:`Irreps` is an ordered multiset of ``(multiplicity, Irrep)`` pairs.

Examples
--------
>>> ir = Irreps.parse("16x0e + 16x1o + 16x2e")
>>> ir.dim
144
>>> str(ir)
'16x0e+16x1o+16x2e'

"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = (
    "Irrep",
    "Irreps",
    "spherical_harmonics_irreps",
)


_IRREP_TOKEN = re.compile(r"(\d+)x(\d+)([eo])")


@dataclass(frozen=True)
class Irrep:
    """A single irreducible representation of the orthogonal group O3.

    Parameters
    ----------
    ell : int
        Non-negative angular degree ``l`` of the representation.
    p : int
        Parity of the representation: ``+1`` for even (``e``) or ``-1`` for odd
        (``o``).

    Examples
    --------
    >>> Irrep(ell=1, p=-1).dim
    3
    >>> Irrep(ell=0, p=1).is_scalar()
    True

    """

    ell: int
    p: int

    @property
    def dim(self) -> int:
        """Representation dimension, equal to ``2 * ell + 1``."""
        return 2 * self.ell + 1

    def is_scalar(self) -> bool:
        """Return ``True`` for the trivial scalar irrep (``ell == 0`` and ``p == 1``)."""
        return self.ell == 0 and self.p == 1

    def __eq__(self, other: object) -> bool:
        """Compare irreps by angular degree and parity."""
        if not isinstance(other, Irrep):
            return NotImplemented
        return self.ell == other.ell and self.p == other.p


@dataclass
class Irreps:
    """An ordered direct sum of irreps with multiplicities.

    An ``Irreps`` instance is a list of ``(multiplicity, Irrep)`` tuples whose
    order is significant: it determines the layout of the corresponding feature
    tensor along its irreps dimension.

    Parameters
    ----------
    items : list of tuple of (int, Irrep)
        ``(multiplicity, irrep)`` pairs, in layout order.

    Examples
    --------
    >>> ir = Irreps.parse("2x0e + 1x1o")
    >>> len(ir)
    2
    >>> ir.dim
    5

    """

    items: list[tuple[int, Irrep]]

    @classmethod
    def parse(cls, spec: str) -> Irreps:
        """Parse an irreps string into an :class:`Irreps` instance.

        Parameters
        ----------
        spec : str
            Irreps specification such as ``"16x0e + 16x1o"``. Whitespace is
            ignored and an empty string yields an empty :class:`Irreps`. Each
            token must match ``"<mul>x<l><e|o>"``.

        Returns
        -------
        Irreps
            The parsed irreps.

        Raises
        ------
        ValueError
            If a token does not match the expected ``"<mul>x<l><e|o>"`` form.

        Examples
        --------
        >>> str(Irreps.parse("4x0e + 2x1o"))
        '4x0e+2x1o'

        """
        normalized = spec.replace(" ", "")
        if not normalized:
            return cls([])
        items: list[tuple[int, Irrep]] = []
        for token in normalized.split("+"):
            match = _IRREP_TOKEN.fullmatch(token)
            if not match:
                raise ValueError(f"unsupported irreps token: {token!r}")
            mul = int(match.group(1))
            ell = int(match.group(2))
            parity = 1 if match.group(3) == "e" else -1
            items.append((mul, Irrep(ell=ell, p=parity)))
        return cls(items)

    @property
    def num_irreps(self) -> int:
        """Total number of irreps counting multiplicity (sum of multiplicities)."""
        return sum(mul for mul, _ in self.items)

    @property
    def dim(self) -> int:
        """Total feature dimension, i.e. ``sum(mul * (2 * l + 1))``."""
        return sum(mul * ir.dim for mul, ir in self.items)

    def count(self, irrep: Irrep) -> int:
        """Return the total multiplicity of ``irrep`` across all entries.

        Parameters
        ----------
        irrep : Irrep
            The irrep to match (by ``ell`` and ``p``).

        Returns
        -------
        int
            Summed multiplicity of all matching entries.

        Examples
        --------
        >>> Irreps.parse("4x0e + 8x0e + 2x1o").count(Irrep(ell=0, p=1))
        12

        """
        return sum(mul for mul, ir in self.items if ir.ell == irrep.ell and ir.p == irrep.p)

    def simplify(self) -> Irreps:
        """Merge adjacent identical irreps and drop zero-multiplicity entries.

        Only *consecutive* entries with the same irrep are merged; the relative
        order of distinct irreps is preserved. Use :meth:`sort` first to group all
        identical irreps together.

        Returns
        -------
        Irreps
            The simplified irreps.

        Examples
        --------
        >>> str(Irreps.parse("1x0e + 1x0e + 2x1o").simplify())
        '2x0e+2x1o'

        """
        out: list[tuple[int, Irrep]] = []
        for mul, ir in self.items:
            if out and out[-1][1] == ir:
                out[-1] = (out[-1][0] + mul, ir)
            elif mul > 0:
                out.append((mul, ir))
        return Irreps(out)

    def sort(self) -> tuple[Irreps, list[int]]:
        """Sort entries by ``(ell, parity, multiplicity)`` and report the permutation.

        Returns
        -------
        sorted_irreps : Irreps
            The entries reordered ascending by ``(ell, p, mul)``.
        permutation : list of int
            ``permutation[i]`` is the new index of the entry originally at index
            ``i``.

        Examples
        --------
        >>> sorted_irreps, perm = Irreps.parse("1x1o + 1x0e").sort()
        >>> str(sorted_irreps), perm
        ('1x0e+1x1o', [1, 0])

        """
        indexed = list(enumerate(self.items))
        indexed.sort(key=lambda item: (item[1][1].ell, item[1][1].p, item[1][0]))
        perm = [0] * len(indexed)
        new_items: list[tuple[int, Irrep]] = []
        for new_idx, (old_idx, value) in enumerate(indexed):
            perm[old_idx] = new_idx
            new_items.append(value)
        return Irreps(new_items), perm

    def slices(self) -> list[slice]:
        """Return the per-entry slices into the flattened feature dimension.

        Returns
        -------
        list of slice
            One :class:`slice` per entry, marking the contiguous span that entry
            occupies along the feature axis.

        Examples
        --------
        >>> Irreps.parse("2x0e + 1x1o").slices()
        [slice(0, 2, None), slice(2, 5, None)]

        """
        out: list[slice] = []
        start = 0
        for mul, ir in self.items:
            dim = mul * ir.dim
            out.append(slice(start, start + dim))
            start += dim
        return out

    def __iter__(self):
        """Iterate over ``(multiplicity, Irrep)`` entries in layout order."""
        return iter(self.items)

    def __len__(self) -> int:
        """Return the number of irreps entries."""
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[int, Irrep]:
        """Return the entry at ``idx``."""
        return self.items[idx]

    def __add__(self, other: Irreps) -> Irreps:
        """Concatenate two irreps (direct sum), preserving order.

        Parameters
        ----------
        other : Irreps
            Representation entries appended after this instance's entries.

        Returns
        -------
        Irreps
            Direct sum containing this instance's entries followed by
            ``other``'s entries.

        Examples
        --------
        >>> str(Irreps.parse("2x0e") + Irreps.parse("1x1o"))
        '2x0e+1x1o'

        """
        return Irreps(list(self.items) + list(other.items))

    def __mul__(self, other: Irreps) -> Irreps:
        """Tensor (Clebsch-Gordan) product of two irreps, then simplify.

        Each pair of entries produces output irreps for every degree ``l`` in
        ``|l1 - l2| .. l1 + l2`` with parity ``p1 * p2`` and multiplicity
        ``mul1 * mul2``. The result is passed through :meth:`simplify`.

        Parameters
        ----------
        other : Irreps
            Right-hand representation in the tensor product.

        Returns
        -------
        Irreps
            Simplified representation containing all allowed coupled degrees.

        Examples
        --------
        >>> str(Irreps.parse("2x0e") * Irreps.parse("1x1o"))
        '2x1o'

        """
        out = [
            (mul1 * mul2, Irrep(ell=ell, p=ir1.p * ir2.p))
            for mul1, ir1 in self.items
            for mul2, ir2 in other.items
            for ell in range(abs(ir1.ell - ir2.ell), ir1.ell + ir2.ell + 1)
        ]
        return Irreps(out).simplify()

    def __contains__(self, irrep: Irrep) -> bool:
        """Return whether an equal irrep occurs in this direct sum."""
        return any(ir.ell == irrep.ell and ir.p == irrep.p for _, ir in self.items)

    def __str__(self) -> str:
        """Format entries as a compact irreps specification."""
        return "+".join(f"{mul}x{ir.ell}{'e' if ir.p == 1 else 'o'}" for mul, ir in self.items)


def spherical_harmonics_irreps(max_ell: int) -> Irreps:
    """Build the irreps of real spherical harmonics up to degree ``max_ell``.

    Spherical harmonics of degree ``l`` have natural parity ``(-1) ** l`` and
    multiplicity one, so the result is ``1x0e + 1x1o + 1x2e + ...``.

    Parameters
    ----------
    max_ell : int
        Maximum (inclusive) angular degree.

    Returns
    -------
    Irreps
        Irreps ``1x0e + ... + 1x(max_ell)`` with alternating parity.

    Examples
    --------
    >>> str(spherical_harmonics_irreps(2))
    '1x0e+1x1o+1x2e'

    """
    tokens = [f"1x{ell}{'e' if ell % 2 == 0 else 'o'}" for ell in range(max_ell + 1)]
    return Irreps.parse("+".join(tokens))
