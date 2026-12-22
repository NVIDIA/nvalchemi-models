# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""Composable output operations for the FP16x3 GEMMs.

Used by :mod:`..sm90.wgmma_fp16x3` on sm90 and :mod:`.mma_fp16x3` on sm80/sm120.

An output operation group is a compile-time object that the GEMM kernel traces inline once
per output tile, after the last fold, with the tile's unscaled FP32 result in
registers (one kernel per output operations, no runtime dispatch). It declares the
tensors it needs as :class:`Operand` objects; the GEMM passes the declared
tensors through, in declaration order, without knowing what they mean:

- ``column``: an FP32 vector over the GEMM's ``N`` columns (column scales, bias);
- ``row``: an FP32 vector over the ``M`` rows;
- ``index``: an int32 vector over the ``M`` rows (a row map, see below);
- ``matrix``: an FP32 ``[M, width * N]`` input or (``output``) output.

A matrix may instead be *row-mapped* through an ``index`` operand ``rows``:
an ``[R, width * N]`` tensor with its own row count whose row ``rows[m]``
goes with GEMM row ``m`` (:class:`AddInput` gathers it, :class:`Store`
scatters to it; a negative entry skips the step for that row). Each index
entry is read once per accumulator row; the matrix rows are accessed with the
same vector width as unmapped ones.

:class:`OutputOps` composes one from element-wise :class:`Step` objects, each a
compile-time object with one operand and a ``@cute.jit`` element function,
applied in order to every element of the tile::

    OutputOps(ColumnScale(), Bias(), AddInput("residual"), Store())

computes ``out = total * col_inv + bias + residual``. The plain GEMM is
``OutputOps(ColumnScale(), Store())``, and
``OutputOps(ColumnScale(), AddInput("x", rows="rows"), Store(rows="rows"))``
writes ``out[rows[m]] = total[m] * col_inv + x[rows[m]]``. Each GEMM supplies
the fragment plumbing (its ``apply_steps``, ``apply_column_steps`` and, for
row maps, ``apply_mapped_steps`` with ``row_slices`` and ``column_entry``):
which elements a thread holds, vectorized loads and stores on whole tiles,
predicates on ragged ones (the ``mma.sync`` kernel stages column operands in
shared memory once per CTA). The steps themselves are shared. Output operations whose
elements are not independent, like the gated (SwiGLU-family) ones that pair a value column with
a gate column, subclass :class:`TileOutputOps` directly with the same operand
declarations and reuse the steps for their column scale and bias.

Output operations hold no per-call state. Instances key the compile caches by
identity (a C-level hash on the per-call path), so callers pass long-lived
instances (module-level or from an ``lru_cache`` factory such as
:func:`linear_output_ops`).
"""

from __future__ import annotations

__all__ = (
    "LINEAR",
    "AddInput",
    "Bias",
    "ColumnScale",
    "OutputOps",
    "Operand",
    "RowScale",
    "Step",
    "Store",
    "TileOutputOps",
    "apply_mapped_rows",
    "column",
    "index",
    "linear_output_ops",
    "linear_operands",
    "matrix",
    "operand_view",
    "output",
    "row",
    "scatter_output_ops",
    "scatter_operands",
    "split_leading_column_steps",
)

from fractions import Fraction
from functools import lru_cache
from typing import Literal, NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_tensor

OperandKind = Literal["column", "row", "index", "matrix"]


class Operand(NamedTuple):
    """A tensor an output operation reads or writes, by name and kind (see the module docstring)."""

    name: str
    kind: OperandKind
    #: Whether the output operations write it (matrices only).
    output: bool = False
    #: Width of a matrix as a multiple of the GEMM width ``N``.
    width: Fraction = Fraction(1)
    #: The ``index`` operand mapping GEMM rows to this matrix's rows (``None``: the same rows).
    rows: str | None = None

    def columns(self, N: int) -> int:
        """Width of this matrix operand for GEMM width ``N``."""
        width = self.width * N
        assert width.denominator == 1, f"{self.name}: width {self.width} of N={N}"
        return int(width)

    def fake(self, rows, N: int):
        """Fake tensor for ``cute.compile`` (``rows``: the GEMM's symbolic row count)."""
        if self.kind == "column":
            shape, stride = (N,), (1,)
        elif self.kind == "row":
            shape, stride = (rows,), (1,)
        elif self.kind == "index":
            return make_fake_tensor(cutlass.Int32, (rows,), (1,), assumed_align=4)
        else:
            width = self.columns(N)
            if self.rows is not None:
                rows = cute.sym_int32()  # a row-mapped matrix has its own row count
            shape, stride = (rows, width), (width, 1)
        return make_fake_tensor(cutlass.Float32, shape, stride, assumed_align=16)


def column(name: str) -> Operand:
    return Operand(name, "column")


def row(name: str) -> Operand:
    return Operand(name, "row")


def index(name: str) -> Operand:
    return Operand(name, "index")


def matrix(name: str, width: Fraction | int = 1, *, rows: str | None = None) -> Operand:
    return Operand(name, "matrix", False, Fraction(width), rows)


def output(name: str, width: Fraction | int = 1, *, rows: str | None = None) -> Operand:
    return Operand(name, "matrix", True, Fraction(width), rows)


def operand_view(operand: Operand, tensor, num_rows, num_cols):
    """``tensor`` as an ``[M, N]`` tensor (vectors broadcast), to partition like the tile."""
    if operand.kind == "column":
        return cute.make_tensor(
            tensor.iterator, cute.make_layout((num_rows, num_cols), stride=(0, 1))
        )
    if operand.kind == "row":
        return cute.make_tensor(
            tensor.iterator, cute.make_layout((num_rows, num_cols), stride=(1, 0))
        )
    return tensor


# -----
# Steps
# -----
class Step:
    """One element-wise stage of an :class:`OutputOps`: ``value = element(value, x)``.

    ``x`` is the element of :attr:`operand` at the same row and column (a
    vector's entry for that column or row; for a row-mapped matrix, its row
    ``rows[m]``, and the step is skipped where that is negative).
    :class:`Store` writes ``value`` instead.
    """

    operand: Operand
    #: The ``index`` operand mapping GEMM rows to the operand's rows, or ``None``.
    rows: str | None = None

    @property
    def operands(self) -> tuple[Operand, ...]:
        """The operands this step declares: its row map, if any, then :attr:`operand`."""
        return (self.operand,) if self.rows is None else (index(self.rows), self.operand)

    @property
    def per_row(self) -> bool:
        """Whether the step reads or writes anything indexed by row."""
        return self.operand.kind != "column"

    def element(self, value, x):
        raise NotImplementedError

    def __repr__(self) -> str:
        rows = "" if self.rows is None else f", rows={self.rows!r}"
        return f"{type(self).__name__}({self.operand.name!r}{rows})"


class ColumnScale(Step):
    """``value * x[column]`` (the packed weights' per-column power-of-two scales)."""

    def __init__(self, name: str = "col_inv"):
        self.operand = column(name)

    @cute.jit
    def element(self, value, x):
        return value * x


class Bias(Step):
    """``value + x[column]``."""

    def __init__(self, name: str = "bias"):
        self.operand = column(name)

    @cute.jit
    def element(self, value, x):
        return value + x


class RowScale(Step):
    """``value * x[row]``."""

    def __init__(self, name: str = "row_scale"):
        self.operand = row(name)

    @cute.jit
    def element(self, value, x):
        return value * x


class AddInput(Step):
    """``value + x[row, column]`` for an ``[M, N]`` input (e.g. a residual).

    With ``rows`` (an index operand name) the input is ``[R, N]`` and GEMM row
    ``m`` adds its row ``rows[m]`` (nothing where that is negative).
    """

    def __init__(self, name: str = "residual", rows: str | None = None):
        self.operand = matrix(name, rows=rows)
        self.rows = rows

    @cute.jit
    def element(self, value, x):
        return value + x


class Store(Step):
    """Write ``value`` to the ``[M, N]`` output; later steps continue from ``value``.

    With ``rows`` (an index operand name) the output is ``[R, N]`` and GEMM row
    ``m`` lands in its row ``rows[m]`` (dropped where that is negative).
    """

    def __init__(self, name: str = "out", rows: str | None = None):
        self.operand = output(name, rows=rows)
        self.rows = rows

    def element(self, value, x):
        return value


# -----------------
# Output operations
# -----------------
class TileOutputOps:
    """What the GEMM does with a finished output tile (see the module docstring).

    The kernel calls :meth:`apply` once per tile with ``total`` holding the
    tile's unscaled FP32 result and ``acc`` (retired) as scratch registers.
    Subclasses make it a ``@cute.jit`` method, so it is traced into the GEMM
    kernel; the class attributes, :attr:`operands` and :meth:`out_block_n`
    tell the GEMM's host side what the output operations need.
    """

    #: Required CTA tile width (``None``: any; the ``mma.sync`` kernel's is 128).
    block_n: int | None = None
    #: Required multiple of the GEMM width ``N`` (``B``'s columns).
    n_multiple = 1
    #: The declared tensors, in the order the GEMM receives them.
    operands: tuple[Operand, ...] = ()

    def out_block_n(self, block_n: int) -> int:
        """Width of the output tiles that ``thr_out`` partitions (see :meth:`apply`)."""
        return block_n

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(op.name for op in self.operands)

    def named(self, operands) -> dict:
        """The tensors passed to :meth:`apply`, by operand name (at trace time)."""
        return dict(zip(self.names, operands, strict=True))

    def fake_operands(self, rows, N: int) -> tuple:
        """Fake tensors for ``cute.compile``, in declaration order."""
        return tuple(op.fake(rows, N) for op in self.operands)

    # The GEMM's fragment plumbing, through the output operations: the DSL rejects method
    # calls on a ``@cute.jit`` function's arguments inside dynamic control flow.
    def tile_part(self, gemm, thr_mma, tensor, tile_coord):
        """This thread's elements of output tile ``tile_coord`` of an ``[M, N]`` tensor."""
        return gemm.tile_part(thr_mma, tensor, tile_coord)

    def column_steps(self, gemm, steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total):
        """Column-vector ``steps`` on the whole tile (the GEMM's ``apply_column_steps``)."""
        gemm.apply_column_steps(steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total)

    def apply(self, gemm, thr_mma, thr_out, operands, tile_coord, num_rows, num_cols, acc, total):
        """Write output tile ``tile_coord`` of the ``num_rows x num_cols`` GEMM.

        ``thr_mma`` partitions the accumulator; ``thr_out`` partitions
        ``out_block_n``-wide tiles like the accumulator's first columns.
        ``operands`` are the declared tensors in order; on the ``mma.sync``
        kernel each column operand is this tile's ``bN`` entries, staged in
        shared memory.
        """
        raise NotImplementedError


def split_leading_column_steps(steps) -> tuple[tuple, tuple]:
    """The column-vector steps before the first per-row one, and the rest."""
    k = next((k for k, step in enumerate(steps) if step.per_row), len(steps))
    return steps[:k], steps[k:]


@cute.jit
def apply_mapped_rows(
    gemm, steps, ops, thr_mma, tile_coord, num_rows, num_cols, full_cols, acc, total
):
    """Run ``steps`` on the tile in ``total``, accumulator row by accumulator row.

    The GEMM's ``row_slices`` select the fragment values of one accumulator
    row of this thread and its ``column_entry`` reads a column operand. Each
    row reads its index entries once; a row-mapped matrix is then accessed at
    the mapped row (an :class:`AddInput` adds nothing and a :class:`Store` is
    skipped where the index is negative), an unmapped one at the GEMM row.
    With every column in range (``full_cols``) a step loads all of the
    thread's rows (``acc``, retired, stages them) before using any, with
    vector loads from clamped, in-bounds rows, so the rows' loads overlap;
    stores are predicated per row. Otherwise the steps go element by element
    for the columns in range.
    """
    tCcC = gemm.tile_part(thr_mma, cute.make_identity_tensor((num_rows, num_cols)), tile_coord)
    index_names = tuple(dict.fromkeys(step.rows for step in steps if step.rows is not None))
    slices = gemm.row_slices
    ids = [tCcC[coord] for coord in slices]
    vals = [total[coord] for coord in slices]
    scratch = [acc[coord] for coord in slices]
    rows = [ids[k][0][0] for k in range(len(slices))]
    # Clamped, so every load below is in bounds; nothing past num_rows is kept.
    safe_rows = [cutlass.min(row, num_rows - 1) for row in rows]
    src = [{name: ops[name][row] for name in index_names} for row in safe_rows]
    for step in steps:
        name = step.operand.name
        if cutlass.const_expr(step.operand.kind == "column"):
            for k in cutlass.range_constexpr(len(slices)):
                for j in cutlass.range_constexpr(cute.size(vals[k])):
                    col = ids[k][j][1]
                    x = gemm.column_entry(ops, name, cutlass.min(col, num_cols - 1), tile_coord)
                    if col < num_cols:
                        vals[k][j] = step.element(vals[k][j], x)
        elif cutlass.const_expr(step.operand.kind == "row"):
            for k in cutlass.range_constexpr(len(slices)):
                x = ops[name][safe_rows[k]]
                for j in cutlass.range_constexpr(cute.size(vals[k])):
                    vals[k][j] = step.element(vals[k][j], x)
        else:
            sources = safe_rows
            if cutlass.const_expr(step.rows is not None):
                sources = [entries[step.rows] for entries in src]
            parts = []
            for k in cutlass.range_constexpr(len(slices)):
                # Row ``sources[k]`` of the matrix, broadcast over the tile's rows.
                base = cute.domain_offset((cutlass.max(sources[k], 0), 0), ops[name])
                view = cute.make_tensor(
                    base.iterator, cute.make_layout((num_rows, num_cols), stride=(0, 1))
                )
                parts.append(gemm.tile_part(thr_mma, view, tile_coord)[slices[k]])
            live = [(rows[k] < num_rows) & (sources[k] >= 0) for k in range(len(slices))]
            if full_cols:
                if cutlass.const_expr(isinstance(step, Store)):
                    for k in cutlass.range_constexpr(len(slices)):
                        if live[k]:
                            cute.autovec_copy(vals[k], parts[k])
                else:
                    for k in cutlass.range_constexpr(len(slices)):
                        cute.autovec_copy(parts[k], scratch[k])
                    for k in cutlass.range_constexpr(len(slices)):
                        for j in cutlass.range_constexpr(cute.size(vals[k])):
                            value = step.element(vals[k][j], scratch[k][j])
                            vals[k][j] = cutlass.select_(live[k], value, vals[k][j])
            else:
                for k in cutlass.range_constexpr(len(slices)):
                    if live[k]:
                        for j in cutlass.range_constexpr(cute.size(vals[k])):
                            if ids[k][j][1] < num_cols:
                                if cutlass.const_expr(isinstance(step, Store)):
                                    parts[k][j] = vals[k][j]
                                else:
                                    vals[k][j] = step.element(vals[k][j], parts[k][j])


def _with_operands(steps) -> tuple[Operand, ...]:
    """The steps' operands in order of first use; a name must mean one operand."""
    operands: dict[str, Operand] = {}
    for step in steps:
        for op in step.operands:
            assert operands.setdefault(op.name, op) == op, f"operand {op.name!r} declared twice"
    return tuple(operands.values())


class OutputOps(TileOutputOps):
    """Element-wise steps applied in order to each element of the tile.

    At least one step must be a :class:`Store`; steps may share an operand by name.
    With row-mapped steps the GEMM runs them one accumulator row at a time
    (its ``apply_mapped_steps``); otherwise its ``apply_steps`` runs them.
    """

    def __init__(self, *steps: Step):
        assert all(isinstance(step, Step) for step in steps), steps
        assert any(isinstance(step, Store) for step in steps), "an output operation must store"
        self.steps = steps
        self.operands = _with_operands(steps)
        #: Whether a step reads or writes a row-mapped matrix.
        self.mapped = any(step.rows is not None for step in steps)
        assert not self.mapped or all(
            op.width == 1 for op in self.operands if op.kind == "matrix"
        ), "row-mapped output operations take [*, N] matrices"

    @cute.jit
    def apply(self, gemm, thr_mma, thr_out, operands, tile_coord, num_rows, num_cols, acc, total):
        ops = self.named(operands)
        if cutlass.const_expr(self.mapped):
            gemm.apply_mapped_steps(
                self.steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total
            )
        else:
            gemm.apply_steps(self.steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total)

    def __repr__(self) -> str:
        return f"OutputOps({', '.join(map(repr, self.steps))})"


@lru_cache(maxsize=None)
def linear_output_ops(bias: bool = False, residual: bool = False) -> OutputOps:
    """``out = total * col_inv (+ bias) (+ residual)``.

    Operands ``(col_inv, [bias], [residual], out)`` (:func:`linear_operands`).
    """
    steps = (
        (ColumnScale(),)
        + ((Bias(),) if bias else ())
        + ((AddInput("residual"),) if residual else ())
        + (Store(),)
    )
    return OutputOps(*steps)


def linear_operands(col_inv, bias, residual, out) -> tuple:
    """The operands of ``linear_output_ops(bias is not None, residual is not None)``, in order."""
    if bias is None:
        return (col_inv, out) if residual is None else (col_inv, residual, out)
    return (col_inv, bias, out) if residual is None else (col_inv, bias, residual, out)


@lru_cache(maxsize=None)
def scatter_output_ops(bias: bool, residuals: int) -> OutputOps:
    """``out[rows[m]] = total[m] * col_inv (+ bias) + residual0[rows[m]] + ...``.

    ``residuals`` row-mapped inputs, all through the output's row map.
    Operands ``(col_inv, [bias], rows, residual0, ..., out)``
    (:func:`scatter_operands`).
    """
    steps = (
        (ColumnScale(),)
        + ((Bias(),) if bias else ())
        + tuple(AddInput(f"residual{k}", rows="rows") for k in range(residuals))
        + (Store(rows="rows"),)
    )
    return OutputOps(*steps)


def scatter_operands(col_inv, bias, rows, residuals, out) -> tuple:
    """The operands of ``scatter_output_ops(bias is not None, len(residuals))``, in order."""
    lead = (col_inv,) if bias is None else (col_inv, bias)
    return (*lead, rows, *residuals, out)


#: The plain GEMM, ``out = total * col_inv``.
LINEAR = linear_output_ops()
