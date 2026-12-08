# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared, input-independent lane mapping for SM90 post-reduction adjoints."""

from nvalchemi_models.models.uma._kernels.common.post_reduce_forward import _DEGREE_SPECS

CH = 128
NBLK = 111
NW = 35

# (degree, output_start, wigner_start, aggregate_start, source_rows, q groups, bias q)

_SPECS = tuple(
    (
        d.degree,
        d.output_start,
        d.wigner_start,
        d.aggregate_start,
        d.source_rows,
        d.q_source_indices,
        d.bias_q_column,
    )
    for d in _DEGREE_SPECS
)


def _entries():
    """Wigner entry -> source rows, aggregate block per path, bias (grad_node row, degree)."""
    out = {}
    for degree, os_, ws, ag, src_rows, groups, bq in _SPECS:
        n = 2 * degree + 1
        start = 0
        for q, idxs in enumerate(groups):
            for o in range(n):
                out[ws + o * n + q] = dict(
                    srows=tuple(src_rows[si] for si in idxs),
                    blocks=tuple(ag + (start + p) * n + o for p in range(len(idxs))),
                    bias=(os_ + o, degree) if q == bq else None,
                    d=degree,
                    q=q,
                    o=o,
                )
            start += len(idxs)
    return out


_ENT = _entries()
if not (sorted(_ENT) == list(range(NW))):
    raise RuntimeError("invalid post-reduction lane mapping")
if not (sorted(b for v in _ENT.values() for b in v["blocks"]) == list(range(NBLK))):
    raise RuntimeError("invalid post-reduction lane mapping")


def _e(d, q, o):
    return next(k for k, v in _ENT.items() if (v["d"], v["q"], v["o"]) == (d, q, o))


# Class slot orders: groups of four first, then the pair / single tail.
_CLASSES = (
    [_e(2, 2, o) for o in range(4)] + [_e(1, 1, o) for o in range(3)] + [_e(2, 2, 4), _e(0, 0, 0)],
    [_e(2, 1, o) for o in range(4)]
    + [_e(2, 3, o) for o in range(4)]
    + [_e(1, 0, o) for o in range(3)]
    + [_e(2, 1, 4)]
    + [_e(1, 2, o) for o in range(3)]
    + [_e(2, 3, 4)],
    [_e(2, 0, o) for o in range(4)] + [_e(2, 4, o) for o in range(4)] + [_e(2, 0, 4), _e(2, 4, 4)],
)
for _cl in _CLASSES:
    if not (len({_ENT[e]["srows"] for e in _cl}) == 1):
        raise RuntimeError("invalid post-reduction lane mapping")
if not (sorted(sum(_CLASSES, [])) == list(range(NW))):
    raise RuntimeError("invalid post-reduction lane mapping")
if not (all(_ENT[e]["bias"] is not None for e in _CLASSES[0])):
    raise RuntimeError("invalid post-reduction lane mapping")
if not (all(_ENT[e]["bias"] is None for e in _CLASSES[1] + _CLASSES[2])):
    raise RuntimeError("invalid post-reduction lane mapping")
_SLOT_ENTRY = sum(_CLASSES, [])
_CLASS_OF_SLOT = [c for c, cl in enumerate(_CLASSES) for _ in cl]
_CLASS_BASE = (0, len(_CLASSES[0]), len(_CLASSES[0]) + len(_CLASSES[1]))
_CLASS_SROWS = tuple(_ENT[cl[0]]["srows"] for cl in _CLASSES)
NBIAS = len(_CLASSES[0])
# Flat aggregate-register index of (slot, path).
_FLAT = []
for _j in range(NW):
    _FLAT.extend((_j, p) for p in range(len(_CLASS_SROWS[_CLASS_OF_SLOT[_j]])))
if not (len(_FLAT) == NBLK):
    raise RuntimeError("invalid post-reduction lane mapping")
_FIDX = {jp: f for f, jp in enumerate(_FLAT)}


def _perm(x, j):
    c = _CLASS_OF_SLOT[j]
    base, m = _CLASS_BASE[c], len(_CLASSES[c])
    i = j - base
    full = 8 * (m // 8)
    if i < full:
        i ^= x
    else:
        tail = m - full
        if tail >= 4 and i < full + 4:
            i = full + ((i - full) ^ (x & 3))
        elif tail % 4 >= 2 and i < full + (tail // 4) * 4 + 2:
            tbase = full + (tail // 4) * 4
            i = tbase + ((i - tbase) ^ (x & 1))
    return base + i


def _slot_entry(x, j):
    return _SLOT_ENTRY[_perm(x, j)]


def _lane_variant(lane):
    return ((lane >> 4) & 1) | (((lane >> 3) & 1) << 1) | (((lane >> 2) & 1) << 2)


def _levels():
    levels, cur = [], list(range(NW))
    for lev, off in enumerate((16, 8, 4, 2, 1)):
        ops = []
        used = set()
        if lev < 3:
            block = 2 << lev
            for c, cl in enumerate(_CLASSES):
                base, m = _CLASS_BASE[c], len(cl)
                for g in range(0, (m // block) * block, block):
                    a, b = base + g, base + g + block // 2
                    if not (a in cur and b in cur):
                        raise RuntimeError("invalid post-reduction lane mapping")
                    ops.append(("free", a, b))
                    used.update((a, b))
        left = [j for j in cur if j not in used]
        half = (len(left) + 1) // 2
        for k in range(half):
            if k + half < len(left):
                ops.append(("fsel", left[k], left[k + half]))
            else:
                ops.append(("pad", left[k]))
        levels.append((off, ops))
        cur = [op[1] for op in ops]
    return levels, cur


_LEVELS, _FINAL = _levels()
if not (len(_FINAL) == 2):
    raise RuntimeError("invalid post-reduction lane mapping")


def _simulate():
    """Entry -> sRed slot (2 * lane + k) holding its full 32-lane sum."""
    lanes = {
        lane: {j: (_slot_entry(_lane_variant(lane), j), frozenset([lane])) for j in range(NW)}
        for lane in range(32)
    }
    for off, ops in _LEVELS:
        new = {lane: {} for lane in range(32)}
        for lane in range(32):
            me, pa, upper = lanes[lane], lanes[lane ^ off], (lane & off) != 0
            for op in ops:
                k1 = op[1]
                if op[0] == "free":
                    a, b = me[k1], pa[op[2]]
                elif op[0] == "fsel":
                    a, b = (me[op[2]], pa[op[2]]) if upper else (me[k1], pa[k1])
                else:
                    if upper:
                        new[lane][k1] = None
                        continue
                    a, b = me[k1], pa[k1]
                ok = a is not None and b is not None and a[0] == b[0] and not (a[1] & b[1])
                new[lane][k1] = (a[0], a[1] | b[1]) if ok else None
        lanes = new
    loc = {}
    for lane in range(32):
        for k, j in enumerate(_FINAL):
            v = lanes[lane][j]
            if v is not None and len(v[1]) == 32 and v[0] not in loc:
                loc[v[0]] = 2 * lane + k
    return loc


_FINAL_LOC = _simulate()
if not (sorted(_FINAL_LOC) == list(range(NW))):
    raise RuntimeError("invalid post-reduction lane mapping")
