"""Resolve endpoint slots from the circuit's Pauli coefficients.

In the moving Clifford frame, a term c X^x Z^z acts on the coefficient
at d by adding c (-1)^(z.d) times that coefficient at d XOR x. Only
linearly independent x masks introduce a new index bit. The final frame
maps a Walsh bin to an affine family of output words of equal magnitude.
"""

from functools import lru_cache
from itertools import chain
from math import pi

import numpy as np

from ._clifford import _affine_frame
from .wid_frame import _classes, _controls, _equations, _parities, _program, _reduce, _spectrum
from .wid_jump import _check, _positions, _scatter
from .wid_precision import SCALE_BITS, uniform_scale, wide


def _frame_gates(operations, phase):
    """Put exact quarter turns into the frame, retaining their global phase."""
    for name, wires, params in operations:
        if name in ("RX", "RY", "RZ", "P") and abs(params[0]) <= 2*pi:
            turns = round(params[0] / (pi/2))
            if turns * (pi/2) == params[0]:
                if name != "P":
                    phase[0] -= turns
                if name == "RY":
                    yield "SDG", wires, ()
                if name in ("RX", "RY"):
                    yield "H", wires, ()
                if turns % 4:
                    yield ("ID", "S", "Z", "SDG")[turns % 4], wires, ()
                if name in ("RX", "RY"):
                    yield "H", wires, ()
                if name == "RY":
                    yield "S", wires, ()
                continue
        yield name, wires, params


@lru_cache(maxsize=32)
def _signs(bits, mask):
    """Parity table for one half of a dependency index."""
    signs = np.ones(1 << bits, dtype=np.int8)
    for j in _positions(mask):
        signs.reshape(-1, 2, 1 << j)[:, 1] *= -1
    return signs


def _coefficients(n, operations, budget):
    """Multiply the signed XOR polynomials in the addressed interval."""
    basis, pivots = [], {}
    field = np.ones(1, complex)
    phase = [0]

    def factor(terms):
        nonlocal field
        old = len(basis)
        # Rows with the same flip and parity coincide on this subspace.
        # Combine those before extending the coefficient field.
        merged = {}
        for x, z, weight in terms:
            key = x, _parities(z, basis)
            merged[key] = merged.get(key, 0j) + weight
        routes = []
        for (x, parity), weight in merged.items():
            if not weight:
                continue
            rest, shift = _reduce(x, pivots)
            if rest:
                bit = 1 << len(basis)
                pivots[rest.bit_length()-1] = rest, bit
                basis.append(rest)
                shift |= bit
            routes.append((shift, parity, weight))
        if len(routes) == 1 and routes[0][:2] == (0, 0):
            field *= routes[0][2]
            return
        count = 1 << len(basis)
        # Current field, destination, one temporary and Walsh reindexing.
        _check(56*count, budget)
        result = np.zeros(count, complex)
        split = old // 2
        cols = 1 << split
        shape = (2,) * old
        for shift, mask, weight in routes:
            offset = shift & -len(field)
            dest = result[offset:offset+len(field)]
            flip = shift & (len(field)-1)
            if flip:
                axes = tuple(old-1-j for j in _positions(flip))
                dest = np.flip(dest.reshape(shape), axis=axes)
            if mask:
                hi = _signs(old-split, mask >> split)
                lo = _signs(split, mask & (cols-1))
                term = field.reshape(-1, cols) * (hi[:, None]*weight)
                if mask & (cols-1):
                    term *= lo
            else:
                term = field * weight
            dest += term.reshape(dest.shape)
            del term
        field = result

    frame = list(_program(n, _frame_gates(operations, phase), factor))
    rank = len(basis)
    signs, quadratic, free = _affine_frame(n+rank, chain(_controls(n, basis), frame))
    quadratic.phase *= np.exp((phase[0] % 8) * (1j*pi/4))
    signs = signs[:n]
    free &= (2 << n)-1
    kernel, offsets = _classes(n, rank, signs)
    spectrum = _spectrum(n, field, quadratic, kernel, offsets)
    rows, unused = _equations(n, kernel, quadratic, free)
    return spectrum, signs, quadratic, rows, unused, offsets, len(kernel)


def _add(a, b):
    return a[0] ^ b[0], a[1] ^ b[1]


def _restrict(base, directions, fixed, wanted):
    """Eliminate fixed output bits, preferentially using equal-mass directions."""
    for bit in _positions(fixed):
        mask = 1 << bit
        pivot = next((i for i in reversed(range(len(directions)))
                      if directions[i][0] & mask), None)
        if pivot is None:
            if (base[0] ^ wanted) & mask:
                return None
            continue
        delta = directions.pop(pivot)
        if (base[0] ^ wanted) & mask:
            base = _add(base, delta)
        directions = [_add(row, delta) if row[0] & mask else row for row in directions]
    return base, directions


def _families(base, directions, bin_mask):
    """Reduce equal-magnitude directions into ascending output-label order."""
    bins = [row for row in directions if row[1] & bin_mask]
    free = [row for row in directions if not row[1] & bin_mask]
    ordered = []
    while free:
        pivot = max(free)
        free.remove(pivot)
        bit = 1 << (pivot[0].bit_length()-1)
        if base[0] & bit:
            base = _add(base, pivot)
        for table in (bins, free, ordered):
            for j, row in enumerate(table):
                if row[0] & bit:
                    table[j] = _add(row, pivot)
        ordered.append(pivot)
    return base, bins, ordered[::-1]


def _combine(base, directions, code):
    for j in _positions(code):
        base = _add(base, directions[j])
    return base


def _best_bins(values, base, bins, limit):
    """Select spectral bins before expanding any free physical labels."""
    from heapq import nsmallest

    if 1 << len(bins) == len(values):
        magnitude = np.abs(values)
    else:
        mask = len(values)-1
        keys = np.empty(1 << len(bins), np.uint32)
        keys[0] = base[1] & mask
        for j, (_, direction) in enumerate(bins):
            size = 1 << j
            keys[size:2*size] = keys[:size] ^ (direction & mask)
        magnitude = np.abs(values[keys])
    keep = min(limit, len(magnitude))
    cutoff = np.partition(magnitude, -keep)[-keep]
    candidates = np.flatnonzero(magnitude >= cutoff if cutoff else magnitude > 0)
    return nsmallest(keep, map(int, candidates),
                     key=lambda i: (-magnitude[i], _combine(base, bins, i)[0]))


def spectrum_rows(n, operations, words, limit, budget, suffix=None):
    """Resolve requested labels or the strongest occupied output slots."""
    values, signs, phase, equations, unused, offsets, shared = _coefficients(n, operations, budget)
    rank = len(values).bit_length()-1
    bin_mask = len(values)-1
    free = tuple(_positions(unused))
    scale = uniform_scale(len(free)) if len(free) >= 2*SCALE_BITS else 2.**(-len(free)/2)
    anchor = phase.phase / abs(phase.phase)

    def coordinates(v):
        code = v & bin_mask
        label = 0
        for j in _positions(code >> shared):
            label ^= offsets[j]
        s = _scatter(v >> rank, free)
        for pivot, (row, rhs) in equations:
            s |= (((row & s).bit_count() + (rhs & code).bit_count()) & 1) << pivot
        return s, label << (n+1)

    def word(v):
        s, label = coordinates(v)
        bits = _parities(1 | s | label, signs)
        # Use numeric y order in the fixed sector, wire order otherwise.
        return bits if suffix is not None else int(format(bits, f"0{n}b")[::-1], 2)

    def amplitude(v):
        s, label = coordinates(v)
        power = (phase.low & s).bit_count() + 2*(phase.high & s).bit_count()
        power += sum((phase.edges[j] & s).bit_count() +
                     2*(phase.edges[j] & label).bit_count() for j in _positions(s))
        z = complex(values[v & bin_mask]) * anchor * 1j**(power % 4)
        return (wide.mpc(z) if len(free) >= 2*SCALE_BITS else z) * scale

    origin = word(0)
    directions = [(word(1 << i) ^ origin, 1 << i) for i in range(rank+len(free))]
    if words is not None:
        pivots = {}
        for label, v in directions:
            rest, used = _reduce(label, pivots)
            if rest:
                pivots[rest.bit_length()-1] = rest, used ^ v
        result = []
        for bits in words:
            rest, v = _reduce(int(bits, 2) ^ origin, pivots)
            result.append((bits, 0j if rest else amplitude(v)))
        return result

    base = origin, 0
    if suffix is not None:
        shift = n-len(suffix)
        restricted = _restrict(base, directions, ((1 << len(suffix))-1) << shift,
                               int(suffix[::-1], 2) << shift)
        if restricted is None:
            return []
        base, directions = restricted
    base, bins, tied = _families(base, directions, bin_mask)
    winners = []
    for i in _best_bins(values, base, bins, limit):
        first = _combine(base, bins, i)
        for j in range(min(limit, 1 << len(tied))):
            label, v = _combine(first, tied, j)
            winners.append((-abs(values[v & bin_mask]), label, v))
    winners.sort()
    result = []
    for _, label, v in winners[:limit]:
        bits = format(label, f"0{n}b")
        result.append((bits[::-1] if suffix is not None else bits, amplitude(v)))
    return result
