"""Resolve endpoint slots from the binary path integral.

psi(w) = sum_p (product_t A_t(p,w)) exp(i phi(p,w)).

The affine frame collects the gate constraints and quadratic phases.
Paths ending at the same flip mask d add coherently. A Walsh character
selects their signs for w. Words outside the affine image have zero weight.
"""

from itertools import chain
from math import pi

import numpy as np

from ._clifford import _affine_frame
from .wid_frame import _classes, _controls, _equations, _parities, _program, _reduce
from .wid_jump import _check, _positions, _scatter
from .wid_stream import CoefficientField, _orbit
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


def _coefficients(n, operations, budget, on_stream, *, selected=False, ranking=None):
    """Compile the frame, gate weights and output constraints."""
    basis, pivots = [], {}
    factors = []
    max_orbit = 1
    phase = [0]

    def factor(terms):
        nonlocal max_orbit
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
        if ranking is None:
            max_orbit = max(max_orbit, len(_orbit(shift for shift, _, _ in routes)))
        factors.append((old, len(basis), routes))

    frame = list(_program(n, _frame_gates(operations, phase), factor))
    rank = len(basis)
    signs, quadratic, free = _affine_frame(n+rank, chain(_controls(n, basis), frame))
    quadratic.phase *= np.exp((phase[0] % 8) * (1j*pi/4))
    signs = signs[:n]
    free &= (2 << n)-1
    kernel, offsets = _classes(n, rank, signs)
    equations, unused = _equations(n, kernel, quadratic, free)
    # The highest bit of each column is unique. Invert only the few
    # addresses actually used for labels, without an array of 2**rank keys.
    columns = {mask.bit_length()-1: (mask, 1 << j)
               for j, mask in enumerate(kernel + offsets)}
    if ranking is None:
        field = CoefficientField(rank, budget, max_orbit, factors, n, quadratic, kernel,
                                 on_stream, selected=selected)
    else:
        limit, endpoint = ranking
        from .wid_radix import column_rows

        column = _first_column(n, rank, factors, quadratic, kernel, budget)
        rows = column_rows(column, kernel[-1] if kernel else 0, limit, budget, endpoint, on_stream)
        field = _RankedBins(rank, rows, len(kernel))
    return field, signs, quadratic, equations, unused, offsets, len(kernel), columns


def _first_column(n, rank, factors, phase, kernel, budget):
    """Apply signed permutations directly to the occupied input column."""
    from .wid_stream import _accumulate, _local_walsh, _phase_block

    # The input, output and one weighted term coexist. The signed permutation
    # is an array view, so no square operator or array of indices is needed.
    _check(3 * np.dtype(complex).itemsize << rank, budget)
    column = np.ones(1, complex)
    for old, new, routes in factors:
        result = np.zeros(1 << new, complex)
        for shift, mask, weight in routes:
            # Newly introduced coordinates are zero on the input side.
            start = shift & -(1 << old)
            _accumulate(result[start:start+len(column)], column, 0, shift, mask, weight)
        column = result

    # Phase factors and changes of basis act on the whole column in place.
    # Leave the last pair of interfering coefficients for the packed inverse.
    _phase_block(column, 0, n, phase, rank)
    _local_walsh(column, kernel[:-1])
    return column


class _RankedBins:
    """Only unconstrained output families can use the global k bins."""

    def __init__(self, rank, rows, shared):
        self.count = 1 << rank
        scale = uniform_scale(shared) if shared >= 2*SCALE_BITS else 2.**(-shared/2)
        self.rows = [(int(label, 2), value*scale) for label, value in rows]


def frame_ranking(n, operations, limit, budget, endpoint, on_stream=None):
    fields = _coefficients(n, operations, budget, on_stream, ranking=(limit, endpoint))
    return _read_rows(n, None, limit, None, *fields)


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
    """Rank the populated Walsh bins that meet the output constraints."""
    from heapq import nsmallest

    mask = values.count-1
    if isinstance(values, _RankedBins):
        # Recover the physical labels only for the retained coefficients.
        addresses = {}
        for j, (_, v) in enumerate(bins):
            rest, code = _reduce(v & mask, addresses)
            if rest:
                addresses[rest.bit_length()-1] = rest, code ^ (1 << j)
        result = []
        for idx, value in values.rows:
            rest, code = _reduce(idx ^ (base[1] & mask), addresses)
            if rest:
                raise ArithmeticError("A ranked bin has no output label")
            result.append((-abs(value), *_combine(base, bins, code), value))
        return result
    width = values.block
    # Invert the high coordinates so absent blocks cost no work. All
    # populated blocks share the same set of allowed relative offsets.
    pivots = {}
    for row in bins:
        while row[1] & mask:
            pivot = (row[1] & mask).bit_length()-1
            if pivot not in pivots:
                pivots[pivot] = row
                break
            row = _add(row, pivots[pivot])
    low, high = [], []
    for bit, row in sorted(pivots.items()):
        (low if 1 << bit < width else high).append(row)
    keys = None
    if ((1 << len(low)) != width or
            any((v & mask) != 1 << j for j, (_, v) in enumerate(low))):
        keys = np.empty(1 << len(low), np.intp)
        keys[0] = 0
        for j, (_, v) in enumerate(low):
            size = 1 << j
            keys[size:2*size] = keys[:size] ^ (v & mask)

    addresses = {(v & mask).bit_length()-1: (v & mask & -width, 1 << i)
                 for i, (_, v) in enumerate(high)}

    def candidates():
        total = len(values.blocks)
        values.report("Ranking probabilities", 0, total)
        for i, (start, block) in enumerate(values.blocks.items(), 1):
            rest, upper = _reduce(start ^ (base[1] & mask & -width), addresses)
            if rest:
                continue
            first = _combine(base, high, upper)
            shift = first[1] & (width-1)
            if keys is not None:
                block = block[keys ^ shift]
            magnitude = np.abs(block)
            keep = min(limit, len(magnitude))
            cutoff = np.partition(magnitude, -keep)[-keep]
            for j in np.flatnonzero(magnitude >= cutoff if cutoff else magnitude > 0):
                code = int(j) if keys is not None else int(j) ^ shift
                yield -magnitude[j], *_combine(first, low, code), complex(block[j])
            values.report("Ranking probabilities", i, total)

    return nsmallest(limit, candidates())


def spectrum_rows(n, operations, words, limit, budget, suffix=None, *, on_stream=None):
    """Resolve requested words, a fixed sector, or the global probability leaders."""
    fields = _coefficients(n, operations, budget, on_stream, selected=words is not None)
    return _read_rows(n, words, limit, suffix, *fields)


def _read_rows(n, words, limit, suffix, values, signs, phase, equations, unused,
               offsets, shared, columns):
    rank = values.count.bit_length()-1
    bin_mask = values.count-1
    free = tuple(_positions(unused))
    scale = uniform_scale(len(free)) if len(free) >= 2*SCALE_BITS else 2.**(-len(free)/2)
    anchor = phase.phase / abs(phase.phase)

    def coordinates(v):
        _, code = _reduce(v & bin_mask, columns)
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

    def amplitude(v, coefficient):
        s, label = coordinates(v)
        power = (phase.low & s).bit_count() + 2*(phase.high & s).bit_count()
        power += sum((phase.edges[j] & s).bit_count() +
                     2*(phase.edges[j] & label).bit_count() for j in _positions(s))
        z = coefficient * anchor * 1j**(power % 4)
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
        values.report("Selected words", 0, len(words))
        for i, bits in enumerate(words, 1):
            rest, v = _reduce(int(bits, 2) ^ origin, pivots)
            result.append((bits, 0j if rest else amplitude(v, values[v & bin_mask])))
            values.report("Selected words", i, len(words))
        return result

    base = origin, 0
    if suffix:
        shift = n-len(suffix)
        restricted = _restrict(base, directions, ((1 << len(suffix))-1) << shift,
                               int(suffix[::-1], 2) << shift)
        if restricted is None:
            return []
        base, directions = restricted
    base, bins, tied = _families(base, directions, bin_mask)
    winners = []
    for mass, label, v, coefficient in _best_bins(values, base, bins, limit):
        first = label, v
        for j in range(min(limit, 1 << len(tied))):
            label, v = _combine(first, tied, j)
            winners.append((mass, label, v, coefficient))
    winners.sort(key=lambda row: row[:2])
    result = []
    for _, label, v, coefficient in winners[:limit]:
        bits = format(label, f"0{n}b")
        result.append((bits[::-1] if suffix is not None else bits, amplitude(v, coefficient)))
    return result
