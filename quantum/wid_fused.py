"""Precompose local operators for a band-five readout with a bounded register."""

from heapq import nsmallest
from math import gcd

import numpy as np

from .wid_jump import _check, _local_unitary, _matrix, _scatter, mpz


def _operators(gates):
    """Absorb all pending single-wire rotations into the next joint operator."""
    pending = {}
    identity = np.eye(2, dtype=complex)
    for name, wires, params in gates:
        size = 1 << len(wires)
        if name in ("CCX", "CSWAP"):
            columns, _, _ = _matrix(name, params, len(wires))
            matrix = np.eye(size, dtype=complex)[:, [col[0][0] for col in columns]]
        else:
            matrix = _local_unitary(name, params, size)
        if len(wires) == 1:
            q, = wires
            pending[q] = matrix @ pending[q] if q in pending else matrix
            continue
        if any(q in pending for q in wires):
            local = pending.pop(wires[0], identity)
            for q in wires[1:]:
                local = np.kron(local, pending.pop(q, identity))
            matrix = matrix @ local
        yield wires, matrix
    for q, matrix in pending.items():
        yield (q,), matrix


def _inputs(n, gates, wires, report):
    """Compute the input column of the fused prefix in the final wire order."""
    shape = (2,)*n
    column = np.zeros(shape, complex)
    column.flat[0] = 1
    operators = list(_operators(gates))
    report("Fused operators", 0, len(operators))
    for i, (axes, matrix) in enumerate(operators, 1):
        # Apply the fused operator to the entire column at once.
        front = range(len(axes))
        rows = np.moveaxis(column, axes, front).reshape(len(matrix), -1)
        column = np.moveaxis((matrix @ rows).reshape(shape), front, axes)
        del rows
        report("Fused operators", i, len(operators))
    return np.moveaxis(column, wires, range(n-len(wires), n)).reshape(-1, 1 << len(wires))


# Every finite binary64 input is an integer multiple of 2**-1074.
_UNIT = 1 << 1074


def _integer(value):
    num, den = float(value).as_integer_ratio()
    return num * (_UNIT // den)


def _groups(n, wires, inputs, weights, limit):
    """Discard a group only when its entire squared norm cannot reach rank k."""
    positions = tuple(n-1-q for q in reversed(wires))
    rest = tuple(q for q in range(n) if q not in positions)
    labels = [_scatter(dst, positions) for dst in range(len(weights))]
    # Cauchy-Schwarz bounds every output by ||row||² ||input||². Round
    # each positive operation outward so close scores and ties survive.
    norm = np.zeros(len(inputs))
    for col in inputs.T:
        for part in (col.real, col.imag):
            norm = np.nextafter(norm + np.nextafter(part*part, np.inf), np.inf)
    row_norm = max(sum(x*x+y*y for x, y in row) for row in weights)

    def scores(indices):
        for idx in indices:
            base = _scatter(int(idx), rest)
            vec = [(_integer(z.real), _integer(z.imag)) for z in inputs[idx]]
            for dst, row in enumerate(weights):
                re = im = 0
                for (x, y), (r, j) in zip(row, vec):
                    re += x*r-y*j
                    im += x*j+y*r
                yield -(re*re+im*im), base | labels[dst], int(idx), dst

    # The kth score of any subset is a lower bound on the global kth score.
    count = min(len(norm), limit)
    seed = np.argpartition(norm, -count)[-count:]
    cutoff = -nsmallest(limit, scores(seed))[-1][0]
    floor = np.nextafter(cutoff / (row_norm * _UNIT**2), 0.)
    keep = np.flatnonzero(norm >= floor)
    if len(keep) > limit:
        # Bound the packed register even for a completely flat distribution.
        keep = sorted({idx for _, _, idx, _ in nsmallest(limit, scores(keep))})
    return [(_scatter(int(i), rest), inputs[i]) for i in keep], labels


def fused_operands(n, gates, limit, budget, clock_bits, report):
    """Pack all final rows and the surviving disjoint input groups once."""
    # A complex column, its reordered copy and batched multiplication scratch.
    _check(64 << n, budget)
    name, wires, params = gates[-1]
    m = 1 << len(wires)
    columns, num, den = _matrix(name, params, len(wires))
    weights = [[(0, 0)]*m for _ in range(m)]
    for src, col in enumerate(columns):
        for dst, x, y in col:
            weights[dst][src] = x, y

    inputs = _inputs(n, gates[:-1], wires, report)
    report("Bounding probabilities", 0, 1)
    groups, labels = _groups(n, wires, inputs, weights, limit)
    vectors = [[(_integer(z.real), _integer(z.imag)) for z in row] for _, row in groups]
    bases = [base for base, _ in groups]
    del inputs, groups
    report("Bounding probabilities", 1, 1)
    return pack_rows(weights, vectors, labels, bases, num, den, budget, clock_bits)


def pack_rows(weights, vectors, labels, bases, num, den, budget, clock_bits):
    """Pack the complete matrix and inputs into one register."""
    m = len(weights)
    common = gcd(_UNIT, *(x for row in vectors for pair in row for x in pair))
    vectors = [[(x//common, y//common) for x, y in row] for row in vectors]
    den *= _UNIT // common

    # A row and a reversed input group produce a block of 2m-1 digits.
    # Its center is their dot product. Each (group, destination) has its
    # own block, so no off-center term can enter another output.
    def bits(rows):
        return max(abs(x).bit_length() for row in rows for pair in row for x in pair)

    stride = bits(weights) + bits(vectors) + (2*m).bit_length() + 2
    block = (2*m-1)*stride
    lane = len(bases)*m*block
    band = clock_bits + 4*lane + 4
    _check(8*((6*band+7)//8), budget)

    def pack(rows, spacing):
        acc = mpz(0)
        for index, row in enumerate(rows):
            for j, (x, y) in enumerate(row):
                shift = index*spacing + j*stride
                acc += (mpz(x) << shift) + (mpz(y) << (shift+lane))
        return acc

    a = pack(weights, block)
    v = pack(map(reversed, vectors), m*block)
    fields = [(base | label, (i*m+dst)*block+(m-1)*stride)
              for i, base in enumerate(bases) for dst, label in enumerate(labels)]
    return a, v, band, stride, lane, num, den, fields
