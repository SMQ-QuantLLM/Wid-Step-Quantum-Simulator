"""Top amplitudes in a Clifford frame with arbitrary interleaved local gates.

Write the running state as C sum_u a[u] |D u>, with C the Clifford gates
encountered so far. Conjugate each other gate's Pauli terms into this frame.
Only independent X masks enlarge D. The scratch space is exponential in
their rank, which can reach the full wire count. Plan it before allocation.
"""

from functools import lru_cache
from itertools import chain, islice

import numpy as np

from ._clifford import _affine_frame
from ._clifford import _mul
from .wid_interference import _block_leaders
from .wid_jump import _bits_for_words, _gather, _matrix, _mix_rows, _positions, _scatter
from .wid_precision import SCALE_BITS, uniform_scale, wide


@lru_cache(maxsize=256)
def _paulis(name, params, arity):
    """Expand U as sum c[x,z] X^x Z^z, combining Gaussian integers first."""
    columns, a, b = _matrix(name, params, arity)
    terms = {}
    for src, column in enumerate(columns):
        for dst, real, imag in column:
            for z in range(len(columns)):
                key = src ^ dst, z
                sign = 1 - 2 * ((src & z).bit_count() & 1)
                x, y = terms.get(key, (0, 0))
                terms[key] = x + sign * real, y + sign * imag
    b *= len(columns)
    return tuple((x, z, complex(re*a/b, im*a/b))
                 for (x, z), (re, im) in terms.items() if re or im)


def _program(n, operations, apply):
    """Stream Clifford updates and send C† U C to the coefficient register."""
    xs = [(1 << j, 0, 0) for j in range(n)]
    zs = [(0, 1 << j, 0) for j in range(n)]
    for gate, wires, params in operations:
        a = wires[0]
        if gate in ("ID", "I"):
            continue
        if gate == "SWAP":
            b = wires[1]
            xs[a], xs[b] = xs[b], xs[a]
            zs[a], zs[b] = zs[b], zs[a]
            yield "CX", a, b
            yield "CX", b, a
            yield "CX", a, b
        elif gate == "X":
            x, z, p = zs[a]
            zs[a] = x, z, (p+2) % 4
            yield "H", a, 0
            yield "S", a, 2
            yield "H", a, 0
        elif gate == "H":
            xs[a], zs[a] = zs[a], xs[a]
            yield "H", a, 0
        elif gate in ("S", "SDG", "Z"):
            k = {"S": 1, "SDG": -1, "Z": 2}[gate]
            x, z, p = _mul(xs[a], zs[a]) if k & 1 else xs[a]
            xs[a] = x, z, (p-k) % 4
            yield "S", a, k
        elif gate in ("CX", "CZ"):
            b = wires[1]
            if gate == "CX":
                xs[a] = _mul(xs[a], xs[b])
                zs[b] = _mul(zs[b], zs[a])
            else:
                xs[a] = _mul(xs[a], zs[b])
                xs[b] = _mul(xs[b], zs[a])
            yield gate, a, b
        else:
            terms = []
            for flips, signs, c in _paulis(gate, tuple(params), len(wires)):
                pauli = 0, 0, 0
                for mask, axes in ((flips, xs), (signs, zs)):
                    for j in _positions(mask):
                        pauli = _mul(pauli, axes[wires[-1-j]])
                x, z, p = pauli
                terms.append((x, z, c * 1j**p))
            apply(terms)


def _reduce(mask, pivots):
    code = 0
    while mask:
        row = pivots.get(mask.bit_length() - 1)
        if row is None:
            break
        mask ^= row[0]
        code ^= row[1]
    return mask, code


def _parities(mask, rows):
    return sum(((row & mask).bit_count() & 1) << j for j, row in enumerate(rows))


def _controls(n, basis):
    # Attach a symbolic copy of the input label. Each free label u now
    # accompanies C|D u>, so all columns share one affine phase calculation.
    for j, mask in enumerate(basis):
        yield "H", n+j, 0
        for wire in _positions(mask):
            yield "CX", n+j, wire


def _evolve(n, operations, basis, pivots):
    rank = len(basis)
    # A Pauli acts as a signed permutation. Split its sign into two small
    # tables to avoid a separate index or complex matrix per coefficient.
    low = rank // 2
    cols = 1 << low
    rows = 1 << (rank-low)
    index = np.arange(rows)
    parity = np.array([1 - 2*(i.bit_count() & 1) for i in range(rows)])
    state = np.zeros((rows, cols), complex)
    state[0, 0] = 1.

    def apply(terms):
        nonlocal state
        result = np.zeros_like(state)
        for x, z, weight in terms:
            residual, shift = _reduce(x, pivots)
            if residual:
                raise ValueError("Wid gate stream changed between frame passes")
            mask = _parities(z, basis)
            view = result.reshape((2,)*rank)
            if shift:
                view = np.flip(
                    view, axis=tuple(rank-1-j for j in _positions(shift)))
            hi = parity[index & (mask >> low)]
            lo = parity[index[:cols] & mask]
            term = state * (hi[:, None] * weight)
            term *= lo
            view[...] += term.reshape(view.shape)
            del term
        state = result

    gates = chain(_controls(n, basis), _program(n, operations, apply))
    signs, phase, free = _affine_frame(n+rank, gates)
    return state.ravel(), signs[:n], phase, free & ((2 << n)-1)


def _classes(n, rank, signs):
    """Split input labels into same-support directions and distinct cosets."""
    pivots, kernel, offsets = {}, [], []
    for j in range(rank):
        column = _parities(2 << (n+j), signs)
        rest, used = _reduce(column, pivots)
        unit = 1 << j
        if rest:
            pivots[rest.bit_length()-1] = rest, used ^ unit
            offsets.append(unit)
        else:
            kernel.append(used ^ unit)
    return kernel, offsets


def _spectrum(n, state, phase, kernel, offsets):
    """Include the input quadratic phase, then interfere within each coset."""
    order = np.empty(len(state), np.uint32)
    order[0] = 0
    for j, label in enumerate(kernel + offsets):
        size = 1 << j
        order[size:2*size] = order[:size] ^ label
        # Apply i^Q(u) before reindexing, once per linear or quadratic term.
        bit = 2 << (n+j)
        power = int(bool(phase.low & bit)) + 2*bool(phase.high & bit)
        right = state.reshape(-1, 2, size)[:, 1]
        if power:
            right *= 1j**power
        for i in _positions((phase.edges[n+j+1] >> (n+1)) & (size-1)):
            right.reshape(len(right), -1, 2, 1 << i)[:, :, 1] *= -1
    values = state[order]
    for j in range(len(kernel)):
        pair = values.reshape(-1, 2, 1 << j)
        left, right = pair[:, 0], pair[:, 1]
        saved = left.copy()
        left += right
        right[:] = saved - right
    values *= 2.**(-len(kernel)/2)
    return values


def _equations(n, kernel, phase, free):
    # For a fixed physical output, cross terms 2*u*s select one Walsh bin.
    pivots = {}
    for j, mask in enumerate(kernel):
        parity = 0
        for i in _positions(mask):
            parity ^= phase.edges[n+1+i] & free
        row, used = _reduce(parity, pivots)
        if not row:
            raise ArithmeticError("Dependent characters in Wid frame")
        pivots[row.bit_length()-1] = row, used ^ (1 << j)
    return sorted(pivots.items()), free ^ sum(1 << j for j in pivots)


def _readout(n, rank, state, signs, phase, free, limit):
    kernel, offsets = _classes(n, rank, signs)
    values = _spectrum(n, state, phase, kernel, offsets)
    bins, amps = _top(values, limit)
    rows, unused = _equations(n, kernel, phase, free)
    ties = unused.bit_count()
    count = min(limit, len(bins) << ties)
    bits = np.empty((count, n), np.uint8)
    extended = ties >= 2*SCALE_BITS
    scale = uniform_scale(ties) if extended else 2.**(-ties/2)
    result = np.empty(count, object if extended else complex)
    base = phase.phase / abs(phase.phase)
    positions = tuple(_positions(unused))[:(limit-1).bit_length()]
    out = 0
    for code, amp in zip(bins, amps):
        u = 0
        for j in _positions(code >> len(kernel)):
            u ^= offsets[j]
        label = u << (n+1)
        for choice in range(min(count-out, 1 << ties)):
            s = _scatter(choice >> 1, positions) ^ (unused if choice & 1 else 0)
            for pivot, (row, rhs) in rows:
                s |= (((row & s).bit_count() + (rhs & code).bit_count()) & 1) << pivot
            bits[out] = [(row & (1 | label | s)).bit_count() & 1 for row in signs]
            # Q(u) is already in the spectrum. Keep Q(s) and 2*u*s here.
            power = (phase.low & s).bit_count() + 2*(phase.high & s).bit_count()
            power += sum((phase.edges[j] & s).bit_count() +
                         2*(phase.edges[j] & label).bit_count() for j in _positions(s))
            value = base * 1j**(power % 4) * amp
            result[out] = (wide.mpc(value) if extended else value) * scale
            out += 1
        if out == count:
            break
    return bits, result


def _top(values, limit):
    blocks = ((i, values[i:i+65536]) for i in range(0, len(values), 65536))
    return _block_leaders(blocks, limit)


def stream_state(n, operations, progress=None):
    """Evolve a preflighted vector using only short runs of input gates."""
    values = np.zeros(1 << n, complex)
    values[0] = 1
    table = values.reshape((1,) + (2,)*n)
    seen = 0
    while batch := list(islice(operations, 64)):
        _mix_rows(table, batch, n)
        seen += len(batch)
        if progress:
            progress("gates", seen, 0, seen, 0)
    return values


def stream_sparse(n, operations, budget, progress):
    """Advance occupied basis words only. Limit live storage, never gate count."""
    state = {0: 1.+0j}
    # Allow for both maps, large word integers and the eventual bit matrix.
    capacity = budget // (512 + 2*n)
    for i, (name, wires, params) in enumerate(operations):
        if progress and i % 256 == 0:
            progress("gates", i, 0, i, 0)
        columns, a, b = _matrix(name, params, len(wires))
        positions = tuple(n-1-q for q in reversed(wires))
        mask = sum(1 << p for p in positions)
        routes = [[(_scatter(dst, positions), complex(x*a/b, y*a/b))
                   for dst, x, y in col] for col in columns]
        merged = {}
        for word, amp in state.items():
            for target, factor in routes[_gather(word, positions)]:
                key = (word & ~mask) | target
                merged[key] = merged.get(key, 0j) + factor * amp
            if len(merged) > capacity:
                return None
        state = {key: value for key, value in merged.items() if value}
    return state


def _full_rank(n, operations, limit):
    """At r=n use the identity frame and one dense vector instead of three."""
    values = stream_state(n, operations)
    words, amps = _top(values, limit)
    return _bits_for_words(words, n), amps


def frame_leaders(n, operations, limit, window, *, allow_dense=True):
    """Preflight the independent flips without storing gates or expanding paths."""
    from .wid_jump import _WORKING_TERMS
    from .wid_leaders import _finish

    available = window - (n+32) * (1024 + (n+32))
    if available < 64:
        return None
    # State, accumulator, one complex scratch vector and indexing. Each half-label
    # table also has to fit the existing sparse working set.
    capacity = min((available // 56).bit_length()-1, 2*(_WORKING_TERMS.bit_length()-1))
    basis, pivots = [], {}
    end = rank = 0

    def scan():
        # A terminal permutation or phase acts on the selected words only.
        # Expanding it into Pauli terms would create spurious near-zero
        # coefficients from cancellation, and can inflate the planned rank.
        nonlocal end, rank
        for i, (name, wires, params) in enumerate(operations(), 1):
            yield name, wires, params
            columns, _, _ = _matrix(name, params, len(wires))
            if any(len(column) > 1 for column in columns):
                end, rank = i, len(basis)
                if rank > capacity:
                    break

    def plan(terms):
        for x, _, _ in terms:
            if len(basis) > capacity:
                return
            mask, _ = _reduce(x, pivots)
            if mask:
                pivots[mask.bit_length()-1] = mask, 1 << len(basis)
                basis.append(mask)

    for _ in _program(n, scan(), plan):
        pass
    if rank > capacity or (rank == n and not allow_dense):
        return None
    stream = iter(operations())
    prefix = islice(stream, end)
    if rank == n:
        leaders = _full_rank(n, prefix, limit)
    else:
        basis = basis[:rank]
        pivots = {mask.bit_length()-1: (mask, 1 << j) for j, mask in enumerate(basis)}
        leaders = _readout(n, rank, *_evolve(n, prefix, basis, pivots), limit)
    return _finish(*leaders, stream)
