"""Bound output magnitudes by grouping identical unresolved wire values.

A Hadamard-prepared control read in the Hadamard basis contributes a
factor of 1/2 per alternative.  After its last use we can add the counts
of equal remaining configurations.  The triangle inequality bounds every
output with those remaining bits by count / 2**controls.  A slot reaches
the bound exactly when all its contributions have the same phase.
"""

from heapq import nsmallest
from math import tau

import numpy as np

from .wid_jump import WID_LEADERS, _check
from .wid_precision import ratio


# Exact integer turns for phase gates. Decline angles that do not round-trip.
_TURN = 1 << 48
_HALF = _TURN >> 1
_MASK = _TURN - 1
_PHASE = {"Z": _HALF, "S": _TURN//4, "SDG": -_TURN//4, "T": _TURN//8,
          "TDG": -_TURN//8, "CZ": _HALF}
_DIAGONAL = {*_PHASE, "P", "CP"}
_TARGETS = {"X": 1, "H": 1, "CX": 1, "CCX": 1, "CSWAP": 2}


def _angle(name, args):
    if name in _PHASE:
        return _PHASE[name]
    angle, = args
    if abs(angle) > tau:
        return None
    units = round(angle * (_TURN/tau))
    return units if units * (tau/_TURN) == angle else None


def _plan(n, gates):
    """Track wire permutations and the last use of each read-only control."""
    perm = list(range(n))
    changes = [[] for _ in range(n)]
    for i, (name, wires, args) in enumerate(gates):
        if name == "SWAP":
            a, b = wires
            perm[a], perm[b] = perm[b], perm[a]
            continue
        if name in _TARGETS:
            for q in wires[-_TARGETS[name]:]:
                changes[perm[q]].append(i)
        elif name not in _DIAGONAL and name not in ("I", "ID"):
            return None
    close = {}
    for q, times in enumerate(changes):
        if len(times) == 2 and all(gates[t][0] == "H" for t in times):
            close[q] = times[-1]
    if not close:
        return None
    return perm, close


def _merge(values, counts, phases, selected):
    """Forget a closed wire. Keep the multiplicity and the phase agreement."""
    columns = np.ascontiguousarray(np.stack(values, axis=1))
    keys = columns.view(np.dtype((np.void, columns.strides[0]))).reshape(-1)
    _, indices, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(indices) == len(counts):
        return values, counts, phases
    inverse = inverse.reshape(-1)
    total = np.zeros(len(indices), counts.dtype)
    np.add.at(total, inverse, counts)
    if selected:
        merged = np.zeros((len(indices), phases.shape[1]), complex)
        np.add.at(merged, inverse, phases)
    else:
        # A disagreement is permanent: all subsequent operations on the
        # merged terms see the same inputs. Never round a near tie up.
        merged = phases[indices].copy()
        different = np.zeros_like(merged, dtype=bool)
        np.logical_or.at(different, inverse,
                         phases != merged[inverse])
        merged[different] = -1
    return [v[indices] for v in values], total, merged


def _cis(turns):
    angle = np.asarray(turns) & _MASK
    roots = np.array([1., 1j, -1., -1j])
    return np.where(angle % (_TURN//4) == 0, roots[angle // (_TURN//4)],
                    np.exp((tau*1j/_TURN)*angle))


def bounded_rows(n, gates, words, limit, budget):
    """Return only proven leaders, or None if the bound cannot settle the ranks."""
    plan = _plan(n, gates)
    if plan is None:
        return None
    perm, close = plan
    selected = words is not None
    # Leave up to four output bits open in the same contraction. The
    # bound applies to all assignments, including every unopened bit.
    if selected:
        size = len(words)
        outputs = [None]*n
        for i, q in enumerate(perm):
            outputs[q] = np.array([int(w[i]) for w in words], np.int64)
    else:
        free = sorted(close, key=close.get, reverse=True)[:(WID_LEADERS-1).bit_length()]
        size = 1 << len(free)
        outputs = [np.zeros(size, np.int64) for _ in range(n)]
        for i, q in enumerate(free):
            outputs[q] = (np.arange(size, dtype=np.int64) >> i) & 1

    # Move output-dependent diagonal phases back to the corresponding
    # control. An unfixed wire must never inherit an output-dependent gate.
    angles = {q: outputs[q]*_HALF for q in close}
    global_phase = np.zeros(size, np.int64)
    last = {}
    order = list(range(n))
    for i, (name, wires, args) in enumerate(gates):
        if name == "SWAP":
            a, b = wires
            order[a], order[b] = order[b], order[a]
            continue
        qs = tuple(order[q] for q in wires)
        if any(i > close.get(q, i) for q in qs):
            if name in ("I", "ID"):
                continue
            if name not in _DIAGONAL or not all(q in close for q in qs):
                return None
            angle = _angle(name, args)
            if angle is None:
                return None
            before = [q for q in qs if i < close[q]]
            for q in qs:
                if i > close[q]:
                    angle = angle * outputs[q]
            if before:
                angles[before[0]] += angle
            else:
                global_phase += angle
            continue
        for q in qs:
            if q in close and i < close[q]:
                last[q] = i

    # Each live wire is either a bit or (|0> + exp(i*t)|1>)/sqrt(2).
    # A control splits only at a coupling that distinguishes its two bits.
    values = [np.zeros(1, np.int64) for _ in range(n)]
    equator = set()
    counts = np.ones(1, np.int64 if len(close) < 63 else object)
    phases = (_cis(global_phase) if selected else global_phase & _MASK)[None, :]
    order = list(range(n))

    def rotate(turns):
        if selected:
            phases[:] *= _cis(turns)
        else:
            phases[:] = np.where(phases < 0, -1, (phases + turns) & _MASK)

    def split(q):
        nonlocal counts, phases, values
        if q not in equator:
            return True
        if q not in close:
            return False
        length = len(counts)
        _check(2*length*(64*n + 96*size + 256), budget)
        equator.remove(q)
        values = [np.tile(v, 2) for v in values]
        counts = np.tile(counts, 2)
        phases = np.tile(phases, (2, 1))
        values[q][:length] = 0
        rotate(values[q][:, None])
        values[q][length:] = 1
        return True

    for i, (name, wires, args) in enumerate(gates):
        if name == "SWAP":
            a, b = wires
            order[a], order[b] = order[b], order[a]
            continue
        qs = tuple(order[q] for q in wires)
        if any(i >= close.get(q, i+1) for q in qs):
            continue
        q = qs[-1]
        if name == "H":
            if q in equator:
                if (values[q] & (_HALF-1)).any():
                    return None
                values[q] //= _HALF
                equator.remove(q)
            else:
                values[q] *= _HALF
                equator.add(q)
        elif name in _DIAGONAL:
            angle = _angle(name, args)
            if angle is None:
                return None
            if len(qs) == 2:
                a, q = qs
                if a in equator and (q not in equator or a not in close):
                    a, q = q, a
                if not split(a):
                    return None
                angle = angle * values[a]
            if q in equator:
                values[q] += angle
                values[q] &= _MASK
            else:
                rotate((angle*values[q])[:, None])
        elif name in ("X", "CX", "CCX", "CSWAP"):
            controls = qs[:-_TARGETS[name]]
            if any(not split(c) for c in controls):
                return None
            control = 1
            for c in controls:
                control = control * values[c]
            if name == "CSWAP":
                _, a, b = qs
                if (a in equator) != (b in equator):
                    return None
                delta = -control & (values[a] ^ values[b])
                values[a] ^= delta
                values[b] ^= delta
            elif q in equator:
                delta = control*values[q]
                rotate(delta[:, None])
                values[q] = (values[q]-2*delta) & _MASK
            else:
                values[q] ^= control
        for wire in qs:
            if last.get(wire) != i:
                continue
            if not split(wire):
                return None
            rotate(values[wire][:, None]*angles[wire])
            values[wire].fill(0)
            values, counts, phases = _merge(values, counts, phases, selected)

    if equator:
        return None
    values, counts, phases = _merge(values, counts, phases, selected)
    scale = 1 << len(close)
    if selected:
        for q, v in enumerate(values):
            if q not in close:
                phases *= v[:, None] == outputs[q]
        return list(zip(words, phases.sum(axis=0) / float(scale)))

    # Unopened labels cannot beat the largest possible aligned sum.
    # Resolve ties in word order within the block of certified maxima.
    maximum = int(max(counts))
    aligned = (counts[:, None] == maximum) & (phases >= 0)
    if np.count_nonzero(aligned) < limit:
        return None

    def winners():
        for row, slot in zip(*np.nonzero(aligned)):
            word = "".join(str(outputs[q][slot] if q in close else values[q][row]) for q in perm)
            yield word, phases[row, slot]

    magnitude = ratio(maximum, 0, scale)
    return [(word, magnitude*complex(_cis(phase))) for word, phase in nsmallest(limit, winners())]
