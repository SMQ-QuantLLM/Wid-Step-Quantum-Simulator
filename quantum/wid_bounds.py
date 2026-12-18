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


def basis_output(gates, *, progress=None):
    """Follow a product of bits and equal-weight phase states to a single word.

    A wire stores 0, 1, or TURN | t for (|0> + exp(i*t)|1>)/sqrt(2),
    with t measured in integer turn units. Never round a phase to decide
    a bit. A coupling of two unresolved wires needs the joint readout.
    """
    wires = {}
    phase = 0
    for i, (name, qs, args) in enumerate(gates):
        if progress and i % 1024 == 0:
            progress("gates", i, 0, i, 0)
        if name in ("ID", "I"):
            continue
        q = qs[-1]
        value = wires.get(q, 0)
        if name == "H":
            if value < _TURN:
                wires[q] = _TURN | (value * _HALF)
            elif value & (_HALF-1):
                return None
            else:
                wires[q] = (value & _MASK) // _HALF
        elif name in _DIAGONAL:
            if not value:
                continue
            if len(qs) == 2:
                a = qs[0]
                other = wires.get(a, 0)
                if not other:
                    continue
                if other >= _TURN:
                    if value >= _TURN:
                        return None
                    q, value = a, other
            angle = _angle(name, args)
            if angle is None:
                return None
            if value == 1:
                phase = (phase + angle) & _MASK
            else:
                wires[q] = _TURN | ((value + angle) & _MASK)
        elif name in ("X", "CX", "CCX", "SWAP", "CSWAP"):
            swap = name in ("SWAP", "CSWAP")
            controls = qs[:-2] if swap else qs[:-1]
            if any(not wires.get(c, 0) for c in controls):
                continue
            if any(wires[c] != 1 for c in controls):
                return None
            if swap:
                a = qs[-2]
                wires[a], wires[q] = value, wires.get(a, 0)
            elif value < _TURN:
                wires[q] = value ^ 1
            else:
                # X exchanges the two entries, moving the old relative
                # phase onto the entire product and reversing its sign.
                phase = (phase + value) & _MASK
                wires[q] = _TURN | (-value & _MASK)
        else:
            return None
    if any(value >= _TURN for value in wires.values()):
        return None
    return wires, complex(_cis(phase)) if phase else 1+0j


def basis_rows(n, output, words=None, suffix=None):
    """Read the unique occupied word or its requested projection."""
    wires, amp = output
    label = bytearray(b"0"*n)
    for q, value in wires.items():
        label[q] += value
    word = label.decode("ascii")
    if words is not None:
        return [(w, amp if w == word else 0j) for w in words]
    if suffix is not None and not word.endswith(suffix):
        return []
    return [(word, amp)]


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
    close = {q: times[-1] for q, times in enumerate(changes)
             if len(times) == 2 and all(gates[t][0] == "H" for t in times)}
    if not close:
        return None
    return perm, {q: changes[q][0] for q in close}, close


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
        np.logical_or.at(different, inverse, phases != merged[inverse])
        merged[different] = -1
    return [v[indices] for v in values], total, merged


def _cis(turns):
    angle = np.asarray(turns) & _MASK
    roots = np.array([1., 1j, -1., -1j])
    return np.where(angle % (_TURN//4) == 0, roots[angle // (_TURN//4)],
                    np.exp((tau*1j/_TURN)*angle))


def bounded_rows(n, gates, words, limit, budget, *, suffix=None):
    """Return only proven leaders, or None if the bound cannot settle the ranks."""
    plan = _plan(n, gates)
    if plan is None:
        return None
    perm, opened, close = plan
    selected = words is not None
    # perm maps each physical output position to the wire followed by
    # the contraction. Apply the condition after all swaps.
    fixed = {} if not suffix else dict(zip(perm[n-len(suffix):], map(int, suffix)))
    # Leave up to four output bits open in the same contraction. The
    # bound applies to all assignments, including every unopened bit.
    if selected:
        size = len(words)
        outputs = [None]*n
        for i, q in enumerate(perm):
            outputs[q] = np.array([int(w[i]) for w in words], np.int64)
    else:
        free = sorted((q for q in close if q not in fixed),
                      key=close.get, reverse=True)[:(WID_LEADERS-1).bit_length()]
        size = 1 << len(free)
        outputs = [np.zeros(size, np.int64) for _ in range(n)]
        for q, bit in fixed.items():
            outputs[q].fill(bit)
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
            if any(i < opened[q] for q in qs):
                continue  # The other operand is still fixed at zero.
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
        if selected:
            phases *= .5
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
        return list(zip(words, phases.sum(axis=0)))

    # Unopened labels cannot beat the largest possible aligned sum.
    # Resolve ties in word order within the block of certified maxima.
    if fixed:
        keep = np.ones(len(counts), dtype=bool)
        for q, bit in fixed.items():
            if q not in close:
                keep &= values[q] == bit
        if not keep.any():
            return []
        counts = np.where(keep, counts, 0)
    maximum = int(max(counts))
    aligned = (counts[:, None] == maximum) & (phases >= 0)
    if np.count_nonzero(aligned) < limit:
        return None

    def winners():
        for row, slot in zip(*np.nonzero(aligned)):
            word = "".join(str(outputs[q][slot] if q in close else values[q][row]) for q in perm)
            yield word, phases[row, slot]

    magnitude = ratio(maximum, 0, scale)
    key = None if suffix is None else lambda item: item[0][::-1]
    return [(word, magnitude*complex(_cis(phase)))
            for word, phase in nsmallest(limit, winners(), key=key)]
