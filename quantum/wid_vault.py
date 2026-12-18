"""Seek the Wid clock once and publish only the final amplitude slots."""

from functools import lru_cache

from .. import clock as wid_clock
from .wid_integer import VaultState, _ONE, _ZERO, _Writer, _leaders, _times
from .wid_jump import (WID_LEADERS, WidWorkspaceExceeded, _ROW_BYTES, _check,
                       _connected_groups, _matrix)
from .wid_precision import PROMOTE, ratio, wide
from .wid_step import AmplitudeClock


def _gate(writer, operation, inputs):
    name, wires, params = operation
    columns, num, den = _matrix(name, params, len(wires))
    order = sorted(wires)
    shifts = [len(wires)-1-wires.index(q) for q in reversed(order)]
    entries = {}
    for src, column in enumerate(columns):
        if any(not (mask & (1 << ((src >> i) & 1))) for i, mask in enumerate(reversed(inputs))):
            continue
        for dest, real, imag in column:
            code = sum((((dest >> bit) & 1)*2 + ((src >> bit) & 1)) << (2*j)
                       for j, bit in enumerate(shifts))
            entries[code] = real, imag, 0
    for q in reversed(order):
        for axis in (2*q+1, 2*q):
            if axis & 1 and inputs[wires.index(q)] != 3:
                # A fixed input chooses its column directly. No input
                # variable or second column is needed in the operator.
                entries = {k >> 1: value for k, value in entries.items()}
                continue
            entries = {k: writer.branch(axis, entries.get(2*k, _ZERO),
                                       entries.get(2*k+1, _ZERO))
                       for k in {label >> 1 for label in entries}}
    return frozenset(wires), entries[0], num, den


def _blocks(writer, slot, q, active, vector=False):
    """Split a matrix slot into quadrants, or an input column into halves."""
    edge = 1, 0, slot
    if q not in active:
        return ((edge, _ZERO), (_ZERO, edge))
    a, b = writer.split(edge, 2*q)
    if vector:
        return ((a,), (b,))
    return (writer.split(a, 2*q+1), writer.split(b, 2*q+1))


def _product(writer, left, right, *, vector=False):
    """Multiply shared blocks once per pair, retaining factored wires."""
    lhs, a, an, ad = left
    rhs, b, bn, bd = right
    active = lhs | rhs
    order = sorted(active)
    start = 0, a[2], b[2]
    done = {}
    stack = [(start, None)]
    while stack:
        key, pairs = stack.pop()
        if key in done:
            continue
        i, u, v = key
        if i == len(order):
            done[key] = _ONE
            continue
        q = order[i]
        if pairs is None:
            rows = _blocks(writer, u, q, lhs)
            cols = tuple(zip(*_blocks(writer, v, q, rhs, vector)))
            pairs = [tuple((_times(x, y), (i+1, x[2], y[2]))
                           for x, y in zip(row, col) if x != _ZERO and y != _ZERO)
                     for row in rows for col in cols]
            stack.append((key, pairs))
            stack.extend((child, None) for terms in pairs for _, child in terms
                         if child not in done)
            _check(len(writer.nodes)*384 + len(done)*256 + len(stack)*512, writer.budget)
            continue
        entries = []
        for terms in pairs:
            value = _ZERO
            for scale, child in terms:
                edge = _times(scale, done[child])
                value = writer.combine(value, edge) if value != _ZERO else edge
            entries.append(value)
        if not vector:
            entries = [writer.branch(2*q+1, entries[j], entries[j+1]) for j in (0, 2)]
        done[key] = writer.branch(2*q, *entries)
    return active, _times(a, _times(b, done[start])), an*bn, ad*bd


def _column(state, writer):
    linked = [_ONE]
    for i in range(1, state.count+1):
        q, left, right = state.node(i)
        linked.append(writer.branch(2*q, _times(left, linked[left[2]]),
                                     _times(right, linked[right[2]])))
    return (frozenset(range(state.qubits)), _times(state.root, linked[state.root[2]]),
            state.num, state.den)


def _result(writer, column, words, limit):
    """Reduce the reachable output edges directly. There is no terminal snapshot."""
    active, root, num, den = column
    n = writer.n // 2
    if words is not None:
        for word in words:
            edge = root
            if any(bit == "1" and q not in active for q, bit in enumerate(word)):
                edge = _ZERO
            while edge[2]:
                axis, left, right = writer.nodes[edge[2]]
                if axis & 1:
                    raise ArithmeticError("Unclosed input wire at the vault endpoint")
                edge = _times(edge, right if word[axis//2] == "1" else left)
            yield word, ratio(edge[0]*num, edge[1]*num, den)
        return

    needed = set()
    pending = [root[2]]
    while pending:
        slot = pending.pop()
        if slot and slot not in needed:
            needed.add(slot)
            pending.extend(edge[2] for edge in writer.nodes[slot][1:])

    # The product has interleaved input and output axes. Untouched wires
    # are fixed at zero, so rank just the active axes and restore those
    # zeros only for the winning labels.
    axes = {2*q: i for i, q in enumerate(sorted(active))}
    ids = {0: 0}
    ids.update((slot, i) for i, slot in enumerate(sorted(needed), 1))

    def link(edge):
        return edge[0], edge[1], ids[edge[2]]

    def nodes():
        for slot in ids:
            if slot:
                axis, left, right = writer.nodes[slot]
                if axis not in axes:
                    raise ArithmeticError("Unclosed input wire at the vault endpoint")
                yield axes[axis], link(left), link(right)

    for bits, parts in _leaders(len(axes), nodes(), link(root), num, den, limit):
        label = ["0"] * n
        for axis, i in axes.items():
            label[axis//2] = bits[i]
        yield "".join(label), ratio(*parts)


def _branch_rows(n, state, gates, words, limit, budget):
    from .wid_projection import _advance

    paused = state is not None and state.step
    active = [3 if paused else 1] * n
    for i, gate in enumerate(gates):
        gates[i] = gate, tuple(active[q] for q in gate[1])
        _advance(active, gate)
    # A reduction row holds both the edges and up to 'limit' ranked
    # candidates per shared position. Reserve their space up front.
    row_bytes = min(budget, _ROW_BYTES)
    per_node = 384 + (0 if words is not None else limit*(224 + (n+7)//8))
    writer = _Writer(2*n, row_bytes*384//per_node)

    @lru_cache(maxsize=512)
    def leaf(description):
        return _gate(writer, *description)

    @lru_cache(maxsize=512)
    def compose(later, earlier):
        return _product(writer, later, earlier)

    def interval(begin, end):
        if end - begin == 1:
            return leaf(gates[begin])
        mid = (begin + end)//2
        return compose(interval(mid, end), interval(begin, mid))

    try:
        column = interval(0, len(gates))
        if paused:
            column = _product(writer, column, _column(state, writer), vector=True)
    except WidWorkspaceExceeded as exc:
        if words is not None:
            raise
        raise WidWorkspaceExceeded(
            f"Wid vault couldn't certify the top {limit} within the {row_bytes >> 20} MiB "
            "row budget. Use Selected amplitudes for specific words."
        ) from exc
    return _result(writer, column, words, limit)


def _rows(n, state, gates, words, limit, budget):
    from .wid_bounds import bounded_rows
    from .wid_network import selected_rows

    try:
        rows = bounded_rows(n, gates, words, limit, min(budget, _ROW_BYTES))
    except WidWorkspaceExceeded:
        rows = None
    if rows is None and words is not None:
        rows = selected_rows(n, gates, words, budget)
    if rows is None:
        if state is not None:
            del gates[:state.step]
        rows = _branch_rows(n, state, gates, words, limit, budget)
    return rows


def _independent(n, groups, words, limit, budget):
    """Combine only the best k products across independent sets of wires.

    Every discarded prefix has k alternatives at least as strong for
    each possible continuation. Distinct groups cannot interfere.
    """
    from heapq import nsmallest

    def multiply(a, b):
        if 0 < abs(a) < PROMOTE or 0 < abs(b) < PROMOTE:
            return wide.mpc(a)*b
        return a*b

    if words is not None:
        active = {q for wires, _ in groups for q in wires}
        result = {word: int(all(bit == "0" or q in active for q, bit in enumerate(word)))
                  for word in words}
        for wires, program in groups:
            labels = ["".join(w[q] for q in wires) for w in words]
            local = list(dict.fromkeys(labels))
            values = dict(_rows(len(wires), None, program, local, limit, budget))
            for w, label in zip(words, labels):
                result[w] = multiply(result[w], values[label])
        return result.items()

    best = [(0, 1)]
    for wires, program in groups:
        local = []
        for bits, amp in _rows(len(wires), None, program, None, limit, budget):
            label = sum(1 << (n-1-q) for q, bit in zip(wires, bits) if bit == "1")
            local.append((label, amp))
        best = nsmallest(limit, ((x | y, multiply(a, b)) for x, a in best for y, b in local),
                         key=lambda item: (-abs(item[1]), item[0]))
    return [(format(code, f"0{n}b"), amp) for code, amp in best]


def vault(n, state, start, operations, source, budget, progress):
    """Use the signed endpoint to select the interval and seal only its winners."""
    from .wid_register import _bitstrings, _request, _word_record

    _, _, _, top, _, words = _request(source, with_words=True)
    limit = min(WID_LEADERS, top)
    if words is not None:
        words = _bitstrings(words, n)
        if len(words) > WID_LEADERS:
            raise ValueError(f"Wid vault stores up to {WID_LEADERS} words. Use Jump for longer lists.")

    previous = state.step if state is not None else 0
    gates = []
    for gate in operations():
        _check((len(gates)+1)*384, budget)
        gates.append(gate)

    target, tick = start, previous
    remaining = len(gates) - previous
    if remaining < 0:
        raise ArithmeticError("Wid vault source ended before the paused position")
    if remaining:
        bits = AmplitudeClock.width
        target = wid_clock.advance(bits, start, -remaining)
        relative = (start * pow(target, -1, 1 << bits)) % (1 << bits)
        octave, side, distance = wid_clock.coordinates(bits, relative)
        if octave or side or distance != remaining:
            raise ArithmeticError("Wid clock did not reach the final circuit position")
        tick += distance
        if progress:
            progress(tick)
        available = budget - 384*tick
        groups = _connected_groups(gates) if 16 << n >= min(available, _ROW_BYTES) else ()
        if len(groups) > 1:
            rows = _independent(n, groups, words, limit, available)
        else:
            rows = _rows(n, state, gates, words, limit, available)
    elif state is not None:
        rows = state.iter_amplitudes(words=words, limit=limit)
    else:
        zero = "0"*n
        rows = [(word, int(word == zero)) for word in (words or [zero])]

    record = _word_record(n, list(rows), requested=words is not None)
    return VaultState(record, n, tick, target)
