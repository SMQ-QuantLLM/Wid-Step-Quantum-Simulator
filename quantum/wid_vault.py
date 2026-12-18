"""Seek the Wid clock once and publish only the final amplitude slots."""

from functools import lru_cache

from .. import clock as wid_clock
from .wid_integer import VaultState, _ONE, _ZERO, _Writer, _leaders, _times
from .wid_jump import WID_LEADERS, WidWorkspaceExceeded, _check, _connected_groups, _matrix
from .wid_network import NETWORK_QUBITS, fixed_words, selected_rows
from .wid_precision import PROMOTE, ratio, wide
from .wid_slots import AmplitudeSlots
from .wid_step import AmplitudeClock, work_suffix, y_width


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


def _local_suffix(n, wires, suffix):
    """Restrict a fixed suffix to a sorted subset of the output wires."""
    if suffix is None:
        return None
    first = n - len(suffix)
    return "".join(suffix[q-first] for q in wires if q >= first)


def _missing_one(n, active, suffix):
    return suffix and any(bit == "1" and q not in active
                          for q, bit in enumerate(suffix, n-len(suffix)))


def _result(writer, column, words, limit, suffix=None):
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

    if _missing_one(n, active, suffix):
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

    fixed = _local_suffix(n, sorted(active), suffix)
    for bits, parts in _leaders(len(axes), nodes(), link(root), num, den, limit, suffix=fixed):
        label = ["0"] * n
        for axis, i in axes.items():
            label[axis//2] = bits[i]
        yield "".join(label), ratio(*parts)


def _branch_rows(n, state, gates, words, limit, budget, suffix=None):
    from .wid_projection import _advance

    paused = state is not None and state.step
    active = [3 if paused else 1] * n
    for i, gate in enumerate(gates):
        gates[i] = gate, tuple(active[q] for q in gate[1])
        _advance(active, gate)
    writer = _Writer(2*n, budget)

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

    column = interval(0, len(gates))
    if paused:
        column = _product(writer, column, _column(state, writer), vector=True)
    return _result(writer, column, words, limit, suffix)


def _wide(n, budget):
    """Prefer wire groups and networks at Jump's wide threshold or if a dense row won't fit."""
    return n >= NETWORK_QUBITS or (16 << n) >= budget


def _jump_record(n, gates, limit, target, budget):
    """Use Jump's automatic readout on the gates addressed by the single Vault seek."""
    from .wid_register import _leader_record, _word_record

    slots = AmplitudeSlots(n, limit, AmplitudeClock.width, target, None)
    ranked = _leader_record(n, lambda: iter(gates), limit, budget, slots)
    if ranked is not None:
        return ranked

    # Jump reads fixed labels on a network with no source ranking. Keep
    # its selection tag and order without constructing a network snapshot.
    rows = selected_rows(n, gates, fixed_words(n, limit), budget)
    if rows is not None:
        return _word_record(n, list(rows), requested=True)
    return None


def _rows(n, state, gates, words, limit, budget, suffix=None):
    from .wid_bounds import bounded_rows

    try:
        rows = bounded_rows(n, gates, words, limit, budget, suffix=suffix)
    except WidWorkspaceExceeded:
        rows = None
    if rows is None and words is not None and _wide(n, budget):
        rows = selected_rows(n, gates, words, budget)
    if rows is None:
        if state is not None:
            del gates[:state.step]
        rows = _branch_rows(n, state, gates, words, limit, budget, suffix)
    return rows


def _independent(n, groups, words, limit, budget, suffix=None):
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

    if suffix and _missing_one(n, {q for wires, _ in groups for q in wires}, suffix):
        return []
    # Use numeric y order during every merge so tied prefixes survive
    # truncation in the same order as they do in a single branch table.
    best = [(0, 1)]
    for wires, program in groups:
        local = []
        fixed = _local_suffix(n, wires, suffix)
        for bits, amp in _rows(len(wires), None, program, None, limit, budget, fixed):
            label = sum(1 << (n-1-q if suffix is None else q)
                        for q, bit in zip(wires, bits) if bit == "1")
            local.append((label, amp))
        if not local:
            return []
        best = nsmallest(limit, ((x | y, multiply(a, b)) for x, a in best for y, b in local),
                         key=lambda item: (-abs(item[1]), item[0]))
    if suffix is not None:
        return [(format(code, f"0{n}b")[::-1], amp) for code, amp in best]
    return [(format(code, f"0{n}b"), amp) for code, amp in best]


def vault(n, state, start, operations, source, budget, progress, *, finished=False, on_address=None,
          y_bits=None):
    """Seek the submitted integer before opening the circuit."""
    from .wid_bounds import basis_output, basis_rows
    from .wid_register import _bitstrings, _request, _word_record

    width = (source.bit_length()+7) & ~7
    endpoint = wid_clock.wid_jump(source, width=width)
    request = (3 * endpoint) & ((1 << width) - 1)
    if request != source:
        raise ArithmeticError("Wid clock did not reach the request endpoint")
    if on_address is not None:
        on_address(endpoint)

    text, _, _, top, _, words = _request(request, with_words=True)
    if y_bits is not None and words is not None:
        raise ValueError("Choose either explicit words or a y ranking.")
    limit = min(WID_LEADERS, top)
    previous = state.step if state is not None else 0
    gates = []
    if finished:
        n, tick = state.qubits, previous
    else:
        compiler = None
        if operations is None:
            from .qasm import _is_qasm3, _strip_qasm_comments, gate_reader
            from .wid_register import _qasm2_width

            text = text.removeprefix("\ufeff")
            if _is_qasm3(text):
                from .qasm3 import vault_gates

                compiler, stream = vault_gates(text, budget >> 20)
            else:
                text = _strip_qasm_comments(text)
                n = _qasm2_width(text)
                stream = gate_reader(text)()
        else:
            stream = operations()
        for gate in stream:
            _check((len(gates)+1)*384, budget)
            gates.append(gate)
        if compiler is not None:
            n = compiler.n
        tick = len(gates)

    y_bits = y_width(n, y_bits)
    suffix = work_suffix(n, y_bits)
    if words is not None:
        words = _bitstrings(words, n)
    remaining = tick - previous
    if remaining < 0:
        raise ArithmeticError("Wid vault source ended before the paused position")
    target = start
    if remaining:
        bits = AmplitudeClock.width
        # The endpoint already contains one inverse factor of 3. Express
        # the same endpoint in the gate clock's units once its length is known.
        unit = AmplitudeClock.start(endpoint, budget).coordinate
        target = unit * pow(3, 1-tick, 1 << bits) % (1 << bits)
        relative = (start * pow(target, -1, 1 << bits)) % (1 << bits)
        octave, side, distance = wid_clock.coordinates(bits, relative)
        if octave or side or distance != remaining:
            raise ArithmeticError("Wid clock did not reach the final circuit position")
        if progress:
            progress(tick)
        available = budget - 384*tick
        # The stream covers the entire request, including a paused prefix.
        # Resolve fixed controls before building any joint wire groups.
        output = basis_output(gates)
        if output is not None:
            rows = basis_rows(n, output, words, suffix)
            record = _word_record(n, rows, requested=words is not None, y_bits=y_bits)
            return VaultState(record, n, tick, target, y_bits)
        if words is None and suffix is None and n >= NETWORK_QUBITS:
            record = _jump_record(n, gates, limit, target, available)
            if record is not None:
                return VaultState(record, n, tick, target)
        groups = _connected_groups(gates) if _wide(n, available) else ()
        if len(groups) > 1:
            rows = _independent(n, groups, words, limit, available, suffix)
        else:
            rows = _rows(n, state, gates, words, limit, available, suffix)
    elif state is not None:
        rows = state.iter_amplitudes(words=words, limit=limit, y_bits=y_bits)
    elif suffix is not None:
        rows = []
    else:
        zero = "0"*n
        rows = [(word, int(word == zero)) for word in (words or [zero])]

    record = _word_record(n, list(rows), requested=words is not None, y_bits=y_bits)
    return VaultState(record, n, tick, target, y_bits)
