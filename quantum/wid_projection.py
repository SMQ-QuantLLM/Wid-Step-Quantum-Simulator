"""Read fixed output positions at a cut through the circuit.

The unfinished part defines linear functionals on the current integer.
For requested labels w_j, pack sum_j B**j <w_j| into a single row. Moving
this row through the remaining maps and pairing it with the current integer
gives the requested amplitudes as balanced base-B digits. No output basis
or list of paths through the circuit is constructed.
"""

from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, islice
from math import gcd

from .wid_integer import IntegerState, _ONE, _ZERO, _Writer, _times
from .wid_jump import (WidWorkspaceExceeded, _check, _coupled_inverse, _gather, _matrix,
                       _scatter, _stream_window)
from .wid_network import NetworkState
from .wid_precision import ratio
from .wid_slots import FromSlot
from .wid_step import DependencyProgram, step_row


@lru_cache(maxsize=512)
def _transfers(name, params, available):
    """Nonzero inputs to every local row, given the possible input bits."""
    columns, num, den = _matrix(name, params, len(available))
    rows = [[] for _ in columns]
    outputs = [0] * len(available)
    for src, column in enumerate(columns):
        if any(not (mask & (1 << ((src >> j) & 1)))
               for j, mask in enumerate(reversed(available))):
            continue
        for dest, x, y in column:
            rows[dest].append((src, x*num, y*num, den))
            for j in range(len(outputs)):
                outputs[-j-1] |= 1 << ((dest >> j) & 1)
    return rows, outputs


def _advance(active, gate):
    name, wires, params = gate
    inputs = tuple(active[q] for q in wires)
    rows, outputs = _transfers(name, params, inputs)
    for q, mask in zip(wires, outputs):
        active[q] = mask
    return rows


def split_stream(operations, budget, n):
    """Start checking dependencies at the first update, with bounded storage."""
    pending = deque()
    active = [1] * n
    limit = budget // (8 * 512)

    def prefix():
        for i, gate in enumerate(operations):
            pending.append(gate)
            if not i or len(pending) > limit:
                current = pending.popleft()
                _advance(active, current)
                yield current

    return prefix(), pending, active


@dataclass(frozen=True)
class Dependency:
    index: int
    word: str
    remaining: int
    inputs: int
    source: str
    scale: tuple
    changes: int = 0
    coordinate: int | None = None

    def relative_to(self, other):
        a, b, d = self.scale
        x, y, f = other.scale
        return ratio((a*x+b*y)*f, (b*x-a*y)*f, d*(x*x+y*y))

    def multiply(self, value):
        if self.scale == (1, 0, 1):
            return value
        a, b, den = self.scale
        return value * ratio(a, b, den)


def dependencies(active, tail, words, program, progress):
    """Eliminate single-input rows without expanding any branching row.

    A mask is conservative. Correlations can rule out additional inputs,
    but a cleared bit can never contribute to the output. Two reductions
    reaching the same source and step share an amplitude up to their scale.
    """
    n = len(active)
    for gate in tail:
        wires = gate[1]
        program.append(gate, sum(active[q] << (2*j) for j, q in enumerate(wires)))
        _advance(active, gate)

    def resolve(i, word):
        code = int(word, 2)
        inputs = 1
        remaining = changes = 0
        if any(not (mask & (1 << int(bit))) for mask, bit in zip(active, word)):
            return Dependency(i, word, 0, 0, word, (0, 0, 1))
        cursor = program.cursor()
        scale = (1, 0)
        d = 1
        while cursor.coordinate != program.start:
            index, (name, wires, params), mask = program.fetch(cursor)
            available = tuple((mask >> (2*j)) & 3 for j in range(len(wires)))
            rows, _ = _transfers(name, params, available)
            bits = tuple(n-1-q for q in reversed(wires))
            dest = _gather(code, bits)
            row = rows[dest]
            if not row:
                return Dependency(i, word, 0, 0, word, (0, 0, 1))
            if len(row) > 1:
                inputs, remaining = len(row), index
                break
            (src, a, b, den), = row
            if src != dest or a != den or b:
                changes += 1
            if src != dest:
                code ^= _scatter(src ^ dest, bits)
            common = gcd(a, b, den)
            scale = cursor.transfer([(a//common, b//common)], [scale])
            d *= den//common
            if progress:
                progress("dependency_step", len(tail)-index+1, len(tail), program.budget,
                         cursor.coordinate)
        x, y = scale
        common = gcd(x, y, d)
        x, y, d = x//common, y//common, d//common
        return Dependency(i, word, remaining, inputs, format(code, f"0{n}b"), (x, y, d),
                          changes, cursor.coordinate)

    plan = [resolve(i, w) for i, w in enumerate(words)]
    uses = Counter((d.remaining, d.source) for d in plan)
    # Break equal-cost ties by how many other slots the anchor unlocks.
    return sorted(plan, key=lambda d: (d.remaining, d.inputs, d.changes,
                                      -uses[d.remaining, d.source], d.index))


def _source_values(state, tail, sources, budget, clock, progress, program, coordinate):
    if not tail:
        if isinstance(state, NetworkState):
            return state.read(words=sources, budget=budget)
        return state.read(words=sources)
    if isinstance(state, IntegerState):
        # Use the configured buffer allowance even if the first forward
        # integer is tiny. Its node count says little about the output rows.
        budget = _stream_window(budget)
    return dict(zip(sources, project_integer(state, tail, sources, budget,
                                             clock=clock, progress=progress, program=program,
                                             coordinate=coordinate)))


def read_blocks(state, tail, active, words, budget, progress, *, limit, clock):
    """Yield possible writes in dependency order, retaining request indices."""
    program = DependencyProgram(clock[0], state, budget)
    plan = dependencies(active, tail, words, program, progress)
    plan = plan[:limit]
    if progress:
        progress("dependencies", plan[0].remaining, len(tail), plan[0].inputs, len(plan))
    for (remaining, inputs), group in groupby(plan, key=lambda d: (d.remaining, d.inputs)):
        group = list(group)
        coordinate = group[0].coordinate
        sources = list(dict.fromkeys(dep.source for dep in group))
        suffix = list(islice(tail, remaining))
        if not inputs:
            values = dict.fromkeys(sources, 0j)
        else:
            try:
                values = _source_values(state, suffix, sources, budget, clock, progress, program,
                                        coordinate)
            except WidWorkspaceExceeded as exc:
                # A single row needs no packed digit guards or open output
                # axes. It can fit even when the combined read does not.
                if len(sources) == 1:
                    if progress:
                        progress("workspace", 0, len(group), str(exc), 0)
                    continue
                if progress:
                    progress("narrow", 1, len(sources), 0, 0)
                try:
                    values = _source_values(state, suffix, sources[:1], budget, clock, progress,
                                            program, coordinate)
                except WidWorkspaceExceeded as exc:
                    if progress:
                        progress("workspace", 0, len(group), str(exc), 0)
                    continue
        anchors = {}
        block = []
        for dep in group:
            if dep.source not in values:
                continue
            anchor = anchors.get(dep.source)
            if anchor is None:
                value = dep.multiply(values[dep.source])
                if value:
                    anchors[dep.source] = dep
            else:
                value = FromSlot(anchor.index, dep.relative_to(anchor))
            block.append((dep.index, dep.word, value))
        yield block


def _bits(edge):
    # Ceiling of log2 of the Gaussian 1-norm, including powers of two.
    return (max(1, abs(edge[0]) + abs(edge[1])) - 1).bit_length()


def _stride(state, tail):
    """Bound each signed digit before composing rows, including interference."""
    widths = [0]
    for i in range(1, state.count + 1):
        _, left, right = state.node(i)
        widths.append(max(_bits(left) + widths[left[2]], _bits(right) + widths[right[2]]))
    width = 2 + _bits(state.root) + widths[state.root[2]]
    for name, wires, params in tail:
        columns, _, _ = _matrix(name, params, len(wires))
        norms = [0] * len(columns)
        for column in columns:
            for dest, a, b in column:
                norms[dest] += abs(a) + abs(b)
        width += (max(norms) - 1).bit_length()
    return width


def _row(n, words, stride, budget):
    """Build only the occupied output labels, sharing their common branches."""
    writer = _Writer(n, budget)
    active = {int(w, 2): (1 << (i * stride), 0, 0) for i, w in enumerate(words)}
    for q in reversed(range(n)):
        active = {p: writer.branch(q, active.get(2*p, _ZERO), active.get(2*p+1, _ZERO))
                  for p in {k >> 1 for k in active}}
    return writer, active[0]


def _pair(state, row, root, budget, clock):
    """Close shared pairs once, reading the final row on the request clock."""
    n = state.qubits
    source, bits, endpoint = clock
    nodes = [(n, _ZERO, _ZERO)]
    nodes.extend(state.node(i) for i in range(1, state.count + 1))
    weights = {(0, 0): _ONE}
    start = state.root[2], root[2]
    if start == (0, 0):
        x, y = _wid_step([root[:2]], [state.root[:2]], source, bits, budget, endpoint=endpoint)
        return x << n, y << n
    stack = [(start, None)]
    while stack:
        key, edges = stack.pop()
        if key in weights:
            continue
        l, r = key
        q = min(nodes[l][0], row.nodes[r][0])
        if edges is None:
            lhs = nodes[l][1:] if nodes[l][0] == q else ((1, 0, l),) * 2
            rhs = row.split((1, 0, r), q)
            edges = tuple((a, b) for a, b in zip(lhs, rhs) if a != _ZERO and b != _ZERO)
            stack.append((key, edges))
            stack.extend(((a[2], b[2]), None) for a, b in edges)
            _check(384 * (len(weights) + len(stack)), budget)
            continue
        factors, inputs = [], []
        for a, b in edges:
            child = a[2], b[2]
            gap = min(nodes[a[2]][0], row.nodes[b[2]][0]) - q - 1
            if key == start:
                a, b = _times(state.root, a), _times(root, b)
            x, y, _ = _times(a, weights[child])
            factors.append(b[:2])
            inputs.append((x << gap, y << gap))
        if key == start:
            real, imag = _wid_step(factors or [(0, 0)], inputs or [(0, 0)], source, bits, budget,
                                   endpoint=endpoint)
        elif inputs:
            _, (real, imag) = step_row(factors, inputs, state.amplitude_coordinate,
                                       state.amplitude_bits, budget)
        else:
            real = imag = 0
        weights[key] = real, imag, 0
    gap = min(nodes[start[0]][0], row.nodes[start[1]][0])
    x, y, _ = weights[start]
    return x << gap, y << gap


def _project_rows(state, tail, words, budget, program, row_clock, clock, progress):
    """Move the requested slots through all pending rows, including the first fork."""
    if progress:
        progress("dependency_step", 0, len(tail), budget, row_clock.coordinate)
    stride = _stride(state, tail) if len(words) > 1 else 0
    # Keep room for the diagram when guard digits alone would dominate
    # storage. Narrow just the batch, never the single-input workspace.
    if stride:
        _check((stride * len(words) // 8 + 384) * (state.qubits + 1), budget // 16)
    writer, root = _row(state.qubits, words, stride, budget)
    num, den = state.num, state.den
    while row_clock.coordinate != program.start:
        index, (name, wires, params), _ = program.fetch(row_clock)
        columns, a, b = _matrix(name, params, len(wires))
        # A bra multiplies by U from the left. These are rows, not conjugates.
        rows = [[] for _ in columns]
        for src, column in enumerate(columns):
            for dest, x, y in column:
                rows[dest].append((src, x, y))
        root = writer.apply(root, wires, rows, row_clock)
        if progress:
            progress("dependency_step", len(tail)-index+1, len(tail), budget, row_clock.coordinate)
        num *= a
        den *= b
        if row_clock.coordinate != program.start:
            # Drop dead nodes between updates, just as for the forward integer.
            compact = IntegerState(writer.commit(root, 1, 1, b"\x01", state.step + index - 1,
                                                 amplitude_clock=row_clock))
            row_clock.coordinate = compact.amplitude_coordinate
            writer, root = _Writer(state.qubits, budget, compact), compact.root
    real, imag = _pair(state, writer, root, budget, clock)
    if not stride:
        return [ratio(real*num, imag*num, den)]
    half = 1 << (stride - 1)
    mask = (half << 1) - 1
    result = []
    for _ in words:
        x = ((real + half) & mask) - half
        y = ((imag + half) & mask) - half
        real, imag = (real - x) >> stride, (imag - y) >> stride
        result.append(ratio(x*num, y*num, den))
    if real or imag:
        raise ArithmeticError("Overflow in Wid output field")
    return result


def _wid_step(weights, inputs, source, clock_bits, budget, *, endpoint=None):
    """Close the final row on the submitted clock and check its endpoint."""
    _, value = step_row(weights, inputs, source, clock_bits, budget, inverse=_coupled_inverse,
                        endpoint=endpoint)
    return value


def project_integer(state, tail, words, budget, *, clock=None, progress=None, program=None,
                    coordinate=None):
    """Close the requested dependencies without writing the last forward gate."""
    if not tail:
        return list(state.read(words=words).values())
    clock = clock or (state.register, state.positions.offset, state.address)
    source, clock_bits, endpoint = clock
    if program is None:
        program = DependencyProgram(source, state, budget)
        for gate in tail:
            program.append(gate)
    cursor = program.cursor(coordinate, budget)
    index, (name, wires, params), _ = program.fetch(cursor)
    if index != len(tail):
        raise ArithmeticError("Wid dependency clock does not address the requested row")
    if isinstance(state, IntegerState) and index > 1:
        return _project_rows(state, tail, words, budget, program, cursor, clock, progress)

    # At the cut all input slots for this row already exist. The separate
    # wire-network representation can also supply its boundary values here.
    columns, num, den = _matrix(name, params, len(wires))
    rows = [[] for _ in columns]
    for src, column in enumerate(columns):
        for dest, a, b in column:
            rows[dest].append((src, a, b))
    bits = tuple(state.qubits-1-q for q in reversed(wires))
    sources = {}
    dependencies = []
    for word in words:
        code = int(word, 2)
        dest = _gather(code, bits)
        indices, weights = [], []
        for src, a, b in rows[dest]:
            prior = code ^ _scatter(src ^ dest, bits)
            indices.append(sources.setdefault(prior, len(sources)))
            weights.append((a, b))
        dependencies.append((indices, weights))
    requested = [format(code, f"0{state.qubits}b") for code in sources]
    if isinstance(state, NetworkState):
        if progress:
            progress("predecessors", 0, index-1, len(requested), budget)
        # Recover the exact dyadic components of the network's binary64 slots.
        values = [(v.real.as_integer_ratio(), v.imag.as_integer_ratio())
                  for _, v in state.iter_amplitudes(words=requested, budget=budget, tail=tail[:-1])]
        div = max(d for pair in values for _, d in pair)
        raw = [(x*(div//a), y*(div//b)) for (x, a), (y, b) in values]
    else:
        raw = [state.coefficient(word)[:2] for word in requested]
        div = state.den
    result = []
    tick = state.step + index - 1
    for indices, weights in dependencies:
        if progress:
            progress("inverse", len(result), len(dependencies), len(indices), tick)
        x, y = _wid_step(weights, [raw[i] for i in indices], source, clock_bits, budget,
                         endpoint=endpoint)
        result.append(ratio(x * num, y * num, den * div))
    return result
