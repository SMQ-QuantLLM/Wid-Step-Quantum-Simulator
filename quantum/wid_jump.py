"""Interference by a circuit-dependent backward jump in the Wid field.

Each section contributes signed transitions to P. The starting integer
D = 1 - P is 1 modulo 8 and hence a power of 3 modulo 2**width. Inverting
D jumps back by that power's exponent from position 1. No discrete log is
needed. D^-1 = 1 + P + ... + P**sections at the selected width.

Each independent group reads its own terminal digits of that inverse.
A connected group can still require exponentially many bits.
"""

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from functools import lru_cache
from heapq import merge, nsmallest
from itertools import combinations, groupby, islice
from math import comb, factorial, gcd, isfinite, prod
import os

import numpy as np

from ..clock import step_fields
from .gates import gate_1q, gate_2q
from .qasm import _expand_invocation, _primitive_leaf_cost, _qasm_gate
from .wid_precision import PROMOTE, SCALE_BITS, Product, ratio, uniform_scale, wide

try:
    from gmpy2 import invert, mpz
except ImportError:
    mpz = int

    def invert(base, modulus):
        return pow(base, -1, modulus)


class WidWorkspaceExceeded(ValueError):
    """The packed inverse would exceed the available working storage."""


class WidJumpUnavailable(Exception):
    """The remaining group needs an evaluation excluded by Jump only."""


def _stream_window(budget):
    """Bytes for one coherent buffer, allowing room for the gate and CDF scratch."""
    available = max(16, budget // 8)
    # The optional target affects a single buffer, never the stream length.
    mib = int(os.environ.get("SMQ_WID_STREAM_MB", "0"))
    if mib < 0:
        raise ValueError("SMQ_WID_STREAM_MB must be nonnegative")
    return min(mib << 20, available) if mib else available


def _check(need, budget):
    if need > budget:
        estimate = (f"{(need + 1048575) >> 20:,} MiB" if need < 1 << 50
                    else f"at least 2^{need.bit_length() - 1} bytes")
        raise WidWorkspaceExceeded(f"Wid Step workspace estimate is {estimate}. "
                                   f"The current budget is {budget >> 20:,} MiB.")


def _gates(circuit):
    operations = _expanded_gates(circuit)
    dispatch = getattr(circuit, "dispatch", None)
    return dispatch(operations) if dispatch is not None else operations


def _expanded_gates(circuit):
    instructions = circuit.instructions
    for op in instructions._invocations:
        if op.name not in instructions._registry:
            # Top-level operands are already resolved and arity-checked. Keep
            # native three-wire gates, but count their full reference cost.
            name, params = _qasm_gate(op.name, op.params)
            cost = _primitive_leaf_cost(op.name, len(op.params)) if name in ("CCX", "CSWAP") else 1
            yield name, op.qubits, tuple(params), cost
            continue
        for ins in _expand_invocation(op, instructions._registry):
            yield ins.name, ins.qubits, tuple(ins.params), 1


@lru_cache(maxsize=128)
def _matrix(name, params, arity):
    """Integer Gaussian entries and a shared scale, lossless for binary64."""
    if name in ("CCX", "CSWAP"):
        perm = (0, 1, 2, 3, 4, 5, 7, 6) if name == "CCX" else (0, 1, 2, 3, 4, 6, 5, 7)
        return [[(q, 1, 0)] for q in perm], 1, 1
    size = 1 << arity
    u = _local_unitary(name, params, size)
    entries = []
    scale = 1
    for dest, src in zip(*np.nonzero(u)):
        value = complex(u[dest, src])
        a, b = value.real.as_integer_ratio()
        c, d = value.imag.as_integer_ratio()
        scale = max(scale, b, d)
        entries.append((int(src), int(dest), a, b, c, d))
    raw = [(x, y, a * (scale // b), c * (scale // d)) for x, y, a, b, c, d in entries]
    common = gcd(*(v for _, _, r, i in raw for v in (r, i)))
    columns = [[] for _ in range(size)]
    for x, y, r, i in raw:
        columns[x].append((y, r // common, i // common))
    return columns, common, scale


def _positions(mask):
    """Physical bit numbers, least significant first."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _gather(word, positions):
    return sum(((word >> q) & 1) << i for i, q in enumerate(positions))


def _scatter(code, positions):
    return sum(((code >> i) & 1) << q for i, q in enumerate(positions))


@dataclass
class _Section:
    inputs: tuple
    start: int
    gates: list
    boundary: tuple = ()
    finished: int = 0
    bound: int = 1


def _sections(ops, n, budget):
    """Plan indices from gate-local support, without expanding input histories.

    'unknown' includes wires that vary between section inputs. 'varying'
    only includes wires that may vary for a *single* section input.
    """
    last = {q: i for i, (_, qs, _) in enumerate(ops) for q in qs}
    live = sum(1 << (n - q - 1) for q in last)
    section = _Section((), 0, [])
    sections = [section]
    fixed = unknown = varying = retired = 0
    num = den = 1
    imaginary = False
    for step, (name, qs, params) in enumerate(ops):
        columns, a, b = _matrix(name, params, len(qs))
        # Gate matrices use the first operand as the most significant bit.
        positions = tuple(n - q - 1 for q in reversed(qs))
        mask = sum(1 << q for q in positions)
        known = _gather(fixed, positions)
        free = _gather(unknown, positions)
        choices = [(src, col) for src, col in enumerate(columns) if (src & ~free) == known]
        different = _gather(varying, positions)
        # If two columns can reach the same output for one input, they
        # belong in separate sections. Never sum them while encoding.
        seen = set()
        collision = False
        for src, col in choices:
            for dest, _, _ in col:
                key = (src & ~different, dest)
                if key in seen:
                    collision = True
                seen.add(key)
        if collision:
            # A streamed digit follows the predecessor masks directly. Only
            # the packed inverse needs a list of wires at every boundary.
            if budget is not None:
                section.boundary = tuple(_positions(unknown & live))
            section.finished = unknown & ~live & ~retired
            retired |= section.finished
            section = _Section(section.boundary, fixed, [], bound=1 << len(section.boundary))
            sections.append(section)
            if budget is not None:
                _check(1 << len(sections), budget)
            varying = different = 0

        # Propagate possible values using just the local gate columns.
        first = {}
        any_one = changes = 0
        every_one = len(columns) - 1
        for src, col in choices:
            for dest, _, imag in col:
                any_one |= dest
                every_one &= dest
                changes |= dest ^ first.setdefault(src & ~different, dest)
                imaginary |= bool(imag)
        varying = (varying & ~mask) | _scatter(changes, positions)
        unknown = (unknown & ~mask) | _scatter(any_one ^ every_one, positions)
        fixed = (fixed & ~mask) | _scatter(every_one, positions)
        section.bound *= max(sum(abs(r) + abs(i) for _, r, i in col) for _, col in choices)
        if budget is None:
            # A digit query only needs predecessors compatible with this input.
            rows = {}
            for src, col in choices:
                for dst, r, i in col:
                    rows.setdefault(_scatter(dst, positions), []).append(
                        (_scatter(src, positions), r, i))
            section.gates.append((mask, rows))
        else:
            section.gates.append((positions, mask, columns))
        num *= a
        den *= b
        for q in qs:
            if last[q] == step:
                live ^= 1 << (n - q - 1)
    section.finished = unknown & ~live & ~retired
    return sections, num, den, fixed, tuple(_positions(unknown)), imaginary


def _transitions(section):
    """Emit one transition at a time. Save only pending alternatives along a path."""
    for source in range(1 << len(section.inputs)):
        start = section.start | _scatter(source, section.inputs)
        pending = [(0, start, 1, 0)]
        while pending:
            step, word, a, b = pending.pop()
            while step < len(section.gates):
                positions, mask, columns = section.gates[step]
                column = columns[_gather(word, positions)]
                step += 1
                base = word & ~mask
                for dest, c, d in column[1:]:
                    pending.append((step, base | _scatter(dest, positions),
                                    a*c - b*d, a*d + b*c))
                dest, c, d = column[0]
                word = base | _scatter(dest, positions)
                a, b = a*c - b*d, a*d + b*c
            yield source, word, a, b


def _cancel_cz(ops):
    """Pair identical CZs only while neither endpoint can change basis value."""
    version, pending = {}, {}
    cancelled = False
    for i, (name, qs, _) in enumerate(ops):
        if name == "CZ":
            a, b = sorted(qs)
            key = a, b, version.get(a), version.get(b)
            earlier = pending.pop(key, None)
            if earlier is None:
                pending[key] = i
            else:
                ops[earlier] = ops[i] = None
                cancelled = True
        elif name not in ("I", "ID", "Z", "S", "SDG", "T", "TDG", "RZ", "P", "U1", "CP", "RZZ"):
            # Controls are unchanged. Unknown operations conservatively block pairing.
            for q in (qs[-1:] if name in ("CX", "CCX") else qs):
                version[q] = i
    return [op for op in ops if op is not None] if cancelled else ops


@lru_cache(maxsize=256)
def _conjugate_gates(name, params, other, other_params, arity):
    """Compare full gate entries, including global phase, without a tolerance."""
    left, a, b = _matrix(name, params, arity)
    right, c, d = _matrix(other, other_params, arity)
    return a == c and b == d and right == [
        [(dst, real, -imag) for dst, real, imag in col] for col in left]


def _cancelled_mirror(ops):
    """Remove U and U* acting on opposite ends of untouched Bell pairs.

    A gate can move up to the Bell preparation only when it is first on
    every operand. A mismatch stays in the queues and blocks cancellation
    through its entire dependency cone, including later gates on other pairs.
    """
    seen, plus = set(), set()
    mate, pending = {}, {}
    for i, (name, qs, _) in enumerate(ops):
        if name == "H" and qs[0] not in seen:
            plus.add(qs[0])
        else:
            if name == "CX" and qs[0] in plus and qs[1] not in seen:
                a, b = qs
                mate[a], mate[b] = b, a
                pending[a], pending[b] = deque(), deque()
            else:
                for q in qs:
                    if q in pending:
                        pending[q].append(i)
            plus.difference_update(qs)
        seen.update(qs)

    skip = set()
    ready = list(mate)
    while ready:
        q = ready.pop()
        left, right = pending[q], pending[mate[q]]
        if not left or not right:
            continue
        i, j = left[0], right[0]
        name, qs, params = ops[i]
        other, partners, other_params = ops[j]
        if i == j or tuple(mate.get(w) for w in qs) != partners:
            continue
        if (any(pending[w][0] != i for w in qs) or
                any(pending[w][0] != j for w in partners)):
            continue
        if not _conjugate_gates(name, params, other, other_params, len(qs)):
            continue
        skip.update((i, j))
        for w in qs + partners:
            pending[w].popleft()
        ready.extend(qs)
    return skip


def _fold_pauli_echoes(ops):
    """Expose inverse Clifford layers hidden by interleaved Pauli gates.

    Within a Clifford block the operator after each gate is P C, where C
    contains the non-Pauli gates and P = i**phase X**x Z**z. A new Clifford
    G replaces P by G P G†. Only C can be simplified independently.
    """
    from .gates import simplify_gate_ops

    paulis = {"X", "Y", "Z"}
    entanglers = {"CX", "CZ", "SWAP"}
    supported = paulis | entanglers | {"H", "S", "SDG", "I", "ID"}
    for clifford, run in groupby(ops, lambda op: op[0] in supported and not op[2]):
        if not clifford:
            yield from run
            continue
        block = list(run)
        if not any(g in paulis for g, _, _ in block):
            yield from block
            continue
        pairs = sum(g in entanglers for g, _, _ in block)
        if pairs < 2:
            yield from block
            continue
        bare = [op for op in block if op[0] not in paulis and op[0] not in ("ID", "I")]
        reduced = simplify_gate_ops(bare)
        if sum(g in entanglers for g, _, _ in reduced) >= pairs:
            yield from block
            continue

        x, z = Counter(), Counter()
        phase = 0
        for g, qs, _ in block:
            a, b = qs[0], qs[-1]
            if g in paulis:
                # Y = i X Z. A newly applied Z crosses the pending X.
                if g != "X":
                    phase += 2*x[a] + (g == "Y")
                    z[a] ^= 1
                if g != "Z":
                    x[a] ^= 1
            elif g == "H":
                phase += 2*x[a]*z[a]
                x[a], z[a] = z[a], x[a]
            elif g in ("S", "SDG"):
                phase += x[a] if g == "S" else -x[a]
                z[a] ^= x[a]
            elif g == "CX":
                x[b] ^= x[a]
                z[a] ^= z[b]
            elif g == "CZ":
                phase += 2*x[a]*x[b]
                z[a] ^= x[b]
                z[b] ^= x[a]
            elif g == "SWAP":
                x[a], x[b] = x[b], x[a]
                z[a], z[b] = z[b], z[a]

        yield from reduced
        # Execution order is right to left in P. Preserve the global phase
        # with ordinary gates on one existing wire (e.g. Y Z X = i I).
        yield from (("Z", (q,), ()) for q, bit in z.items() if bit)
        yield from (("X", (q,), ()) for q, bit in x.items() if bit)
        wire = block[0][1][0]
        for g in ("", "XZY", "XZXZ", "XYZ")[phase % 4]:
            yield g, (wire,), ()


def _groups(circuit, progress_cb, gate_cb, *, ranked=False):
    """Connected wire groups after the reversible readout has been removed."""
    ops = []
    steps = 0
    has_cz = False
    for name, qs, params, size in _gates(circuit):
        if len(set(qs)) != len(qs) or (params and not all(map(isfinite, params))):
            raise ValueError(f"Invalid gate {name} on wires {qs}")
        ops.append((name, qs, params))
        has_cz |= name == "CZ"
        steps += size
        if gate_cb:
            gate_cb(steps, circuit.primitive_count, name, qs, params)
        if progress_cb and (steps == circuit.primitive_count or steps % 256 == 0):
            progress_cb(steps, circuit.primitive_count)
    # Reuse the validated operations. Reopening the lazy source here would
    # expand every macro and evaluate every parameter a second time.
    if ranked and has_cz:
        ops = _cancel_cz(ops)
    # Fold before connectivity analysis so canceled pairs do not join
    # otherwise independent wires into a single dense sampling problem.
    if any(g in ("X", "Y", "Z") for g, _, _ in ops):
        ops = list(_fold_pauli_echoes(ops))
    # Group only the residual interactions. Keep both preparation gates
    # for each Bell pair, so every connected component has its original input.
    skip = _cancelled_mirror(ops)
    return _connected_groups(ops, skip)


def _connected_groups(ops, skip=()):
    """Map disjoint sets of interacting wires to their local gate indices."""
    parent = {}

    def find(q):
        parent.setdefault(q, q)
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for i, (_, qs, _) in enumerate(ops):
        if i not in skip:
            root = find(qs[0])
            for q in qs[1:]:
                parent[find(q)] = root
    indices = {}
    for q in sorted(parent):
        group = indices.setdefault(find(q), {})
        group[q] = len(group)
    if not indices:
        return [((), ())]
    if len(indices) == 1 and not skip:
        wires = tuple(next(iter(indices.values())))
        if wires == tuple(range(len(wires))):
            return [(wires, ops)]
    programs = {key: [] for key in indices}
    for i, (name, qs, params) in enumerate(ops):
        if i in skip:
            continue
        key = find(qs[0])
        local = indices[key]
        programs[key].append((name, tuple(local[q] for q in qs), params))
    return [(tuple(indices[key]), programs[key]) for key in indices]


@dataclass
class _Layout:
    sections: list
    num: int
    den: int
    low: int
    unit: int
    phases: int
    outputs: tuple
    fixed: int
    bound: int
    uniform_h: bool = False


def _uniform_h(ops):
    # An independent H|0> contributes the same 1/sqrt(2) to either digit.
    return len(ops) == 1 and ops[0][0] == "H"


def _layout(ops, n, budget):
    sections, num, den, fixed, outputs, imaginary = _sections(ops, n, budget)
    m = len(sections)
    low = m + sum(len(s.boundary) for s in sections)
    unit = 1 << (low + len(outputs))
    return _Layout(sections, num, den * factorial(m), low, unit,
                   m + 1 if imaginary else 1, outputs, fixed, sum(s.bound for s in sections),
                   _uniform_h(ops))


def _terms(layout):
    link = len(layout.sections)
    for j, section in enumerate(layout.sections):
        incoming = len(section.inputs)
        for src, word, a, b in _transitions(section):
            tag = (1 << j) | (((1 << incoming) - 1 - src) << (link - incoming))
            tag |= _gather(word, section.boundary) << link
            tag |= _gather(word & section.finished, layout.outputs) << layout.low
            if a:
                yield tag, a
            if b:
                yield tag + layout.unit, b
        link += len(section.boundary)


def _group_tag(i, radix):
    """Write a binary group index using only digits 0 and 1 in this radix."""
    tag = 0
    for bit in format(i, "b"):
        tag = tag * radix + int(bit)
    return tag


def _pack(layouts, budget, *, clock_bits=0):
    """Pack every independent component into the same power-of-three operand."""
    m = max(len(layout.sections) for layout in layouts)
    # For a readout of degree r, the group digits must each sum to 0 or r.
    # Thus all r transitions have the same group index. Radix m+1 prevents
    # carries. A lower degree cannot supply r ones, and group zero still
    # requires r distinct section tags. Higher degrees start in a later band.
    stride = (m + 1) ** (len(layouts) - 1).bit_length()
    band = stride * max(layout.unit * layout.phases for layout in layouts)
    bound = sum(layout.bound for layout in layouts)
    digit = (m * bound.bit_length() + 9) // 8
    # Leave the low clock bits free of transitions, even for tiny programs.
    band = max(band, (clock_bits + 8 * digit - 1) // (8 * digit))
    width = 8 * digit * (m + 1) * band
    # Guard the actual register width, without budgeting dense packing
    # buffers or decoded outcome tables. Integer arithmetic has its own scratch.
    _check(width // 8, budget)
    register = mpz(1)
    for i, layout in enumerate(layouts):
        group = _group_tag(i, m + 1)
        for tag, value in _terms(layout):
            shift = 8 * digit * (band + tag * stride + group)
            register -= mpz(value) << shift
    return register, width, 8 * digit, stride, band, m + 1


def _step_transitions(transitions, source, clock_bits):
    """Advance the address and every active row of a local operation once.

    Each P starts at or above bit ceil(width/3), so P**3 vanishes.
    The stepped row F = P/3 is the input to the second transition.
    """
    fields = [(clock_bits, source & ((1 << clock_bits) - 1))]
    for p, width in transitions:
        fields.append((width, p & ((mpz(1) << width) - 1)))
    address, *moved = step_fields(fields)
    digits = []
    for (p, width), first in zip(transitions, moved):
        shift = (width + 2)//3
        keep = (mpz(1) << (width - 2*shift)) - 1
        second = ((mpz(first) >> shift) & keep) * ((p >> shift) & keep)
        digits.append((1 + p + ((3*second) << (2*shift))) & ((mpz(1) << width) - 1))
    return address, digits


def _coupled_inverse(denominator, width, source, clock_bits):
    """One inverse supplies both the preceding clock digit and the path sum.

    D = 1 - P, with P zero modulo 2**clock_bits. For J = (3D)**-1,
    source * J is the preceding address in the low clock bits, while
    3J = 1 + P + P**2 + ... modulo 2**width. The series terminates
    because every transition shifts a coefficient into a higher band.
    """
    mask = (mpz(1) << clock_bits) - 1
    if width <= clock_bits or denominator & mask != 1:
        raise ValueError("Wid transition overlaps the clock")
    if width >= 6 and denominator & ((mpz(1) << ((width+2)//3)) - 1) == 1:
        address, (value,) = _step_transitions([(1-denominator, width)], source, clock_bits)
        return address, value
    modulus = mpz(1) << width
    jump = invert(3 * denominator, modulus)
    address = int((mpz(source) * (jump & mask)) & mask)
    return address, (3 * jump) & (modulus - 1)


class _Readout:
    """A view of terminal digits in the shared integer, with no amplitude cache."""

    @property
    def uniform_h(self):
        return self.layout.uniform_h

    def __init__(self, register, layout, offset, bits, stride):
        self.register = register
        self.layout = layout
        self.offset = offset + stride * ((1 << layout.low) - 1)
        self.bits = bits
        self.stride = stride
        self.sign = 1 << (bits - 1)
        self.mask = 2 * self.sign - 1
        self.total = None

    def _parts(self, code):
        layout = self.layout
        real = imag = 0
        for k in range(layout.phases):
            digit = self.offset + self.stride * ((code << layout.low) + k * layout.unit)
            # Include the previous digit's sign bit to undo a possible borrow.
            start = self.bits * digit - 1
            if isinstance(self.register, int):
                raw = (self.register >> start) & (2 * self.mask + 1)
            else:
                raw = int(self.register[start:start + self.bits + 1])
            val = (((raw >> 1) ^ self.sign) - self.sign) + (raw & 1)
            if k & 2:
                val = -val
            if k & 1:
                imag += val
            else:
                real += val
        return real, imag

    def _amplitude(self, code):
        real, imag = self._parts(code)
        return ratio(real * self.layout.num, imag * self.layout.num, self.layout.den)

    def strongest(self, limit):
        """Keep only the strongest local coefficients, ordered before float conversion."""
        ceiling = getattr(self, "ceiling", None)

        def candidates():
            at_ceiling = 0
            for code in range(1 << len(self.layout.outputs)):
                real, imag = self._parts(code)
                if real or imag:
                    mass = real * real + imag * imag
                    yield -mass, code, real, imag
                    if mass == ceiling:
                        at_ceiling += 1
                        if at_ceiling == limit:
                            return

        for mass, code, real, imag in nsmallest(limit, candidates()):
            yield mass, self.layout.fixed | _scatter(code, self.layout.outputs), real, imag

    def __getitem__(self, word):
        code = _gather(word, self.layout.outputs)
        if (self.layout.fixed | _scatter(code, self.layout.outputs)) != word:
            return 0j
        return self._amplitude(code)

    def items(self):
        for code in range(1 << len(self.layout.outputs)):
            amp = self._amplitude(code)
            if amp:
                yield self.layout.fixed | _scatter(code, self.layout.outputs), amp


class _DigitReadout(_Readout):
    """Extract a terminal coefficient of the formal inverse without packing P.

    A terminal tag selects each section once, with adjacent boundary words
    equal. All m! permutations of those terms have the same weight. Reading
    them in circuit order cancels that factorial in the denominator. For a
    requested word, follow only matrix entries ending at that word, adding
    the signed Gaussian integers before comparing squared magnitudes.
    """

    def __init__(self, ops, n, budget, progress):
        if n > 1:
            from .wid_interference import _schedule

            # Close each output as soon as its inputs are available. During
            # backward lookup the alternatives on a newly opened wire can then
            # rejoin at its known input before the next output branches. Keep
            # the original wire numbers and the gate order on every wire.
            stages = _schedule(n, ops, n, remap=False)
            if len(stages) > 1:
                ops = [op for _, gates, _, _ in stages for op in gates]
            del stages
        sections, num, den, fixed, outputs, _ = _sections(ops, n, None)
        self.layout = _Layout([], num, den, 0, 0, 0, outputs, fixed, 0, _uniform_h(ops))
        self.steps = [gate for section in sections for gate in section.gates]
        # With no collision each output has at most one contributing path.
        # Once K outputs attain the product bound no unseen word can beat them.
        self.ceiling = (prod(max(r*r + i*i for terms in rows.values() for _, r, i in terms)
                             for _, rows in self.steps) if len(sections) == 1 else None)
        self.total = None
        self.progress = progress
        self.budget = budget
        self.memo = OrderedDict()
        self.used = 0
        self.visits = 0

    def _parts(self, code):
        word = self.layout.fixed | _scatter(code, self.layout.outputs)
        # Explicit postorder traversal avoids the Python recursion limit.
        # A frame holds the next predecessor and the partial complex sum.
        stack = []
        t = len(self.steps)
        while True:
            self.visits += 1
            if self.progress and (self.visits == 1 or self.visits % 2048 == 0):
                self.progress(code, len(self.layout.outputs), self.visits)
            key = t, word
            saved = self.memo.get(key)
            if saved is not None:
                self.memo.move_to_end(key)
                x, y, _ = saved
            elif not t:
                x, y = int(word == 0), 0
            else:
                mask, rows = self.steps[t - 1]
                terms = rows.get(word & mask)
                if terms:
                    base = word & ~mask
                    stack.append((key, base, terms, 0, 0, 0))
                    t, word = t - 1, base | terms[0][0]
                    continue
                x = y = 0
            while stack:
                key, base, terms, j, a, b = stack.pop()
                _, r, i = terms[j]
                x, y = a + r*x - i*y, b + i*x + r*y
                j += 1
                if j < len(terms):
                    stack.append((key, base, terms, j, x, y))
                    t, word = key[0] - 1, base | terms[j][0]
                    break
                # Memoize only intermediate sums. Eviction causes recomputation,
                # never a change in amplitudes or a loss of interference.
                if stack and len(terms) > 1:
                    cost = 384 + (key[1].bit_length() + x.bit_length() + y.bit_length()) // 7
                    while self.memo and self.used + cost > self.budget:
                        self.used -= self.memo.popitem(last=False)[1][2]
                    if cost <= self.budget:
                        self.memo[key] = x, y, cost
                        self.used += cost
            else:
                return x, y

    def strongest(self, limit):
        # Size the reusable working set by the query, never the virtual width.
        self.budget = min(self.budget, max(1, len(self.steps)) * limit * 512)
        try:
            yield from super().strongest(limit)
        finally:
            self.memo.clear()
            self.used = 0


def _digit_factors(circuit, budget, progress, *, ranked=True):
    """Share one cache allowance among distinct programs, including repeated banks."""
    groups = _groups(circuit, None, None, ranked=ranked)
    programs = {}
    factors = []
    for wires, ops in groups:
        key = tuple(ops)
        if key not in programs:
            programs[key] = _DigitReadout(ops, len(wires), 0, progress)
        factors.append((wires, programs[key]))
    for digits in programs.values():
        digits.budget = budget // len(programs)
    return factors


def _ranked_inverse(circuit, budget, source, clock_bits, progress):
    """Read only the clock residue now. Higher digits remain lazy queries.

    Since P vanishes modulo 2**clock_bits, J = 1/(3*(1-P)) reduces to
    1/3 there. The terminal coefficients of 3J are extracted on demand.
    """
    modulus = mpz(1) << clock_bits
    address = int((mpz(source) * invert(3, modulus)) & (modulus - 1))
    return address, _digit_factors(circuit, budget, progress)


WID_LEADERS = 16
# Keep sparse coefficients until a bounded row table or path sampler is needed.
# The display limit is used only after the final joint draw.
_WORKING_TERMS = 4096


def _select_leaders(candidates, limit):
    """Rank by negative magnitude. Spread only a tie across the cutoff.

    Keeping the smallest integers in a flat band fixes all high bits to zero.
    Break that tie by distance to the nearest already retained word.
    A strictly stronger candidate always wins.
    """
    rows = sorted(candidates)
    if len(rows) <= limit:
        return rows
    cutoff = rows[limit - 1][0]
    if rows[limit][0] > cutoff:
        return rows[:limit]
    best = [row for row in rows[:limit] if row[0] < cutoff]
    tied = {row[1]: row for row in rows[len(best):] if row[0] == cutoff}
    distance = {w: min(((w ^ row[1]).bit_count() for row in best), default=None)
                for w in tied}
    while len(best) < limit:
        word = max(distance, key=distance.get) if best else next(iter(tied))
        best.append(tied.pop(word))
        del distance[word]
        for other, old in distance.items():
            d = (other ^ word).bit_count()
            if old is None or d < old:
                distance[other] = d
    return sorted(best)


def strongest_products(factors, n, limit):
    """Merge sorted probability products. Every discarded prefix already
    has at least limit better prefixes with the same possible continuations.
    Retain integer coefficients until final readout.
    """
    def products(prefix, local):
        weight, word, real, imag = prefix
        for mass, bits, a, b in local:
            yield -weight * mass, word | bits, real*a - imag*b, real*b + imag*a

    best = [(-1, 0, 1, 0)]
    num = den = 1
    uniform_bits = 0
    for wires, readout in factors:
        positions = tuple(n - q - 1 for q in reversed(wires))
        local = [(mass, _scatter(word, positions), a, b)
                 for mass, word, a, b in readout.strongest(limit)]
        # Both weights are negative for ascending heap order. For ties the
        # original wire order gives a reproducible choice of basis words.
        streams = (products(prefix, local) for prefix in best)
        best = list(islice(merge(*streams), limit))
        if n >= 2 * SCALE_BITS and readout.uniform_h:
            uniform_bits += 1
        else:
            num *= readout.layout.num
            den *= readout.layout.den
    if uniform_bits:
        scale = uniform_scale(uniform_bits) * num / den
        return [(word, wide.mpc(a, b) * scale) for _, word, a, b in best]
    return [(word, ratio(a * num, b * num, den)) for _, word, a, b in best]


def _row_threshold(n):
    """Occupancy at which a group may switch from sparse to coherent rows."""
    return min(_WORKING_TERMS + 1, max(512, 1 << n))


def _sparse_program_fits(layouts, refs):
    """Bound the joint support before allocating a wide transition integer."""
    bound = 1
    for wires, index in refs:
        # Count repeated groups separately. Permutations and diagonal gates
        # preserve the bound, and coincident destinations can only lower it.
        local = 1
        # Count reachable basis words, not paths. Many mixing gates may
        # contribute to the same word, even when section tags are enormous.
        capacity = 1 << len(wires)
        for section in layouts[index].sections:
            for _, _, columns in section.gates:
                local = min(capacity, local * max(map(len, columns)))
                if bound * local > _WORKING_TERMS:
                    return False
                if local == capacity:
                    break
            if local == capacity:
                break
        bound *= local
    return True


def _factor_program(circuit, budget, progress_cb, gate_cb, clock_bits, ranked, *, seeded=False):
    """Compile the transition polynomial, without inverting or reading it."""
    groups = _groups(circuit, progress_cb, gate_cb, ranked=ranked or seeded)
    keys = {}
    layouts = []
    refs = []
    for wires, ops in groups:
        key = tuple(ops)
        if key not in keys:
            if seeded:
                ops = _seeded_program(ops, len(wires))
                if ops is None:
                    return None
            keys[key] = len(layouts)
            layouts.append(_layout(ops, len(wires), budget))
        refs.append((wires, keys[key]))
    del groups, keys
    # A sparse ket can be much smaller than the section and phase tags in
    # the coupled integer. Use the oracle's exact sparse sums in that case.
    # Seeded archives already passed the per-group check in _seeded_program.
    if clock_bits and any(layout.unit * layout.phases > _WORKING_TERMS for layout in layouts):
        if seeded or _sparse_program_fits(layouts, refs):
            return None
    register, width, bits, stride, band, radix = _pack(layouts, budget, clock_bits=clock_bits)
    depths = [len(layout.sections) for layout in layouts]
    for layout in layouts:
        layout.sections.clear()

    def read(value):
        local = [_Readout(value, layout, depths[i] * (band + _group_tag(i, radix)), bits, stride)
                 for i, layout in enumerate(layouts)]
        return [(wires, local[i]) for wires, i in refs]

    return register, width, read


def jump_factors(circuit, budget, progress_cb=None, gate_cb=None, *, ranked=False):
    """One inverse for the circuit. Equivalent local programs share digits."""
    denominator, width, read = _factor_program(circuit, budget, progress_cb, gate_cb, 0, ranked)
    return read(invert(denominator, mpz(1) << width))


def coupled_factors(circuit, budget, source, clock_bits, *, ranked=False, progress=None,
                    seeded=False):
    """Jump the request and interference polynomial. Seeded replay needs the oracle's draw order."""
    if ranked:
        return _ranked_inverse(circuit, budget, source, clock_bits, progress)
    program = _factor_program(circuit, budget, None, None, clock_bits, ranked, seeded=seeded)
    if program is None:
        return None
    denominator, width, read = program
    address, value = _coupled_inverse(denominator, width, source, clock_bits)
    return address, read(value)


def _iter_products(factors, n):
    """Walk the Cartesian product without pooling the input iterators."""
    positions = [tuple(n - q - 1 for q in reversed(wires)) for wires, _ in factors]
    uniform = [n >= 2 * SCALE_BITS and digits.uniform_h for _, digits in factors]
    scale = uniform_scale(sum(uniform)) if any(uniform) else 1.
    # A stack also works for more independent groups than the recursion limit.
    stack = [(0, 1.+0j, factors[0][1].items())]
    while stack:
        depth = len(stack) - 1
        prefix, product, items = stack[-1]
        entry = next(items, None)
        if entry is None:
            stack.pop()
            continue
        word, value = entry
        word = prefix | _scatter(word, positions[depth])
        if not uniform[depth]:
            if abs(product) < PROMOTE or abs(value) < PROMOTE:
                product = wide.mpc(product)
            product *= value
        if len(stack) == len(factors):
            yield word, product * scale
        else:
            stack.append((word, product, factors[depth+1][1].items()))


def jump_amplitudes(circuit, n, budget, progress_cb=None, gate_cb=None):
    """Explicit full dictionary for callers that request all populated words."""
    factors = jump_factors(circuit, budget, progress_cb, gate_cb)
    values = {}
    for word, value in _iter_products(factors, n):
        _check((len(values) + 1) * (128 + (n + 7) // 8), budget)
        values[word] = value
    return values


def _final_rotations(ops, n):
    """Move only local gates past operations on disjoint wires."""
    last = [-1] * n
    for i, (_, qs, _) in enumerate(ops):
        if len(qs) > 1:
            for q in qs:
                last[q] = i
    prefix, tail = [], []
    for i, op in enumerate(ops):
        qs = op[1]
        (tail if len(qs) == 1 and i > last[qs[0]] else prefix).append(op)
    return prefix, tail


def _local_basis(n, tail):
    matrices = np.tile(np.eye(2, dtype=complex), (n, 1, 1))
    for name, (q,), params in tail:
        matrices[q] = gate_1q(name, params).reshape(2, 2) @ matrices[q]
    return matrices


def _bits_for_words(words, n):
    if not n:
        return np.empty((len(words), 0), np.uint8)
    stride = (n + 7) // 8
    raw = b"".join(w.to_bytes(stride, "big") for w in words)
    return np.unpackbits(np.frombuffer(raw, np.uint8).reshape(len(words), stride), axis=1)[:, -n:]


class _FinalBasis:
    """Conditional draws from an exact sparse input followed by local rotations.

    Columns with equal unmeasured suffixes interfere before each draw.
    The number of columns never increases, even for full output support.
    """

    def __init__(self, n, tail, state, num, den):
        self.initial = np.array([complex(x*num/den, y*num/den) for x, y in state.values()])
        keys = list(state)
        self.steps = []
        for q, u in enumerate(_local_basis(n, tail)):
            mask = 1 << (n - 1 - q)
            old = {key: i for i, key in enumerate(keys)}
            keys = sorted({key & (mask - 1) for key in keys})
            zero = np.array([old.get(key, len(old)) for key in keys])
            one = np.array([old.get(key | mask, len(old)) for key in keys])
            self.steps.append((zero, one, u))

    def draw(self, rng, first):
        # Bound the temporary complex arrays when both axes are wide.
        batch = max(1, (1 << 18) // len(self.initial))
        if len(first) > batch:
            chunks = (self.draw(rng, first[i:i+batch]) for i in range(0, len(first), batch))
            bits, amps = zip(*chunks)
            return np.concatenate(bits), np.concatenate(amps)
        bits = np.empty((len(first), len(self.steps)), np.uint8)
        values = np.broadcast_to(self.initial, (len(first), len(self.initial)))
        scale = Product(len(first))
        for q, (iz, io, u) in enumerate(self.steps):
            source = np.empty((len(values), values.shape[1] + 1), complex)
            source[:, :-1] = values
            source[:, -1] = 0
            a, b = source[:, iz], source[:, io]
            zero = u[0, 0]*a + u[0, 1]*b
            one = u[1, 0]*a + u[1, 1]*b
            p0 = (np.abs(zero)**2).sum(axis=1)
            p1 = (np.abs(one)**2).sum(axis=1)
            uniform = first if q == 0 else rng.random(len(first))
            selected = uniform >= p0 / (p0 + p1)
            bits[:, q] = selected
            values = np.where(selected[:, None], one, zero)
            norm = np.sqrt(np.where(selected, p1, p0))
            values /= norm[:, None]
            scale.multiply(norm)
        return bits, values[:, 0] * scale.result()


@lru_cache(maxsize=256)
def _path_transition(name, params, arity):
    """Column-wise importance proposal with support on every nonzero transition."""
    columns, a, b = _matrix(name, params, arity)
    table = np.zeros((len(columns), len(columns)), complex)
    for src, column in enumerate(columns):
        for dst, x, y in column:
            table[src, dst] = complex(x*a/b, y*a/b)
    mass = np.abs(table)
    total = mass.sum(axis=1)
    phase = np.divide(table, mass, out=np.zeros_like(table), where=mass != 0)
    if all(len(column) == 1 for column in columns):
        return mass.argmax(axis=1), phase, None
    return (mass / total[:, None]).cumsum(axis=1)[:, :-1], phase, np.log(total)


# Coalesce more paths when they fit. This is shared across groups and does
# not grow with the width of the circuit, shot count or number of winners.
_ROW_BYTES = 256 << 20


def _mix_rows(table, ops, n, progress=None):
    """Vectorized version of the sparse transition sum over binary columns."""
    pos = 0
    while pos < len(ops):
        if progress:
            progress("gates", pos, len(ops), pos, len(ops))
        name, qs, params = ops[pos]
        pos += 1
        if len(qs) == 1:
            # Fuse up to four adjacent local gates. Each tile sees the
            # same small unitary, so a layer needs fewer memory passes.
            u = _local_unitary(name, params, 2)
            last = qs[0]
            while pos < len(ops) and len(u) < 16 and ops[pos][1] == (last + 1,):
                g, _, p = ops[pos]
                u = np.kron(u, _local_unitary(g, p, 2))
                last += 1
                pos += 1
            u = u.astype(table.dtype, copy=False)
            stride = 1 << (n - 1 - last)
            view = table.reshape(-1, len(u), stride)
            columns = min(stride, (1 << 17) // len(u))
            batch = (1 << 17) // (len(u) * columns)
            for j in range(0, len(view), batch):
                block = view[j:j+batch]
                if stride == 1:
                    block[:, :, 0] = block[:, :, 0] @ u.T
                else:
                    for k in range(0, stride, columns):
                        tile = block[:, :, k:k+columns]
                        tile[:] = u @ tile
            continue
        columns, a, b = _matrix(name, params, len(qs))
        rows = []
        for code in range(len(columns)):
            key = [slice(None)] * table.ndim
            for k, q in enumerate(reversed(qs)):
                key[q - n] = (code >> k) & 1
            rows.append(table[tuple(key)])
        # Diagonal transitions need no second copy of the coefficients.
        if all(len(col) == 1 and col[0][0] == i for i, col in enumerate(columns)):
            for row, ((_, x, y),) in zip(rows, columns):
                z = complex(x*a/b, y*a/b)
                if z != 1:
                    row *= z
            continue
        if name in ("CX", "CCX", "SWAP", "CSWAP"):
            # These permutations consist of disjoint swaps. Leave fixed
            # points in place and exchange the other rows a tile at a time.
            for src, ((dst, _, _),) in enumerate(columns):
                if src < dst:
                    with np.nditer((rows[src], rows[dst]), flags=["external_loop", "buffered"],
                                   op_flags=[["readwrite"], ["readwrite"]],
                                   buffersize=1 << 16) as tiles:
                        for left, right in tiles:
                            left[:], right[:] = right, left.copy()
            continue
        merged = [None] * len(columns)
        for src, col in enumerate(columns):
            for dst, x, y in col:
                term = rows[src] * complex(x*a/b, y*a/b)
                if merged[dst] is None:
                    merged[dst] = term
                else:
                    merged[dst] += term
        for dest, value in zip(rows, merged):
            dest[...] = value


def _draw_indices(cdf, uniforms):
    """Keep a rounded upper endpoint inside the last nonempty interval."""
    thresholds = np.minimum(uniforms * cdf[-1], np.nextafter(cdf[-1], 0.))
    return np.searchsorted(cdf, thresholds, side="right")


def _draw_columns(rows, uniforms):
    cdf = np.cumsum(np.abs(rows)**2, axis=1)
    cdf /= cdf[:, -1:]
    return (cdf <= uniforms[:, None]).sum(axis=1)


class _CoherentRows:
    """Keep a bounded group's intermediate coefficients until readout.

    Sum over the last six wires to sample a row. Their final local gates
    preserve that sum, so apply those gates only to rows actually sampled.
    A dense group can need all its intermediate coefficients. Plan the
    cache before allocating it and never form a joint table across groups.
    """

    def __init__(self, n, state, num, den, remaining, tail, dtype):
        self.n = n
        self.low = min(6, n)
        self.rows = np.zeros((1 << (n - self.low), 1 << self.low), dtype)
        self.rows.ravel()[list(state)] = [complex(x*num/den, y*num/den) for x, y in state.values()]
        self.deferred = []
        early = list(remaining)
        for op in tail:
            (self.deferred if op[1][0] >= n - self.low else early).append(op)
        _mix_rows(self.rows.reshape((1,) + (2,)*n), early, n)
        r, i = self.rows.real, self.rows.imag
        # Even with single-precision intermediates, accumulate probability
        # in double precision so small intervals stay selectable.
        self.cdf = np.cumsum(np.einsum('ij,ij->i', r, r, dtype=float)
                             + np.einsum('ij,ij->i', i, i, dtype=float))

    def leaders(self, limit):
        """Finish every row in bounded batches without disturbing the shot cache."""
        from .wid_interference import _block_leaders

        def blocks():
            stride = 65536 >> self.low
            for start in range(0, len(self.rows), stride):
                rows = self.rows[start:start+stride]
                if self.deferred:
                    rows = rows.copy()
                    _mix_rows(rows.reshape((-1,) + (2,)*self.low), self.deferred, self.n)
                yield start << self.low, rows.ravel()

        words, amps = _block_leaders(blocks(), limit)
        return _bits_for_words(words, self.n), amps

    def draw(self, rng, first):
        thresholds = np.minimum(first * self.cdf[-1], np.nextafter(self.cdf[-1], 0.))
        rows = np.searchsorted(self.cdf, thresholds, side="right")
        which, index = np.unique(rows, return_inverse=True)
        active = self.rows[which].astype(complex, copy=False)
        _mix_rows(active.reshape((-1,) + (2,)*self.low), self.deferred, self.n)
        start = np.where(rows, self.cdf[rows - 1], 0.)
        residual = np.minimum((thresholds - start) / (self.cdf[rows] - start),
                              np.nextafter(1., 0.))
        columns = _draw_columns(active[index], residual)
        words = (rows << self.low) | columns
        bits = (words[:, None] >> np.arange(self.n - 1, -1, -1)) & 1
        values = active[index, columns]
        if self.rows.dtype == np.complex64:
            # Correct roundoff using the full group's norm, before ranking.
            values /= np.sqrt(self.cdf[-1])
        return bits.astype(np.uint8), values


def _cone_marginals(ops, paths, transfer, budget):
    """Replace uniform marginals on disjoint input cones with their gate probabilities.

    If deleting the selected columns leaves distinct path words, the remaining
    columns are orthogonal. A balanced final transfer then makes the joint
    marginal on the deleted columns uniform, independently of path phases.
    """
    n = paths.shape[1]
    # Use at most one MiB of coefficients per cone. Reserve room for mixing.
    limit = min(16, (budget // (8 * 16)).bit_length() - 1)
    if not ops or n <= 8 or limit < 1:
        return []
    cones = [1 << i for i in range(n)]
    neighbours = [set() for _ in range(n)]
    for _, qs, _ in ops:
        mask = 0
        for q in qs:
            mask |= cones[q]
        for q in qs:
            cones[q] = mask
            if len(qs) > 1:
                neighbours[q].update(qs)
    eligible = {q for q in range(n) if cones[q].bit_count() <= limit
                and abs(abs(transfer[q, 0, 0])**2 - .5) < 1e-12}
    used, selected, results = 0, set(), []
    for root in sorted(eligible, key=lambda q: (cones[q].bit_count(), q)):
        if used & cones[root]:
            continue
        active, targets, queue = 0, [], [root]
        for q in queue:
            if len(targets) == 8 or len(selected) + len(targets) >= n - 8:
                break
            if used & cones[q] or (active | cones[q]).bit_count() > limit:
                continue
            targets.append(q)
            active |= cones[q]
            queue.extend(sorted((neighbours[q] & eligible) - set(queue)))
        if not targets:
            break
        # Run exactly the gates in the backward cone, in the original order.
        live = sum(1 << q for q in targets)
        wires = targets + sorted(set(_positions(active)) - set(targets))
        local = {wire: j for j, wire in enumerate(wires)}
        gates = []
        for name, qs, params in reversed(ops):
            mask = sum(1 << q for q in qs)
            if live & mask:
                live |= mask
                gates.append((name, tuple(local[q] for q in qs), params))
        ket = np.zeros((1,) + (2,) * len(wires), complex)
        ket.flat[0] = 1
        _mix_rows(ket, gates[::-1], len(wires))
        table = ket.reshape(1 << len(targets), -1)
        mass = np.sum(np.abs(table)**2, axis=1)
        del ket, table
        mass /= mass.sum()
        if np.ptp(mass) < 1e-13:
            continue
        selected.update(targets)
        results.append((targets, mass))
        used |= active
    if results:
        rest = sorted(set(range(n)) - selected)
        keys = np.packbits(paths[:, rest], axis=1)
        if len(np.unique(keys, axis=0)) != len(paths):
            return []
    return results


class _PathPopulation:
    """Importance-sampled paths for a group too wide for exact sparse evolution.

    Draw through the entire transition support. At each step U[y,x]/p(y|x)
    gives a complex path weight. Sum paths sharing an endpoint before taking
    magnitudes. Normalizing this finite sample is approximate.
    """

    def __init__(self, n, state, remaining, tail, *, program=(), budget=0):
        self.n = n
        self.program, self.budget = program, budget
        self.marginals = []
        self.words = _bits_for_words(state, n)
        width = max(abs(t).bit_length() for z in state.values() for t in z)
        amplitudes = np.array([complex(x / (1 << width), y / (1 << width))
                               for x, y in state.values()])
        absolute = np.abs(amplitudes)
        self.cdf = np.cumsum(absolute / absolute.sum())
        self.phase = np.divide(amplitudes, absolute, out=np.zeros_like(amplitudes),
                               where=absolute > 0)
        self.ops = [(qs, *_path_transition(g, params, len(qs))) for g, qs, params in remaining]
        self.tail = _local_basis(n, tail)
        self.population = None

    def _paths(self, rng, first):
        count = len(first)
        index = _draw_indices(self.cdf, first)
        bits = self.words[index].T.copy()
        phase = self.phase[index]
        logs = np.zeros(count)
        for qs, table, phases, scale in self.ops:
            code = bits[qs[0]].copy()
            for q in qs[1:]:
                code = (code << 1) | bits[q]
            if scale is None:
                dst = table[code]
            else:
                u = rng.random(count)
                dst = (u >= table[code, 0]).astype(np.uint8)
                for j in range(1, table.shape[1]):
                    dst += u >= table[code, j]
                logs += scale[code]
            phase *= phases[code, dst]
            for shift, q in enumerate(reversed(qs)):
                bits[q] = (dst >> shift) & 1
        paths, phase, transfer = _overlap_basis(bits.T, phase, self.tail, rng)
        packed = np.packbits(paths, axis=1)
        unique, inv = np.unique(packed, axis=0, return_inverse=True)
        coeff = np.zeros(len(unique), complex)
        np.add.at(coeff, inv.reshape(-1), phase * np.exp(logs - logs.max()))
        norm = np.linalg.norm(coeff)
        if not norm:
            raise FloatingPointError("The sampled Wid paths canceled. Increase the number of draws.")
        nonzero = coeff != 0
        return (np.unpackbits(unique[nonzero], axis=1, count=self.n),
                coeff[nonzero] / norm, transfer)

    def _proposals(self, rng, first, *, distinct=False):
        # Use one coherent estimate across output batches. A final short
        # batch must not change a word's amplitude or produce a spurious peak.
        if self.population is None:
            initial = first if len(first) >= 256 else np.r_[first, rng.random(256 - len(first))]
            self.population = self._paths(rng, initial)
            paths, _, transfer = self.population
            self.marginals = _cone_marginals(self.program, paths, transfer, self.budget)
            self.program = ()
        paths, coeff, transfer = self.population
        # Leave a small set of mixed outputs open when scoring a proposal.
        # The conditional vectors contain *all* their amplitudes. Resample
        # only the marginal, then draw the remaining bits independently.
        # Resampling completed words would clone them even on broad circuits.
        p0 = np.abs(transfer[:, 0, :])**2
        balance = np.mean(paths, axis=0)
        spread = p0[:, 0] * p0[:, 1] * balance * (1 - balance)
        for targets, _ in self.marginals:
            spread[targets] = -1
        k = min(8, self.n)
        order = np.argsort(-spread, kind="stable")
        last, prefix = order[:k], order[k:]
        codes = paths[:, last] @ (1 << np.arange(k - 1, -1, -1))
        order = codes.argsort(kind="stable")
        paths, coeff, codes = paths[order], coeff[order], codes[order]
        gates = transfer[last]
        paths = paths[:, prefix]
        cdf = np.cumsum(np.abs(coeff)**2)
        proposals = max(256, len(first) + len(first)//4)
        chosen = _draw_indices(cdf, rng.random(proposals))
        bits = (rng.random((proposals, len(prefix))) >=
                p0[prefix, paths[chosen]]).astype(np.uint8)
        if self.marginals:
            location = {q: j for j, q in enumerate(prefix)}
            correction = Product(proposals)
            for targets, mass in self.marginals:
                indices = _draw_indices(mass.cumsum(), rng.random(proposals))
                bits[:, [location[q] for q in targets]] = (
                    indices[:, None] >> np.arange(len(targets) - 1, -1, -1)) & 1
                correction.multiply(np.sqrt(mass[indices] * len(mass)))
        if distinct:
            # Repeated prefixes have identical conditional vectors. Keep
            # multiplicities only for the separate Born sampling path.
            unique = (np.unique(np.packbits(bits, axis=1), axis=0, return_index=True)[1]
                      if len(prefix) else np.array([0]))
            bits = bits[unique]
        conditional, scale, ratios = _condition_paths(
            paths, coeff, transfer[prefix], bits, codes, 1 << k)
        if self.marginals:
            # Both the proposal and the target changed by p(s)/2^-|s|.
            # Their ratio is unchanged. Amplitudes get its positive square root.
            factors = correction.result()
            scale = scale * (factors[unique] if distinct else factors)
        return prefix, last, bits, gates, conditional, scale, ratios

    @staticmethod
    def _rotate_columns(rows, gates):
        for i, u in enumerate(gates):
            view = rows.reshape(-1, 2, 1 << (len(gates) - 1 - i))
            a, b = view[:, 0], view[:, 1]
            zero = u[0, 0]*a + u[0, 1]*b
            b[:] = u[1, 0]*a + u[1, 1]*b
            a[:] = zero

    def candidate_blocks(self, rng, first, limit):
        """Rank every completion of the sampled prefixes, within this path estimate."""
        prefix, last, bits, gates, conditional, scale, _ = self._proposals(
            rng, first, distinct=True)
        for start in range(0, len(bits), 128):
            rows = conditional[start:start+128]
            self._rotate_columns(rows, gates)
            factors = scale[start:start+len(rows)]
            # Compare rows on the same scale, also for very wide registers.
            if factors.dtype == object:
                peak = max(factors)
                if not peak:
                    continue
                factors = np.array([float(x / peak) for x in factors])
            mag = (np.abs(rows) * factors[:, None]).ravel()
            keep = min(limit, len(mag))
            idx = np.argpartition(mag, -keep)[-keep:]
            r, c = np.divmod(idx[mag[idx] > 0], rows.shape[1])
            if not len(r):
                continue
            result = np.empty((len(r), self.n), np.uint8)
            result[:, prefix] = bits[start+r]
            result[:, last] = (c[:, None] >> np.arange(len(last)-1, -1, -1)) & 1
            yield result, rows[r, c] * scale[start+r]

    def draw(self, rng, first):
        prefix, last, bits, gates, conditional, scale, ratios = self._proposals(rng, first)
        cumulative = np.cumsum(ratios)
        total = cumulative[-1]
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("The sampled Wid outputs have zero mass. Increase the number of draws.")
        positions = (rng.random() + np.arange(len(first))) * (total / len(first))
        keep = np.searchsorted(cumulative, np.minimum(positions, np.nextafter(total, 0.)),
                               side="right")
        rng.shuffle(keep)
        rows = conditional[keep]
        del conditional
        self._rotate_columns(rows, gates)
        columns = _draw_columns(rows, rng.random(len(rows)))
        result = np.empty((len(rows), self.n), np.uint8)
        result[:, prefix] = bits[keep]
        result[:, last] = (columns[:, None] >> np.arange(len(last) - 1, -1, -1)) & 1
        return result, rows[np.arange(len(rows)), columns] * scale[keep]


def _overlap_basis(paths, coeff, tail, rng):
    """Choose a common terminal basis when distinct paths barely overlap.

    Insert H H = I on varying wires whose current transfer is nearly a
    permutation. A sampled Fourier coefficient carries its transition phase.
    The inverse H stays in the coherent sum, so each proposal can be scored
    by many paths. Do not rotate bits shared by all the paths.
    """
    if len(paths) < 2:
        return paths, coeff, tail
    p = np.abs(tail[:, 0, 0])**2
    varying = np.any(paths != paths[:1], axis=0)
    imbalance = (2*p - 1)**2
    # Per wire, 2 * (p² + (1-p)²) measures concentration relative to a
    # balanced transition. Use its log product to estimate loss of overlap.
    pressure = np.log1p(imbalance) * varying
    if pressure.sum() <= np.log(len(paths)):
        return paths, coeff, tail
    order = np.argsort(-pressure, kind="stable")
    remaining = pressure.sum() - np.cumsum(pressure[order])
    target = .5 * np.log(len(paths))
    cols = order[:1 + np.argmax(remaining <= target)]
    basis = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    transition = basis @ tail[cols]
    # Every column of a 2x2 unitary has the same L1 norm.
    absolute = np.abs(transition)
    p0 = absolute[:, 0] / absolute.sum(axis=1)
    prev = paths[:, cols]
    bits = (rng.random(prev.shape) >= p0[np.arange(len(cols)), prev]).astype(np.uint8)
    entry = transition[np.arange(len(cols)), bits, prev]
    phase = np.prod(entry / np.abs(entry), axis=1)
    paths = paths.copy()
    paths[:, cols] = bits
    tail = tail.copy()
    tail[cols] = basis
    return paths, coeff * phase, tail


def _condition_paths(paths, coeff, matrices, outputs, codes, width):
    """Compute the sampled coherent sum and its proposal ratio in small tiles.

    Input paths are sorted by the codes of their still unmeasured bits.
    Return each row's scale separately to keep conditional probabilities
    usable when the squared amplitude would underflow.

    For binary x,y, log(U[y,x]) has constant, x, y and xy coefficients.
    Evaluate those terms for entire batches. An exact zero is a forbidden
    transition and is masked explicitly.
    """
    a = paths.astype(float)
    columns, starts = np.unique(codes, return_index=True)
    amps = np.zeros((len(outputs), width), complex)
    scale = np.empty(len(outputs))
    ratios = np.empty(len(outputs))
    zero = matrices == 0
    entries = np.log(np.where(zero, 1.+0j, matrices))
    # Extract the common 2^(-b/2) of balanced gates before summing logs.
    # This also avoids accumulating thousands of rounded log(1/sqrt(2))s.
    balanced = 0
    if len(matrices) >= 2 * SCALE_BITS:
        flat = (np.abs(np.abs(matrices) - np.sqrt(.5)) <= np.finfo(float).eps).all(axis=(1, 2))
        balanced = int(flat.sum())
        entries.real[flat] = 0.

    def terms(matrix):
        fixed = matrix[:, 0, 0]
        x = matrix[:, 0, 1] - fixed
        y = matrix[:, 1, 0] - fixed
        xy = matrix[:, 1, 1] - fixed - x - y
        return fixed.sum() + a @ x, y, (a * xy).T.copy()

    base, linear, pair = terms(entries)
    real, imag = pair.real.copy(), pair.imag.copy()
    forbidden = terms(zero.astype(float)) if zero.any() else None
    for start in range(0, len(outputs), 128):
        sl = slice(start, start + 128)
        bits = outputs[sl].astype(float)
        log = base[None, :] + (bits @ linear)[:, None]
        log.real += bits @ real
        log.imag += bits @ imag
        if forbidden is not None:
            c, b, cross = forbidden
            log[c[None, :] + (bits @ b)[:, None] + bits @ cross > 0] = -np.inf
        peak = log.real.max(axis=1)
        contributions = np.exp(log - peak[:, None]) * coeff
        # Paths with the same unmeasured word interfere. Distinct
        # unmeasured words are orthogonal and contribute their squared norms.
        values = np.add.reduceat(contributions, starts, axis=1)
        amps[sl, columns] = values
        scale[sl] = peak
        ratios[sl] = (np.abs(values)**2).sum(axis=1) / (np.abs(contributions)**2).sum(axis=1)
    if np.any(scale - balanced * (.5 * np.log(2.)) < -SCALE_BITS * np.log(2.)):
        common = uniform_scale(balanced)
        scale = np.array([common * wide.exp(float(x)) for x in scale], dtype=object)
    else:
        scale = np.exp(scale) * 2.**(-balanced/2)
    return amps, scale, ratios


def _fold_phase_echo(ops, n):
    """Resolve separable phases between two full Hadamard layers.

    Read affine wire values backwards as parities of the output bits. The
    phase polynomial is modulo eight, so the XOR expansion stops at degree
    three. Only replace the circuit if every cross term cancels.
    """
    if not n or len(ops) < 2*n:
        return ops
    for layer in (ops[:n], ops[-n:]):
        if any(g != "H" for g, _, _ in layer) or len({qs[0] for _, qs, _ in layer}) != n:
            return ops
    masks = [1 << i for i in range(n)]
    constant = 1 << n
    angles = {"T": 1, "TDG": -1, "S": 2, "SDG": -2, "Z": 4}
    angles_by_mask = Counter()

    def add(mask, k):
        if mask & constant:
            angles_by_mask[0] += k
            k = -k
            mask ^= constant
        if mask:
            angles_by_mask[mask] += k

    for name, qs, _ in reversed(ops[n:-n]):
        a, b = qs[0], qs[-1]
        if name in angles:
            add(masks[a], angles[name])
        elif name == "X":
            masks[a] ^= constant
        elif name == "CX":
            masks[b] ^= masks[a]
        elif name == "SWAP":
            masks[a], masks[b] = masks[b], masks[a]
        elif name == "CZ":
            # 4xy = 2(x + y - (x XOR y)).
            add(masks[a], 2)
            add(masks[b], 2)
            add(masks[a] ^ masks[b], -2)
        else:
            return ops

    polynomial = Counter()
    for mask, angle in angles_by_mask.items():
        if not mask or angle % 8 == 0:
            continue
        bits = tuple(_positions(mask))
        for degree, multiplier in ((1, 1), (2, -2), (3, 4)):
            value = (angle * multiplier) % 8
            if value:
                # Abandon the rewrite if expansion would dwarf the circuit.
                if comb(len(bits), degree) > max(len(ops), _WORKING_TERMS):
                    return ops
                for term in combinations(bits, degree):
                    polynomial[term] += value
    if any(k % 8 for term, k in polynomial.items() if len(term) > 1):
        return ops

    reduced = []

    def phase(q, k):
        for mask, gate in ((4, "Z"), (2, "S"), (1, "T")):
            if k & mask:
                reduced.append((gate, (q,), ()))

    # Apply the global phase to a known |1> before preparing any outputs.
    if angles_by_mask[0] % 8:
        reduced.append(("X", (0,), ()))
        phase(0, angles_by_mask[0])
        reduced.append(("X", (0,), ()))
    for q in range(n):
        k = polynomial[q,] % 8
        if k == 4:
            reduced.append(("X", (q,), ()))
        elif k:
            reduced.append(("H", (q,), ()))
            phase(q, k)
            reduced.append(("H", (q,), ()))
    return reduced


def _reduce_operations(ops):
    """Remove inverse pairs before sampling any intermediate circuit paths."""
    from .gates import extract_gate_ops_ccx, simplify_gate_ops

    # The gate simplifier recognizes Toffoli kickback in primitive form.
    # Keep rotations out of its modulo-2π rules, which can change global phase.
    if all(not p for _, _, p in ops):
        expanded = [ins for op in ops for ins in
                    (extract_gate_ops_ccx(*op[1]) if op[0] == "CCX" else (op,))]
        reduced = simplify_gate_ops(expanded)
        if len(reduced) < len(ops):
            ops = reduced

    return _cancel_inverses(ops)


def _cancel_inverses(ops, rounding=0.):
    """Pair inverses separated only by operations on disjoint wires.

    Check the full complex product including global phase. For a rounded
    echo the sum of Frobenius residuals bounds the state error by the
    triangle inequality. Only the approximate sampler allows that budget.
    """
    rotations = {"RX", "RY", "RZ", "P"}
    if not any(g == "U" or g in rotations for g, _, _ in ops):
        return ops
    live = {}
    on_wire = {}
    inv = {"CX", "CZ", "SWAP", "CCX", "CSWAP", "H", "X", "Y", "Z"}
    for i, op in enumerate(ops):
        name, qs, params = op
        stacks = [on_wire.setdefault(q, []) for q in qs]
        if stacks[0]:
            prev = stacks[0][-1]
            if live[prev][:2] == op[:2] and all(s and s[-1] == prev for s in stacks):
                cancel = name in inv
                if name in rotations:
                    # Match the actual angles. A 2π spin rotation can change
                    # the sign even though the measurement probabilities agree.
                    cancel = params[0] == -live[prev][2][0]
                elif name == "U":
                    theta, phi, lam = live[prev][2]
                    cancel = params == (-theta, -lam, -phi)
                    if not cancel and rounding:
                        left = _local_unitary(name, live[prev][2], 2)
                        right = _local_unitary(name, params, 2)
                        residual = np.linalg.norm(right @ left - np.eye(2))
                        if residual <= rounding:
                            rounding -= residual
                            cancel = True
                if cancel:
                    del live[prev]
                    for s in stacks:
                        s.pop()
                    continue
        live[i] = op
        for s in stacks:
            s.append(i)
    return list(live.values())


@lru_cache(maxsize=256)
def _local_unitary(name, params, size):
    if name == "_UNITARY":
        return np.asarray(params, complex).reshape(size, size)
    gate = gate_1q if size == 2 else gate_2q
    return gate(name, params).reshape(size, size)


class _PairedOutputs:
    """Draw independent *pairs* when matched gates preserve that factorization."""

    def __init__(self, pairs, states):
        self.pairs = pairs
        self.values = states.reshape(len(pairs), 4)
        self.cdf = np.cumsum(np.abs(self.values)**2, axis=1)

    def draw(self, rng, first):
        bits = np.empty((len(first), 2*len(self.pairs)), np.uint8)
        amplitudes = Product(len(first))
        for i, (a, b) in enumerate(self.pairs):
            u = first if not i else rng.random(len(first))
            word = _draw_indices(self.cdf[i], u)
            bits[:, a], bits[:, b] = word >> 1, word & 1
            amplitudes.multiply(self.values[i, word])
        return bits, amplitudes.result()


def _paired_outputs(n, ops):
    """Evolve a product of Bell pairs if every paired update stays separable.

    Opposite sides act on disjoint wires. Combine their operations before
    checking whether the two affected pairs separate again. A failed check
    abandons the optimization without dropping any component.
    """
    m = n // 2
    if (n % 2 or len(ops) < n or any(g != "H" for g, _, _ in ops[:m]) or
            any(g != "CX" for g, _, _ in ops[m:n])):
        return None
    pairs = [qs for _, qs, _ in ops[m:n]]
    location = {q: (i, side) for i, pair in enumerate(pairs) for side, q in enumerate(pair)}
    if len(location) != n or {q[0] for q in pairs} != {qs[0] for _, qs, _ in ops[:m]}:
        return None
    sides = [[], []]
    readout = []
    for name, qs, params in ops[n:]:
        i, a = location[qs[0]]
        j, b = location[qs[-1]]
        if len(qs) > 2:
            return None
        if i == j and (readout or a != b):
            readout.append((name, qs, params))
        elif readout or a != b:
            return None
        else:
            sides[a].append((name, params, i, j))

    states = np.tile(np.eye(2, dtype=complex) / np.sqrt(2), (m, 1, 1))

    def updates(side):
        for name, params, i, j in sides[side]:
            if i != j:
                yield (i, j), _local_unitary(name, params, 4)
            else:
                u = _local_unitary(name, params, 2)
                states[i] = states[i] @ u.T if side else u @ states[i]
        yield None, None

    for (left, u), (right, v) in zip(updates(0), updates(1)):
        if left != right:
            return None
        if left is None:
            break
        i, j = left
        combined = u @ np.kron(states[i], states[j]) @ v.T
        cross = combined.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
        row, col = divmod(np.abs(cross).argmax(), 4)
        x, y = cross[:, col], cross[row] / cross[row, col]
        if np.max(np.abs(cross - np.outer(x, y))) > 32 * np.finfo(float).eps:
            return None
        states[i] = (x / np.linalg.norm(x)).reshape(2, 2)
        states[j] = (y / np.linalg.norm(y)).reshape(2, 2)

    for name, qs, params in readout:
        i, side = location[qs[0]]
        if len(qs) == 1:
            u = _local_unitary(name, params, 2)
            states[i] = states[i] @ u.T if side else u @ states[i]
        else:
            u = _local_unitary(name, params, 4)
            target = states[i].T if side else states[i]
            target[:] = (u @ target.ravel()).reshape(2, 2)
    return _PairedOutputs(pairs, states)


# In a mirrored circuit the middle rotations can be much sparser in the
# Pauli basis than the state is in the computational basis.
_ECHO_TERMS = 16384
_PAULIS = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]],
                    [[1, 0], [0, -1]], [[0, -1], [1, 0]]], complex)


def _echo_parts(ops, n):
    """Recognize basis preparation followed by V, local D and exactly V†."""
    initial = start = 0
    while start < len(ops) and ops[start][0] == "X":
        initial ^= 1 << (n - 1 - ops[start][1][0])
        start += 1
    end = len(ops)
    inverse = {"CX": "CX", "CZ": "CZ", "H": "H", "X": "X", "Y": "Y", "Z": "Z",
               "T": "TDG", "TDG": "T", "S": "SDG", "SDG": "S"}
    paired = False
    while start + 1 < end:
        a, left, p = ops[start]
        b, right, q = ops[end-1]
        if left != right:
            break
        if inverse.get(a) != b and not (a == b and a in ("RX", "RY", "RZ", "P")
                                        and p[0] == -q[0]):
            break
        paired |= len(left) == 2
        start += 1
        end -= 1
    if not paired or any(len(qs) != 1 for _, qs, _ in ops[start:end]):
        return None
    return initial, ops[start:end], ops[end:]


def _sample_terms(terms, limit, rng):
    """Keep large coefficients intact, stratify the rest by squared magnitude.

    Choose a weight such that sum(min(1, mass / weight)) == limit. Each
    sampled tail term keeps its phase. This preserves total squared mass,
    but subsequent coherent sums involving the tail are approximate.
    """
    keys = list(terms)
    mass = np.fromiter((abs(v)**2 for v in terms.values()), float, len(keys))
    order = np.argsort(-mass)
    mass = mass[order]
    remainder = mass[::-1].cumsum()[::-1]
    k = int(np.argmax(mass[:limit] * np.arange(limit, 0, -1) <= remainder[:limit]))
    keep = {keys[j]: terms[keys[j]] for j in order[:k]}
    if remainder[k] > 0:
        count = limit - k
        magnitude = np.sqrt(remainder[k] / count)
        picks = _draw_indices(mass[k:].cumsum(), (np.arange(count) + rng.random()) / count)
        for j in order[k + picks]:
            w = keys[j]
            keep[w] = terms[w] * (magnitude / abs(terms[w]))
    return keep


def _pauli_coefficients(matrix, x, z, bit=None):
    # X^a Z^b, with X bits in the low half of the integer and Z bits above.
    if bit is not None:
        # Once a wire has no more gates, apply its operator directly to
        # the input bit. Opposite signs then meet before the next sample.
        return [(k, complex(v)) for k, v in ((0, matrix[bit, bit]), (x, matrix[1-bit, bit]))
                if v != 0]
    a, b, c, d = matrix.ravel()
    return [(key, complex(v/2)) for key, v in
            ((0, a+d), (x, b+c), (z, a-d), (x | z, c-b)) if v != 0]


def _echo_outputs(n, parts, rng, limit):
    """Compute (V† D V)|s> by conjugating D back through V."""
    initial, center, undo = parts
    local = {}
    for name, (q,), params in center:
        local[q] = _local_unitary(name, params, 2) @ local.get(q, _PAULIS[0])

    terms = {0: 1.+0j}
    projected = False
    for q, matrix in local.items():
        x = 1 << (n - 1 - q)
        column = _pauli_coefficients(matrix, x, x << n)
        terms = {w | b: a*v for w, a in terms.items() for b, v in column}
        if len(terms) > limit:
            if rng is None:
                return None, False
            terms = _sample_terms(terms, limit, rng)
            projected = True

    last = {q: i for i, (_, qs, _) in enumerate(undo) for q in qs}
    for i, (name, qs, params) in enumerate(undo):
        x = 1 << (n - 1 - qs[0])
        z = x << n
        if len(qs) == 2:
            y = 1 << (n - 1 - qs[1])
            t = y << n
            if name == "CX":
                terms = {w ^ (y if w & x else 0) ^ (z if w & t else 0): v
                         for w, v in terms.items()}
            elif name == "CZ":
                terms = {w ^ (t if w & x else 0) ^ (z if w & y else 0): -v if w & x and w & y else v
                         for w, v in terms.items()}
            continue
        u = _local_unitary(name, params, 2)
        bit = int(bool(initial & x)) if last[qs[0]] == i else None
        rotated = np.einsum("ij,ajk,lk->ail", u, _PAULIS[1:], u.conj())
        columns = [[(0, 1.)]] + [_pauli_coefficients(p, x, z, bit) for p in rotated]
        merged = {}
        for w, a in terms.items():
            code = bool(w & x) + 2*bool(w & z)
            base = w & ~(x | z)
            for b, v in columns[code]:
                key = base | b
                merged[key] = merged.get(key, 0) + a*v
        terms = merged
        if len(terms) > limit * 3 // 2:
            if rng is None:
                return None, False
            terms = _sample_terms(terms, limit, rng)
            projected = True

    # Different Pauli strings can reach the same word. Sum amplitudes
    # including the Z sign on the actual input before forming probabilities.
    out = {}
    mask = (1 << n) - 1
    for w, v in terms.items():
        key = (w & mask) ^ initial
        sign = ((w >> n) & initial).bit_count() & 1
        out[key] = out.get(key, 0) + (-v if sign else v)
    return out, projected


def _oracle_program(ops, n):
    return _reduce_operations(_fold_phase_echo(ops, n))


def kickback_amplitudes(circuit, n, budget, finished):
    """Read amplitudes independently when reversible work wires uncompute.

    On a target prepared by X,H, a controlled X changes only the sign.
    The other work bits can be tracked as Boolean functions of the data
    until the next basis change. Require a clean reset at every boundary.
    """
    invocations = circuit.instructions._invocations
    if not invocations or invocations[-1].name != "h" or not any(op.name == "ccx" for op in invocations):
        return None
    ops = []
    for name, qs, params, _ in _gates(circuit):
        if name not in ("X", "H", "CX", "CCX"):
            return None
        ops.append((name, qs, params))
    return _kickback_support(ops, n, budget, finished=finished)


def _kickback_support(ops, n, budget, *, finished=None, progress=None):
    """Keep every data coefficient when the helpers are reversible functions.

    The phase wire must stay in |-> between its preparation and readout.
    Data rotations can mix coefficients only when all work wires are clean.
    Otherwise return None and evolve the joint register from the beginning.
    """
    if not ops or ops[-1][0] != "H" or not any(g == "CCX" for g, _, _ in ops):
        return None
    # A compute/uncompute block can temporarily put the phase target into
    # another basis. Prove the inverse on every operand before classifying it.
    ops = _cancel_inverses(ops)
    if not ops or ops[-1][0] != "H":
        return None
    phase = ops[-1][1][0]
    touches = [i for i, (_, qs, _) in enumerate(ops) if phase in qs]
    if (len(touches) < 4 or ops[touches[0]][:2] != ("X", (phase,))
            or ops[touches[1]][:2] != ("H", (phase,))):
        return None
    diagonal = {"Z", "S", "SDG", "T", "TDG", "P", "RZ", "ID", "I"}
    data = {qs[0] for g, qs, _ in ops if len(qs) == 1 and g not in diagonal} - {phase}
    if any(len(qs) > 1 and (g not in ("CX", "CCX") or qs[-1] in data
                            or phase in qs[:-1] or len(set(qs)) != len(qs))
           for g, qs, _ in ops):
        return None
    work = sorted(set(range(n)) - data - {phase})
    # Include the Boolean columns, gate temporaries, output, CDF and ranking.
    if not work or (budget >> len(data)) < 3*n + 96:
        return None
    wires = sorted(data)
    size = 1 << len(wires)
    bits = np.zeros((n, size), dtype=bool)
    for j, q in enumerate(wires):
        bits[q].reshape(-1, 2, size >> (j + 1))[:, 1] = True
    real = all(g in ("H", "X", "CX", "CCX") for g, _, _ in ops)
    amps = np.zeros(size, dtype=float if real else complex)
    amps[0] = 1.
    dirty = odd_h = False
    for i, (name, qs, params) in enumerate(ops[:-1]):
        if finished is not None and finished.is_set():
            return None
        if progress and i % 128 == 0:
            progress("gates", i, len(ops), 0, 0)
        if i == touches[0] or i == touches[1]:
            continue
        target = qs[-1]
        if name in ("CX", "CCX"):
            mask = bits[qs[0]] if name == "CX" else bits[qs[0]] & bits[qs[1]]
            if target == phase:
                amps[mask] *= -1
            else:
                bits[target] ^= mask
                dirty = True
            continue
        if target == phase:
            return None
        if name in diagonal:
            # A work bit can carry a phase back to its inputs even when
            # a later gate clears the bit. Keep both diagonal entries.
            u = _local_unitary(name, params, 2)
            amps *= np.where(bits[target], u[1, 1], u[0, 0])
            continue
        if dirty and any(bits[q].any() for q in work):
            return None
        dirty = False
        view = amps.reshape(-1, 2, size >> (wires.index(target) + 1))
        a, b = view[:, 0], view[:, 1]
        if name == "X":
            a[:], b[:] = b, a.copy()
        elif name == "H":
            # Two Hadamards contribute exactly 1/2. Postpone the unmatched
            # square root so repeated cancellations retain their signs.
            a[:], b[:] = a+b, a-b
            if odd_h:
                amps *= .5
            odd_h = not odd_h
        else:
            u = _local_unitary(name, params, 2)
            a[:], b[:] = u[0, 0]*a + u[0, 1]*b, u[1, 0]*a + u[1, 1]*b
    if any(bits[q].any() for q in work):
        return None
    if odd_h:
        amps *= np.sqrt(.5)
    # H|-> = |1>. The removed reversible suffix still acts on this bit.
    bits[phase] = True
    live = amps != 0
    if live.all():
        return bits.T.astype(np.uint8), amps.astype(complex, copy=False)
    return bits[:, live].T.astype(np.uint8), amps[live].astype(complex)


def _seeded_program(ops, n):
    """Certify one uniform per group and shot before using the packed digits.

    Bound the number of occupied words after each gate. If the oracle might
    switch to a conditional or projected basis, let that sampler own the run.
    """
    prefix, tail = _final_rotations(_oracle_program(ops, n), n)
    size = 1 << n
    capacity = _WORKING_TERMS
    pack_at = _row_threshold(n)
    bound = 1
    for name, qs, params in prefix:
        columns = _matrix(name, params, len(qs))[0]
        bound = min(size, bound * max(map(len, columns)))
        if bound >= pack_at:
            return None
    if tail and size > capacity:
        mixing = sum(len(_matrix(g, p, 1)[0][0]) > 1 for g, _, p in tail)
        if bound << mixing > capacity:
            return None
    return prefix + tail


class _OracleGroup:
    """A group sampler. Leading outputs are chosen only after the joint draw."""

    @classmethod
    def from_stream(cls, basis, *, projected=False):
        group = cls.__new__(cls)
        group.basis, group.phase_readout = basis, None
        group.projected, group.uniform_h = projected, False
        return group

    @classmethod
    def from_chain(cls, chain):
        group = cls.from_stream(chain)
        if chain.ranked is not None:
            group.words, group.amplitudes = chain.ranked
        return group

    @classmethod
    def from_state(cls, state):
        """Read a connected group's joint amplitudes in ascending wire order."""
        group = cls.__new__(cls)
        group.basis = group.phase_readout = None
        group.projected = group.uniform_h = False
        keys = [i for i, a in enumerate(state) if a]
        width = len(state).bit_length() - 1
        if not keys or len(state) != 1 << width:
            raise ValueError("Invalid Wid component state")
        group._distribution(keys, width, np.asarray([state[i] for i in keys], complex))
        return group

    def __init__(self, ops, row_bytes, *, seed=0, budget=None, allow_estimates=False, progress=None,
                 rank_only=False, jump_only=False, dense_bytes=None):
        state = {0: (1, 0)}
        self.uniform_h = _uniform_h(ops)
        self.projected = False
        num = den = 1
        n = 1 + max((q for _, qs, _ in ops for q in qs), default=-1)
        # Prefer a lower-precision coherent sum over switching to path
        # estimates when all coefficients still fit in the same byte budget.
        precision = None if jump_only else next((dt for dt in (np.complex128, np.complex64)
                          if (dt is np.complex128 or allow_estimates)
                          and (row_bytes >> n) >= np.dtype(dt).itemsize), None)
        pack_at = _row_threshold(n) if precision else None
        if rank_only and n < _WORKING_TERMS.bit_length():
            # Retain the complete support for direct ranking. Switching to
            # conditional row draws here would make the winners seed-dependent.
            pack_at = _WORKING_TERMS + 1
        self.basis = None
        self.phase_readout = None
        support = _kickback_support(ops, n, row_bytes, progress=progress)
        if support is not None:
            self.words, self.amplitudes = support
            self.cdf = np.cumsum(np.abs(self.amplitudes)**2)
            return
        if ops and ops[-1][0] == "H" and any(g == "CCX" for g, _, _ in ops):
            from .wid_phase_oracle import phase_readout
            self.phase_readout = phase_readout(ops, n, row_bytes, WID_LEADERS, progress)
            if self.phase_readout is not None:
                self.words = self.phase_readout.words
                self.amplitudes = self.phase_readout.amplitudes
                return
        ops = _oracle_program(ops, n)
        if jump_only and n >= _WORKING_TERMS.bit_length():
            from .wid_chain import chain_readout

            self.basis = chain_readout(n, lambda: iter(ops), row_bytes, _local_unitary,
                                       WID_LEADERS if rank_only else 0)
            if self.basis is not None:
                if self.basis.ranked is not None:
                    self.words, self.amplitudes = self.basis.ranked
                return
        prefix, tail = _final_rotations(ops, n)
        for idx, (name, qs, params) in enumerate((*prefix, *tail)):
            if idx == len(prefix):
                mixing = sum(len(_matrix(g, p, 1)[0][0]) > 1 for g, _, p in tail)
                capacity = _WORKING_TERMS
                if (n >= capacity.bit_length() and
                        (mixing >= capacity.bit_length() or len(state) << mixing > capacity)):
                    break
                tail = ()
            columns, a, b = _matrix(name, params, len(qs))
            positions = tuple(n - 1 - q for q in reversed(qs))
            mask = sum(1 << p for p in positions)
            routes = [[(_scatter(target, positions), x, y) for target, x, y in col]
                      for col in columns]
            # Sum all paths reaching the same word before discarding anything.
            # At most four destinations per retained input, including for
            # native CCX and CSWAP, which are permutations.
            merged = {}
            for word, (r, i) in state.items():
                code = ((word >> positions[0]) & 1 if len(positions) == 1
                        else _gather(word, positions))
                other = word & ~mask
                for target, x, y in routes[code]:
                    dest = other | target
                    u, v = merged.get(dest, (0, 0))
                    merged[dest] = u + r*x - i*y, v + r*y + i*x
            state = {word: z for word, z in merged.items() if z != (0, 0)}
            # Once a group becomes dense, coalesce in rows when the
            # *entire* table fits. Do not allocate based on a wide register.
            if precision and idx < len(prefix) and len(state) >= pack_at:
                if dense_bytes is not None and (dense_bytes >> n) < np.dtype(precision).itemsize:
                    # Replay the complete program in bounded windows. Never feed
                    # the sampled paths a group that previously fit exactly.
                    from .wid_interference import full_readout
                    self.basis = full_readout(n, ops, budget, progress)
                    return
                self.projected = precision is np.complex64
                self.basis = _CoherentRows(n, state, num*a, den*b, prefix[idx+1:], tail, precision)
                return
            if len(state) > _WORKING_TERMS:
                self.basis = _paired_outputs(n, ops)
                if self.basis is not None:
                    return
                parts = _echo_parts(ops, n)
                if parts is not None:
                    # Keep resampling independent of the shot stream and top count.
                    stream = np.random.SeedSequence(seed % (1 << 64), spawn_key=(0,))
                    limit = _ECHO_TERMS
                    if budget is not None:
                        # Allow space for both the packed keys and their merge buffers.
                        limit = min(limit, max(1, budget // (1024 + n)))
                    rng = np.random.default_rng(stream) if allow_estimates else None
                    out, sampled = _echo_outputs(n, parts, rng, limit)
                    keys = sorted(w for w, v in (out or {}).items() if v)
                    amps = np.array([out[w] for w in keys], complex)
                    norm = np.linalg.norm(amps)
                    if np.isfinite(norm) and norm > 0:
                        self.projected = sampled
                        self._distribution(keys, n, amps / norm)
                        return
                if not allow_estimates:
                    if jump_only:
                        raise WidJumpUnavailable
                    from .wid_interference import full_readout
                    self.basis = full_readout(n, ops, budget, progress)
                    return
                self.projected = True
                # Decimal QASM can round an inverse slightly. If the
                # entire remaining circuit reduces to independent rotations
                # within a small total error, retain that interference.
                echo = _cancel_inverses(ops, rounding=np.sqrt(np.finfo(float).eps))
                if len(echo) < len(ops) and all(len(qs) == 1 for _, qs, _ in echo):
                    self.basis = _FinalBasis(n, echo, {0: (1, 0)}, 1, 1)
                else:
                    self.basis = _PathPopulation(n, state, prefix[idx+1:], tail,
                                                 program=ops, budget=budget or 0)
                return
            num *= a
            den *= b
        if tail:
            self.basis = _FinalBasis(n, tail, state, num, den)
            return
        keys = sorted(state)
        amps = np.array([ratio(state[w][0]*num, state[w][1]*num, den) for w in keys])
        self._distribution(keys, n, amps)

    def _distribution(self, keys, n, amps):
        self.words = _bits_for_words(keys, n)
        self.amplitudes = amps
        self.cdf = np.cumsum(np.abs(amps)**2, dtype=float)

    def draw(self, rng, first):
        if self.phase_readout is not None:
            return self.phase_readout.draw(rng, first)
        if self.basis is not None:
            return self.basis.draw(rng, first)
        indices = _draw_indices(self.cdf, first)
        return self.words[indices], self.amplitudes[indices]


def leader_factors(circuit, *, budget=None, seed=0, allow_estimates=False, progress=None,
                   on_calculating=None, rank_only=False, jump_only=False):
    """Use the same CZ cancellation and wire groups for both readout modes."""
    groups = _groups(circuit, None, None, ranked=True)
    if on_calculating is not None:
        on_calculating()
    leaders = {}
    # Leave room for the mixing buffers, row CDFs and readout.
    if budget is None:
        budget = 3 * _ROW_BYTES
    row_bytes = min(_ROW_BYTES, budget // 3)
    dense_bytes = _stream_window(budget)
    factors = []
    for wires, ops in groups:
        key = tuple(ops)
        if key not in leaders:
            group = leaders[key] = _OracleGroup(
                ops, row_bytes, seed=seed, budget=budget,
                allow_estimates=allow_estimates, progress=progress, rank_only=rank_only,
                jump_only=jump_only, dense_bytes=dense_bytes)
            if isinstance(group.basis, _CoherentRows):
                row_bytes -= group.basis.rows.nbytes
                dense_bytes -= group.basis.rows.nbytes
            elif hasattr(group.basis, "ranked"):
                row_bytes = max(0, row_bytes - len(wires) * 1024)
            elif group.phase_readout is not None:
                row_bytes = max(0, row_bytes - 256 * len(group.phase_readout.nodes)
                                - getattr(group.phase_readout, "nbytes", 0)
                                - group.words.nbytes - group.amplitudes.nbytes)
            elif group.basis is None:
                row_bytes = max(0, row_bytes - group.words.nbytes - group.amplitudes.nbytes
                                - group.cdf.nbytes)
        factors.append((wires, leaders[key]))
    return factors
