"""Clocked transfers between signed integer dependency slots."""

from dataclasses import dataclass
from itertools import groupby, islice
from operator import index, itemgetter

from .. import clock as wid_clock
from ..clock import advance, step_fields
from .wid_jump import WID_LEADERS, _check, _coupled_inverse, _step_transitions, mpz


_BITS = 64
_MASK = (1 << _BITS) - 1
_PREVIOUS = pow(3, -1, 1 << _BITS)


def _seed(source):
    # Keep the odd unit so the clock has period 2**62 even for a request
    # ending in a long string of zero bytes.
    return (source >> ((source & -source).bit_length() - 1)) & _MASK


@dataclass(frozen=True)
class Endpoint:
    """A submitted Wid integer at tick -1, before any QASM is opened.

    Only the moved integer and its original width cross the worker boundary.
    Both the operation stream and the gate clock come from this position.
    """

    register: int
    width: int

    @classmethod
    def seek(cls, source):
        width = (source.bit_length()+7) & ~7
        moved = wid_clock.wid_jump(source, width=width)
        if (3*moved) & ((1 << width)-1) != source:
            raise ArithmeticError("Wid clock did not reach the request endpoint")
        return cls(moved, width)

    @property
    def source(self):
        return (3*self.register) & ((1 << self.width)-1)

    def span(self, start, previous, length):
        """Select the remaining transfer by its displacement on the gate clock."""
        target = _seed(self.register) * pow(3, 1-length, 1 << _BITS) & _MASK
        relative = start * pow(target, -1, 1 << _BITS) & _MASK
        octave, side, distance = wid_clock.coordinates(_BITS, relative)
        if octave or side or previous + distance != length:
            raise ArithmeticError("Wid clock did not reach the final circuit position")
        return target, distance


def instructions(operations, clock, *, issue=False):
    """Bind a bounded page of operations to consecutive Wid positions.

    A row update returns the address of the next operation. Readers of
    symbolic gates instead fetch the operation at the stepped address.
    Neither reader can consume an operation twice at the same coordinate.
    """
    stream = iter(operations)
    capacity = min(1024, max(1, clock.budget // 4096))
    while True:
        page = {}
        end = clock.coordinate
        for gate in islice(stream, capacity):
            following = (end * _PREVIOUS) & _MASK
            page[following if issue else end] = gate
            end = following
        if not page:
            return
        while page:
            if issue:
                clock.coordinate, = step_fields([(_BITS, clock.coordinate)])
            try:
                gate = page.pop(clock.coordinate)
            except KeyError:
                raise ArithmeticError("Wid clock does not address a pending operation") from None
            yield gate
        if clock.coordinate != end:
            raise ArithmeticError("Wid clock failed to finish the operation page")


def clocked(operations, source, budget):
    """Read a symbolic operation only when its clock position is active."""
    return instructions(operations, AmplitudeClock.start(source, budget), issue=True)


def _pack_row(weights, inputs, budget):
    """Encode the two operands of a complex row before the clock moves.

    In radix R, P = A R**2 + V R**3. The inverse of 3(1-P) advances
    the low address. Its transition digits 1 + P + P**2 contain 2AV
    in band 5. The operands contain only gate entries and input slots.
    """
    n = len(inputs)
    if not n or len(weights) != n:
        raise ValueError("A Wid row needs one weight per input slot")
    left = max(max(abs(x), abs(y)).bit_length() for x, y in weights)
    right = max(max(abs(x), abs(y)).bit_length() for x, y in inputs)
    # Each signed coefficient, including off-center ones, has at most
    # 2n products. Leave a guard bit for the factor two in the cross term.
    stride = left + right + (2*n).bit_length() + 2
    band = max(64, 4*n*stride + 4)
    _check((6*band + 7)//8, budget)

    def pack(terms):
        return sum((mpz(x) << (j*stride)) + (mpz(y) << ((j+n)*stride))
                   for j, (x, y) in enumerate(terms))

    a = pack(weights)
    v = pack(reversed(inputs))
    return (a << (2*band)) + (v << (3*band)), (n, stride, band)


def _read_row(digits, layout):
    n, stride, band = layout
    # Round away the lower bands, including a possible negative V when A
    # is zero. A**2 and all lower terms together have magnitude < R**5/2.
    cross = int((digits + (mpz(1) << (5*band-1))) >> (5*band+1))
    sign = 1 << (stride-1)
    field = (sign << 1) - 1

    def digit(j):
        shift = j*stride
        value = (cross >> shift) + ((cross >> (shift-1)) & 1 if shift else 0)
        return ((value & field) ^ sign) - sign

    return digit(n-1) - digit(3*n-1), digit(2*n-1)


def step_row(weights, inputs, coordinate, bits, budget, *, inverse=_coupled_inverse, endpoint=None):
    """Advance one unresolved row and read the signed result from its digits."""
    transition, layout = _pack_row(weights, inputs, budget)
    band = layout[2]
    bits = min(bits, 2*band)
    mask = (1 << bits) - 1
    coordinate &= mask
    address, digits = inverse(1-transition, 6*band, coordinate, bits)
    if (3*address - coordinate) & mask:
        raise ArithmeticError("Wid dependency clock did not advance")
    if endpoint is not None and address != endpoint & mask:
        raise ArithmeticError("Wid dependency clock does not match the request")
    return address, _read_row(digits, layout)


def y_width(n, y_bits):
    """Resolve the low y register after the circuit width becomes available."""
    if y_bits is None:
        return None
    if y_bits == "auto":
        # The supplied layout is y[2b], x[b], scratch[b+1], ancilla[1].
        if n < 6 or (n-2) % 4:
            raise ValueError("Set the number of y bits for this circuit (Auto expects 4b + 2 wires).")
        return (n-2)//2
    width = index(y_bits)
    if not 0 < width < n:
        raise ValueError("Leave at least one wire each for y and the work register.")
    return width


def work_suffix(n, y_bits):
    """In q[0]-first order x=1 sets only the wire immediately after y."""
    return None if y_bits is None else "1" + "0"*(n-y_bits-1)


class StepRanks:
    """Keep the strongest complete coefficients as a step's branches are written.

    For edge e = a + ib and child weight w = x² + y², the new weight is
    (a² + b²) w. Each edge preserves its child's order. Once interference
    has been combined, the two outgoing branches have disjoint labels and
    their first k entries suffice to fill the parent's first k positions.
    """

    def __init__(self, n, limit=WID_LEADERS, *, suffix=None):
        self.n, self.limit = n, index(limit)
        if self.limit < 1:
            raise ValueError("Top states must be positive")
        # A fixed suffix is a readout condition. It never removes a branch
        # from the state that will be used as the input of the next gate.
        self.suffix = suffix
        self.free = n if suffix is None else n - len(suffix)
        # Each entry is (squared magnitude, basis label, real, imaginary).
        self.tables = [(self.free, [(1, 0, 1, 0)])]

    def begin_step(self):
        """Unchanged nodes keep their local ranks even when the root scale changes."""
        previous = self.tables
        self.tables = [previous[0]]
        return previous

    def _edge(self, edge, start, prefix):
        a, b, child = edge
        mass = a*a + b*b
        if not mass:
            return
        wire, rows = self.tables[child]
        if wire < start:
            raise ValueError("Out-of-order Wid wire")
        if wire == start:
            for weight, code, x, y in rows:
                yield mass*weight, prefix | code, a*x - b*y, a*y + b*x
            return

        # A skipped wire represents identical amplitudes. In y order the
        # skipped bits are less significant than every bit in the child.
        copies = 1 << min(wire - start, self.limit.bit_length())
        if self.suffix is not None:
            for weight, code, x, y in rows:
                real, imag = a*x - b*y, a*y + b*x
                for copy in range(copies):
                    yield mass*weight, prefix | (copy << start) | code, real, imag
            return
        for weight, group in groupby(rows, key=itemgetter(0)):
            tied = [(code, a*x - b*y, a*y + b*x) for _, code, x, y in group]
            for copy in range(copies):
                label = prefix | (copy << (self.n-wire))
                for code, x, y in tied:
                    yield mass*weight, label | code, x, y

    def append(self, q, left, right):
        if q >= self.free:
            # All descendants here are fixed too. An omitted suffix wire
            # has identical alternatives, so it contributes exactly once.
            edge = right if self.suffix[q-self.free] == "1" else left
            self.tables.append((self.free, list(self._edge(edge, self.free, 0))))
            return
        # A fixed zero wire with unit weight leaves every label and
        # coefficient intact. Share the suffix table itself.
        if right == (0, 0, 0) and left[:2] == (1, 0):
            wire, rows = self.tables[left[2]]
            if wire == q+1:
                self.tables.append((q, rows))
                return
        zero = self._edge(left, q+1, 0)
        shift = self.n-1-q if self.suffix is None else q
        one = self._edge(right, q+1, 1 << shift)
        # Ordinary labels use wire order. Within a fixed sector, ties
        # compare the numeric y values, with q[0] least significant.
        a, b = next(zero, None), next(one, None)
        best = []
        while len(best) < self.limit and (a is not None or b is not None):
            if b is None or (a is not None and
                             (a[0] > b[0] or (a[0] == b[0] and a[1] < b[1]))):
                best.append(a)
                a = next(zero, None)
            else:
                best.append(b)
                b = next(one, None)
        self.tables.append((q, best))

    def finish(self, root):
        for _, code, real, imag in islice(self._edge(root, 0, 0), self.limit):
            if self.suffix is not None:
                bits = format(code, f"0{self.free}b")[::-1] if self.free else ""
                code = int(bits + self.suffix, 2)
            yield code, real, imag


class AmplitudeClock:
    """All independent rows of one map read the same input coordinate."""

    width = _BITS

    def __init__(self, coordinate, budget):
        self.budget = budget
        self.coordinate = coordinate

    @classmethod
    def start(cls, source, budget):
        return cls(_seed(source), budget)

    def transfer(self, weights, inputs):
        self.coordinate, result = step_row(weights, inputs, self.coordinate, _BITS, self.budget)
        return result

    def apply(self, edges, columns, combine):
        """Resolve matching child slots together, then join distinct children."""
        pending = {}
        for (x, y, child), column in zip(edges, columns):
            if not (x or y):
                continue
            for dest, a, b in column:
                weights, inputs = pending.setdefault((dest, child), ([], []))
                weights.append((a, b))
                inputs.append((x, y))

        transitions, layouts = [], []
        width = _BITS
        for (dest, child), (weights, inputs) in pending.items():
            transition, layout = _pack_row(weights, inputs, self.budget)
            width += 6*layout[2] + 2
            _check((width+7)//8, self.budget)
            transitions.append((transition, 6*layout[2]))
            layouts.append((dest, child, layout))
        address, digits = _step_transitions(transitions, self.coordinate, _BITS)
        rows = [(0, 0, 0)] * len(columns)
        for (dest, child, layout), field in zip(layouts, digits):
            x, y = _read_row(field, layout)
            if x or y:
                edge = x, y, child
                rows[dest] = combine(rows[dest], edge) if rows[dest] != (0, 0, 0) else edge
        self.coordinate = address
        return rows


class DependencyProgram:
    """Address a pending gate by the Wid coordinate returned by its successor."""

    def __init__(self, source, state, budget):
        self.budget = budget
        if getattr(state, "amplitude_bits", 0) >= _BITS:
            self.start = state.amplitude_coordinate & _MASK
        else:
            self.start = advance(_BITS, _seed(source), -state.step)
        self.end = self.start
        self.instructions = {}

    def append(self, gate, mask=None):
        # Load in circuit order. The coupled inverse traverses the table
        # toward the cut, one address per dependency layer.
        self.end = advance(_BITS, self.end, 1)
        index = len(self.instructions) + 1
        _check(index * 256, self.budget)
        self.instructions[self.end] = index, gate, mask

    def fetch(self, clock):
        try:
            return self.instructions[clock.coordinate]
        except KeyError:
            raise ArithmeticError("Wid dependency clock left the pending gates") from None

    def cursor(self, coordinate=None, budget=None):
        return AmplitudeClock(self.end if coordinate is None else coordinate,
                              self.budget if budget is None else budget)
