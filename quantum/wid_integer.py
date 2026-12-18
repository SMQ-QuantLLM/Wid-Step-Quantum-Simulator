"""The circuit oracle's integer register.

Step positions 0 through 15 hold ranked amplitudes. The node table above
them has its own root at node zero. Weights are pairs of signed integers,
with one common denominator for the whole register. Shared subexpressions
have one address regardless of how many basis labels lead to them.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import chain
from math import gcd
from operator import index
import struct

from ..clock import advance
from ..positions import Positions
from .wid_jump import WID_LEADERS, _check, _matrix, invert, mpz
from .wid_precision import ratio
from .wid_step import AmplitudeClock, StepRanks, instructions, work_suffix, y_width


INTEGER = b"WID\x0e"
_HEADER = struct.Struct(">4sQQQQQ")  # tag, wires, pool bytes, clock bytes, nodes, step
_NODE = struct.Struct(">7I")  # wire, left (real, imaginary, child), right (same)
_LENGTH = struct.Struct(">I")
_ZERO = (0, 0, 0)
_ONE = (1, 0, 0)
_SIGNED_ROOT = 1 << 31  # New roots are signed weights, older ones held residues.
_VAULT_RANKS = 1 << 30
_RANKED_POOL = 1 << 63  # The first weight holds the clock and sealed rank slots.
_STEP_RANKS = 1 << 62  # Fixed rank fields immediately above the request trailer.
_Y_RANKS = 1 << 61  # The first pool entry stores the width of the free y register.
_WEIGHTS = struct.Struct(">II")  # real and imaginary offsets in the weight pool


def _rank_width(n):
    # One presence bit distinguishes a vacant slot from the all-zero word.
    return (n+8)//8 + _WEIGHTS.size


def vault_fields(register):
    """Read a legacy Vault with ranks embedded in a full snapshot."""
    size = (register.bit_length()+7)//8
    prefix = _HEADER.size + _LENGTH.size
    if size <= prefix:
        return None
    head = (register >> (8*(size-prefix))).to_bytes(prefix, "big")
    tag, n, pool, clock, count, step = _HEADER.unpack_from(head)
    if not pool & _RANKED_POOL:
        return None
    if tag == INTEGER:
        slots = (count+1)*_NODE.size
    else:
        from .wid_network import NETWORK, _FIELD
        if tag != NETWORK:
            return None
        slots = n*count*_FIELD.size
    pool &= ~_RANKED_POOL
    length, = _LENGTH.unpack_from(head, _HEADER.size)
    if (not n or not clock or length <= 8 or _LENGTH.size + length > pool or
            size != _HEADER.size + pool + slots + clock):
        raise ValueError("Invalid Wid vault field")
    field = (register >> (8*(size-prefix-length))) & ((1 << (8*length))-1)
    bits = AmplitudeClock.width
    if not field & (1 << bits) or not field & 1:
        raise ValueError("Invalid Wid vault clock")
    return field >> (bits+1), field & ((1 << bits)-1), step


@dataclass(frozen=True)
class VaultState:
    """A result-only integer. The live clock stays outside the saved record."""

    register: int
    qubits: int
    step: int | None = None
    amplitude_coordinate: int | None = None
    y_bits: int | None = None
    amplitude_bits = AmplitudeClock.width

    @property
    def vault_record(self):
        return self.register

    def read(self, *, words=None, limit=None):
        """Read all saved slots by default, including long explicit selections."""
        from .wid_register import _stored_words, read_top

        if words is None:
            return read_top(self.register, limit=limit)
        values = _stored_words(read_top(self.register, limit=None), words)
        if limit is not None:
            limit = index(limit)
            if limit < 1:
                raise ValueError("Top states must be positive")
            return dict(list(values.items())[:limit])
        return values

    def iter_amplitudes(self, **options):
        yield from self.read(**options).items()


def _times(z, edge):
    a, b = z[:2]
    c, d, child = edge
    if not (a or b) or not (c or d):
        return _ZERO
    return a*c - b*d, a*d + b*c, child


def _decode_root(edge, width, coordinate):
    """Read a snapshot from the older multiplicatively encoded format."""
    if not width:
        return edge
    half = 1 << (width - 1)
    mask = 2*half - 1
    inverse = int(invert(mpz(coordinate), mpz(1) << width))
    x, y, child = edge
    return ((x*inverse + half) & mask) - half, ((y*inverse + half) & mask) - half, child


def _factor(left, right):
    """Cancel a shared Gaussian integer before visiting successor positions."""
    if left == _ZERO:
        return (right[:2], _ZERO, (1, 0, right[2])) if right != _ZERO else ((1, 0), _ZERO, _ZERO)
    if right == _ZERO:
        return left[:2], (1, 0, left[2]), _ZERO
    a, b, l = left
    c, d, r = right
    if (not b or not a) and (not d or not c):
        g = gcd(a, b, c, d)
        if a:
            g = g if a > 0 else -g
            return (g, 0), (a//g, b//g, l), (c//g, d//g, r)
        g = g if b > 0 else -g
        return (0, g), (b//g, 0, l), (d//g, -c//g, r)
    if max(a.bit_length(), b.bit_length(), c.bit_length(), d.bit_length()) > 128:
        # A smaller common divisor is equally exact. Avoid long divisions
        # on unrelated, high-precision branches.
        g = gcd(a, b, c, d)
        if (a or b) < 0:
            g = -g
        return (g, 0), (a//g, b//g, l), (c//g, d//g, r)
    # Euclidean division in Z[i] keeps branches that differ only by a
    # complex multiplier at the same address.
    u, v, x, y = a, b, c, d
    while x or y:
        norm = x*x + y*y
        re = (u*x + v*y + norm//2)//norm
        im = (v*x - u*y + norm//2)//norm
        u, v, x, y = x, y, u-re*x+im*y, v-re*y-im*x
    norm = u*u + v*v
    while a*u + b*v <= 0 or b*u - a*v < 0:
        u, v = -v, u
    return ((u, v), ((a*u+b*v)//norm, (b*u-a*v)//norm, l),
            ((c*u+d*v)//norm, (d*u-c*v)//norm, r))


def _leaders(n, nodes, root, num, den, limit, *, suffix=None):
    """Use the step recurrence for legacy snapshots and larger rank requests."""
    ranks = StepRanks(n, limit, suffix=suffix)
    for q, left, right in nodes:
        ranks.append(q, left, right)
    for code, x, y in ranks.finish(root):
        yield format(code, f"0{n}b"), (x*num, y*num, den)


class IntegerState:
    """An immutable integer snapshot. Reading it never needs the circuit."""

    def __init__(self, register):
        register = index(register)
        size = (register.bit_length() + 7)//8
        if register <= 0 or size < _HEADER.size:
            raise ValueError("Expected a Wid integer position")
        data = memoryview(register.to_bytes(size, "big"))
        tag, n, pool, clock, count, step = _HEADER.unpack_from(data)
        ranked_pool = bool(pool & _RANKED_POOL)
        ranked_step = bool(pool & _STEP_RANKS)
        ranked_y = bool(pool & _Y_RANKS)
        pool &= ~(_RANKED_POOL | _STEP_RANKS | _Y_RANKS)
        rank_bytes = WID_LEADERS * _rank_width(n) if ranked_step else 0
        if (tag != INTEGER or not n or not pool or not clock
                or size != _HEADER.size + pool + (count+1)*_NODE.size + rank_bytes + clock):
            raise ValueError("Invalid Wid integer layout")
        self.qubits, self.count, self.step = n, count, step
        self.node_positions = Positions(register, 8*_NODE.size, 8*(clock+rank_bytes))
        self.rank_positions = Positions(register, 8*_rank_width(n), 8*clock) if ranked_step else None
        self.positions = self.rank_positions or self.node_positions
        self._ranks = data[size-clock-rank_bytes:size-clock]
        self._data = data[_HEADER.size+pool:size-clock-rank_bytes]
        self._pool = data[_HEADER.size:_HEADER.size+pool]
        self._values = {}
        if ranked_y and (not ranked_step or ranked_pool):
            raise ValueError("Invalid Wid y ranking")
        self.y_bits = y_width(n, self._number(0)) if ranked_y else None
        bits, a, b, child, num, den, cursor = _NODE.unpack_from(self._data, count*_NODE.size)
        self.encoded_root = self._number(a), self._number(b), child
        # Earlier registers have zero in both reserved root fields.
        self._signed_root = bool(bits & _SIGNED_ROOT)
        ranked = bool(bits & _VAULT_RANKS)
        if ranked_pool and (not ranked or cursor):
            raise ValueError("Invalid Wid vault field offset")
        bits &= ~(_SIGNED_ROOT | _VAULT_RANKS)
        self.amplitude_bits = bits
        clock_field = self._number(cursor) if bits else 1
        self.vault_record = None
        if ranked:
            if bits != AmplitudeClock.width or not self._signed_root:
                raise ValueError("Invalid Wid vault root")
            self.vault_record = clock_field >> (bits+1)
            clock_field &= (1 << (bits+1)) - 1
        if bits and (clock_field <= 0 or not clock_field & 1 or clock_field.bit_length() != bits+1
                     or (not self._signed_root and
                         any(v < 0 or v.bit_length() > bits for v in self.encoded_root[:2]))):
            raise ValueError("Invalid Wid amplitude clock")
        self.amplitude_coordinate = clock_field ^ (1 << bits) if bits else 1
        self.num, self.den = self._number(num), self._number(den)
        if self.num <= 0 or self.den <= 0 or child > count:
            raise ValueError("Invalid Wid integer root")

    @cached_property
    def root(self):
        if self._signed_root:
            return self.encoded_root
        return _decode_root(self.encoded_root, self.amplitude_bits, self.amplitude_coordinate)

    def _number(self, offset):
        if offset not in self._values:
            if offset + _LENGTH.size > len(self._pool):
                raise ValueError("Invalid Wid weight offset")
            length, = _LENGTH.unpack_from(self._pool, offset)
            start = offset + _LENGTH.size
            if not length or start + length > len(self._pool):
                raise ValueError("Truncated Wid weight")
            self._values[offset] = int.from_bytes(self._pool[start:start+length], "big", signed=True)
        return self._values[offset]

    @property
    def register(self):
        return self.positions.integer

    @property
    def address(self):
        width = self.positions.offset
        return advance(width, self.register & ((1 << width) - 1), -1)

    def node(self, slot):
        """Read the two successor addresses and their integer multipliers."""
        if not 1 <= slot <= self.count:
            raise ValueError("No such integer node")
        # Slice the exact bytes of the integer to avoid a full-width shift per lookup.
        offset = (self.count - slot)*_NODE.size
        q, a, b, l, c, d, r = _NODE.unpack_from(self._data, offset)
        left = self._number(a), self._number(b), l
        right = self._number(c), self._number(d), r
        if q >= self.qubits or max(left[2], right[2]) >= slot:
            raise ValueError("Invalid Wid successor")
        return q, left, right

    def coefficient(self, word):
        """Follow only the requested path and return (real, imaginary, denominator)."""
        if len(word) != self.qubits or set(word) - {"0", "1"}:
            raise ValueError(f"Expected a {self.qubits}-bit word")
        edge = self.root
        while edge[2]:
            q, left, right = self.node(edge[2])
            edge = _times(edge, right if word[q] == "1" else left)
        return edge[0] * self.num, edge[1] * self.num, self.den

    def _rank_parts(self, slot):
        if self.rank_positions is None:
            raise ValueError("This snapshot has no stored step ranks")
        slot = index(slot)
        if not 0 <= slot < WID_LEADERS:
            raise IndexError("Wid amplitude position out of range")
        width = _rank_width(self.qubits)
        end = (WID_LEADERS-slot)*width
        label = int.from_bytes(self._ranks[end-width:end-_WEIGHTS.size], "big")
        if not label:
            return None
        if label.bit_length() != self.qubits+1:
            raise ValueError("Invalid Wid step label")
        re, im = _WEIGHTS.unpack_from(self._ranks, end-_WEIGHTS.size)
        word = format(label ^ (1 << self.qubits), f"0{self.qubits}b")
        return word, (self._number(re)*self.num, self._number(im)*self.num, self.den)

    def rank(self, slot):
        """Read one stored (basis word, amplitude) pair, or None for an empty slot."""
        item = self._rank_parts(slot)
        return None if item is None else (item[0], ratio(*item[1]))

    def leaders(self, limit, *, y_bits=None):
        limit = index(limit)
        width = self.y_bits if y_bits is None else y_width(self.qubits, y_bits)
        if width == self.y_bits and self.rank_positions is not None and 0 < limit <= WID_LEADERS:
            for slot in range(limit):
                item = self._rank_parts(slot)
                if item is None:
                    break
                yield item
            return
        nodes = (self.node(i) for i in range(1, self.count+1))
        yield from _leaders(self.qubits, nodes, self.root, self.num, self.den, limit,
                            suffix=work_suffix(self.qubits, width))

    def iter_amplitudes(self, *, words=None, limit=16, y_bits=None):
        """Publish each resolved coefficient before decoding the next one."""
        if words is not None and y_bits is not None:
            raise ValueError("Choose either explicit words or a y ranking.")
        if self.vault_record is not None and y_bits is None:
            from .wid_register import read_top
            if words is None and limit <= WID_LEADERS:
                yield from read_top(self.vault_record, limit=limit).items()
                return
            if words is not None:
                stored = read_top(self.vault_record)
                for word in words:
                    yield word, stored[word] if word in stored else ratio(*self.coefficient(word))
                return
        rows = self.leaders(limit, y_bits=y_bits) if words is None else ((w, self.coefficient(w)) for w in words)
        for word, parts in rows:
            yield word, ratio(*parts)

    def read(self, *, words=None, limit=16, y_bits=None):
        return dict(self.iter_amplitudes(words=words, limit=limit, y_bits=y_bits))


class _Writer:
    """Integer-only scratch for a single oracle update."""

    def __init__(self, n, budget, previous=None):
        self.n = n
        self.budget = budget
        self.nodes = [(n, _ZERO, _ZERO)]
        if previous is not None:
            self.nodes.extend(previous.node(i) for i in range(1, previous.count+1))
        self.ids = {item: i for i, item in enumerate(self.nodes)}

    def branch(self, q, left, right):
        if left == right:
            return left
        common, left, right = _factor(left, right)
        key = q, left, right
        slot = self.ids.get(key)
        if slot is None:
            slot = len(self.nodes)
            _check((slot + 1)*384, self.budget)
            self.nodes.append(key)
            self.ids[key] = slot
        return *common, slot

    def split(self, edge, q):
        wire, left, right = self.nodes[edge[2]]
        return (_times(edge, left), _times(edge, right)) if q == wire else (edge, edge)

    def combine(self, x, y, control=None):
        """Add two integer branches, or select between them by a control bit.

        Use explicit postorder traversal. An operand pair that occurs in
        several branches needs one update, even for deep wire orders.
        """
        done = {}
        stack = [(x, y, None)]
        while stack:
            a, b, pending = stack.pop()
            key = a, b
            if key in done:
                continue
            if pending is not None:
                wire, lscale, left, rscale, right = pending
                done[key] = self.branch(wire, _times(lscale, done[left]), _times(rscale, done[right]))
                continue
            first = min(self.nodes[a[2]][0], self.nodes[b[2]][0])
            if control is not None:
                if a == b or first > control:
                    done[key] = self.branch(control, a, b)
                    continue
            elif a == _ZERO or b == _ZERO:
                done[key] = b if a == _ZERO else a
                continue
            elif a[2] == b[2]:
                r, i = a[0]+b[0], a[1]+b[1]
                done[key] = (r, i, a[2]) if r or i else _ZERO
                continue
            al, ar = self.split(a, first)
            bl, br = self.split(b, first)
            lscale, al, bl = _factor(al, bl)
            rscale, ar, br = _factor(ar, br)
            stack.append((a, b, (first, lscale, (al, bl), rscale, (ar, br))))
            stack.append((ar, br, None))
            stack.append((al, bl, None))
            _check((len(done)+len(stack))*256, self.budget)
        return done[x, y]

    def apply(self, root, wires, columns, clock):
        """Restrict the input slots, step their local rows, then rejoin wires."""
        last = max(wires)
        controls = {wire: 1 << i for i, wire in enumerate(reversed(wires))}
        inputs = []
        for src in range(len(columns)):
            restricted = [_ONE]
            for slot in range(1, root[2]+1):
                q, left, right = self.nodes[slot]
                if q > last:
                    item = 1, 0, slot
                elif q in controls:
                    edge = right if src & controls[q] else left
                    item = _times(edge, restricted[edge[2]])
                else:
                    item = self.branch(q, _times(left, restricted[left[2]]),
                                       _times(right, restricted[right[2]]))
                restricted.append(item)
            inputs.append(_times(root, restricted[root[2]]))
        rows = clock.apply(inputs, columns, self.combine)
        for q in reversed(wires):
            rows = [self.combine(rows[j], rows[j+1], q) for j in range(0, len(rows), 2)]
        return rows[0]

    def commit(self, root, num, den, clock, step, *, amplitude_clock=None, ranks=None):
        """Write the node table and the step's ranks in the same traversal."""
        needed = {root[2]}
        for slot in range(root[2], 0, -1):
            if slot in needed:
                _, left, right = self.nodes[slot]
                needed.update((left[2], right[2]))
        needed.discard(0)
        slots = bytearray((len(needed)+1)*_NODE.size)
        rank_width = _rank_width(self.n) if ranks is not None else 0
        fields = bytearray(WID_LEADERS * rank_width)
        if ranks is not None:
            previous = ranks.begin_step()
        ids = {0: 0}
        pool, offsets = bytearray(), {}

        def position(number):
            if number not in offsets:
                width = (number.bit_length()+8)//8
                _check(len(slots)+len(fields)+len(pool)+width+4, self.budget)
                offsets[number] = len(pool)
                pool.extend(_LENGTH.pack(width))
                pool.extend(number.to_bytes(width, "big", signed=True))
            return offsets[number]

        ranked_y = ranks is not None and ranks.suffix is not None
        if ranked_y:
            position(ranks.free)
        bits = amplitude_clock.width if amplitude_clock is not None else 0
        field = (1 << bits) | amplitude_clock.coordinate if bits else 0
        for old in sorted(needed):
            q, (a, b, l), (c, d, r) = self.nodes[old]
            offset = (len(needed)-len(ids))*_NODE.size
            _NODE.pack_into(slots, offset, q, position(a), position(b), ids[l],
                            position(c), position(d), ids[r])
            if ranks is not None:
                # _Writer imports all previous nodes at their original ids.
                # Only new branches need a merge, even if compacted ids move.
                if old < len(previous):
                    ranks.tables.append(previous[old])
                else:
                    ranks.append(q, (a, b, ids[l]), (c, d, ids[r]))
            ids[old] = len(ids)
        a, b, child = root
        if ranks is not None:
            for rank, (code, x, y) in enumerate(ranks.finish((a, b, ids[child]))):
                end = len(fields) - rank*rank_width
                size = rank_width - _WEIGHTS.size
                fields[end-rank_width:end-_WEIGHTS.size] = ((1 << self.n) | code).to_bytes(size, "big")
                _WEIGHTS.pack_into(fields, end-_WEIGHTS.size, position(x), position(y))
        cursor = position(field) if bits else 0
        if bits:
            bits |= _SIGNED_ROOT
        _NODE.pack_into(slots, len(needed)*_NODE.size, bits, position(a), position(b), ids[child],
                        position(num), position(den), cursor)
        size_field = len(pool) | (_STEP_RANKS if ranks is not None else 0)
        if ranked_y:
            size_field |= _Y_RANKS
        header = _HEADER.pack(INTEGER, self.n, size_field, len(clock), len(needed), step)
        return int.from_bytes(header + pool + slots + fields + clock, "big")


def _initial_product(operations, clock):
    """Combine independent input gates in integer pairs before joining wires."""
    factors = {}
    num = den = 1
    steps = 0
    for op in operations:
        name, wires, params = op
        if len(wires) != 1:
            operations = chain((op,), operations)
            break
        q, = wires
        columns, a, b = _matrix(name, params, 1)
        factors[q] = clock.apply(factors.get(q, (_ONE, _ZERO)), columns, None)
        steps += 1
        num *= a
        den *= b
    return factors, num, den, steps, operations


def _positions(n, operations, source, budget, *, trace, export_steps, progress=None,
               project=None, require_full=True, y_bits=None):
    """Yield snapshots only after the operation and all its rows have moved."""
    # Only exported snapshots need the entire immutable request trailer.
    # The live dependency coordinate travels in slot zero.
    clock = (source & ((1 << 64)-1)).to_bytes(8, "big")
    writer = _Writer(n, budget)
    amplitude_clock = AmplitudeClock.start(source, budget)
    # Each published step gets the complete top 16. Hidden transitions in
    # Jump and the direct Vault seek do not pay for intermediate rankings.
    ranks = StepRanks(n, suffix=work_suffix(n, y_width(n, y_bits))) if export_steps else None
    stream = iter(operations())
    if project is not None:
        from .wid_projection import split_stream
        stream, pending, active = split_stream(stream, budget, n)
    stream = instructions(stream, amplitude_clock)
    if trace:
        factors, num, den, steps = {}, 1, 1, 0
    else:
        factors, num, den, steps, stream = _initial_product(stream, amplitude_clock)
    root = _ONE
    for q in reversed(range(n)):
        zero, one = factors.get(q, (_ONE, _ZERO))
        root = writer.branch(q, _times(zero, root), _times(one, root))
    number = writer.commit(root, num, den, clock, steps, amplitude_clock=amplitude_clock, ranks=ranks)
    if export_steps:
        yield number

    def remaining():
        yield from stream
        if project is not None and pending:
            if project(IntegerState(number), pending, active) and not require_full:
                return
            yield from instructions(pending, amplitude_clock)

    for step, (name, wires, params) in enumerate(remaining(), steps+1):
        state = IntegerState(number)
        writer = _Writer(n, budget, state)
        columns, num, den = _matrix(name, params, len(wires))
        amplitude_clock.coordinate = state.amplitude_coordinate
        root = writer.apply(state.root, wires, columns, amplitude_clock)
        number = writer.commit(root, state.num*num, state.den*den, clock, step,
                               amplitude_clock=amplitude_clock, ranks=ranks)
        if export_steps:
            yield number
        if progress:
            progress("positions", step, 0, step, 0)
    if not export_steps:
        yield number


def _export(number, source):
    """Attach the full request only to a snapshot being handed to a caller."""
    size = (source.bit_length()+7)//8
    data = number.to_bytes((number.bit_length()+7)//8, "big")
    tag, n, pool, trailer, count, step = _HEADER.unpack_from(data)
    header = _HEADER.pack(tag, n, pool, size, count, step)
    return (int.from_bytes(header + data[_HEADER.size:-trailer], "big") << (8*size)) | source


class CircuitClock:
    """A live circuit. Each step advances one emitted operation and all its rows."""

    def __init__(self, n, operations, source, budget, *, y_bits=None):
        self._total = None
        self._source = source
        self._operations = operations
        self._budget = budget
        self._qubits = n
        self._y_bits = y_bits
        self._state = None
        self._positions = self._manual_positions()

    def _manual_positions(self):
        """Only a manual step or a snapshot needs the input state."""
        n, operations = self._qubits, self._operations
        if operations is None:
            from .wid_register import WidOracle

            job = WidOracle(self._source)
            n = job.qubits
            operations = job._operations(self._source, self._budget >> 20, y_bits=self._y_bits)

        def gates():
            # Look ahead at the next instruction, without evaluating it.
            stream = iter(operations())
            current = next(stream, None)
            loaded = 0
            while current is not None:
                loaded += 1
                gate, current = current, next(stream, None)
                if current is None:
                    self._total = loaded
                yield gate
            self._total = loaded

        yield from _positions(n, gates, self._source, self._budget, trace=True, export_steps=True,
                              y_bits=self._y_bits)

    @property
    def state(self):
        if self._state is None:
            self._state = IntegerState(_export(next(self._positions), self._source))
        return self._state

    @property
    def coordinate(self):
        if self._state is None:
            return AmplitudeClock.start(self._source, self._budget).coordinate
        return self._state.amplitude_coordinate

    @property
    def finished(self):
        return self._total is not None and self._state.step == self._total

    def step(self, count=1, *, progress=None, on_address=None, endpoint=None,
             rank_only=False, on_stream=None):
        """Hold on zero, advance a count, or resolve the terminal step on None."""
        if count is None:
            if isinstance(self._state, VaultState):
                return self._state
            from .wid_step import Endpoint
            from .wid_vault import vault

            if endpoint is None:
                endpoint = Endpoint.seek(self._source)
            elif endpoint.source != self._source:
                raise ValueError("The endpoint belongs to a different circuit request")
            if on_address is not None:
                on_address(endpoint.register)
            # Commit only once the terminal transfer has produced its slots.
            result = vault(self._qubits, self._state, self.coordinate, self._operations,
                           endpoint, self._budget, progress, finished=self.finished,
                           y_bits=self._y_bits, rank_only=rank_only, on_stream=on_stream)
            self._state, self._total = result, result.step
            self._positions.close()
            self._operations = self._source = None
            return result
        if (endpoint is not None or progress is not None or on_address is not None
                or rank_only or on_stream is not None):
            raise ValueError("Endpoint options require step(None)")
        count = index(count)
        if count < 0:
            raise ValueError("Expected a nonnegative circuit step count")
        # The first item is the input, before the first gate.
        for _ in range(count + (self._state is None)):
            self._state = IntegerState(_export(next(self._positions), self._source))
        return self.state

    def vault(self, *, progress=None, on_address=None, endpoint=None,
              rank_only=False, on_stream=None):
        """Advance from the current Wid step to the final amplitude slots."""
        return self.step(None, progress=progress, on_address=on_address, endpoint=endpoint,
                         rank_only=rank_only, on_stream=on_stream)


def integer_oracle(n, operations, source, budget, *, on_position=None, progress=None, trace=True,
                   project=None):
    """Drive the same operation clock used for manual circuit steps."""
    for raw in _positions(n, operations, source, budget, trace=trace,
                          export_steps=trace and on_position is not None, progress=progress,
                          project=project, require_full=on_position is not None):
        number = _export(raw, source)
        if on_position:
            on_position(number)
    return number
