"""Fixed-position amplitude fields above the reversible clock coordinate."""

from dataclasses import dataclass
from operator import index
import struct

from .wid_jump import WID_LEADERS, _positions
from .wid_precision import PROMOTE, WIDE_BYTES, decode_coefficients, encode_coefficients, wide


LIVE = b"WID\x0d"
_HEADER = struct.Struct(">4sQQQ")  # tag, qubits, capacity, clock bytes
_COMPLEX = struct.Struct(">dd")
_PRESENT, _DERIVED, _WIDE = 1, 2, 4
_COEFF_BITS = WIDE_BYTES * 8


@dataclass(frozen=True)
class FromSlot:
    """An oracle instruction to multiply an earlier amplitude by a known factor."""

    slot: int
    factor: complex = 1


def _stride(n):
    return 8 * (1 + (n + 7) // 8 + WIDE_BYTES)


def _decode(field, n):
    if not field:
        return None
    flags = field >> (_stride(n) - 8)
    word = (field >> _COEFF_BITS) & ((1 << ((n + 7) & ~7)) - 1)
    if not flags & _PRESENT or flags & ~7 or word.bit_length() > n:
        raise ValueError("Invalid Wid slot")
    encoded = (field & ((1 << _COEFF_BITS) - 1)).to_bytes(WIDE_BYTES, "big")
    if not flags & _WIDE:
        if any(encoded[:-16]):
            raise ValueError("Invalid Wid slot padding")
        encoded = encoded[-16:]
    value, = decode_coefficients(encoded, 1, 1)
    if not wide.isfinite(value):
        raise ValueError("Non-finite Wid amplitude")
    return format(word, f"0{n}b"), value, bool(flags & _DERIVED)


def relative_phase(phase, x):
    """Quadratic exponent on free coordinates, reduced modulo four."""
    power = (phase.low & x).bit_count() + 2 * (phase.high & x).bit_count()
    # Each occupied edge is visited twice.
    power += sum((phase.edges[j] & x).bit_count() for j in _positions(x))
    return 1j ** (power % 4)


@dataclass(frozen=True)
class _AffineRule:
    """Exactly the output parity constraints and the relative phases."""

    free: int
    low: int
    high: int
    signs: dict
    constrained: int
    edges: tuple

    def factor(self, word):
        bits = int(word[::-1], 2) << 1
        x = bits & self.free
        if bits & ~(self.free | self.constrained):
            return 0
        for j, row in self.signs.items():
            if ((row & (x | 1)).bit_count() ^ (bits >> j)) & 1:
                return 0
        return relative_phase(self, x)

    @classmethod
    def unpack(cls, data, n):
        # Store nontrivial rows only. A free wire is its own coordinate.
        width = (n + 8) // 8
        if len(data) < 5 * width or len(data) % width:
            raise ValueError("Invalid Wid affine rule")
        fields = [int.from_bytes(data[i:i+width], "big") for i in range(0, len(data), width)]
        free, low, high, labels, links = fields[:5]
        if (any(v.bit_length() > n+1 for v in fields)
                or (free | low | high | labels | links) & 1
                or labels & free or (low | high | links) & ~free
                or len(fields) != 5 + labels.bit_count() + links.bit_count()):
            raise ValueError("Invalid Wid affine masks")
        rows = iter(fields[5:])
        signs = {}
        edges = [0] * (n+1)
        for i in _positions(labels):
            signs[i] = next(rows)
        for i in _positions(links):
            edges[i] = next(rows)
        return cls(free, low, high, signs, labels, tuple(edges))


_BRANCH = struct.Struct(">QQBB")  # root, phase wire, final phase bit, reference leaf
_NODE = struct.Struct(">QQQQ")  # key, physical wire, low edge, high edge


@dataclass(frozen=True)
class _PhaseRule:
    """One ratio and the Boolean decision diagram identify both classes."""

    root: int
    phase: int
    bit: int
    data_mask: int
    ratios: tuple
    nodes: dict

    def factor(self, word):
        bits = int(word[::-1], 2)
        if bits & ~self.data_mask != self.bit << self.phase:
            return 0
        key = self.root
        while key > 1:
            wire, low, high = self.nodes[key]
            key = high if (bits >> wire) & 1 else low
        return self.ratios[key]

    @classmethod
    def unpack(cls, data, n):
        stop = _BRANCH.size + (n+7)//8
        if len(data) < stop + WIDE_BYTES or (len(data) - stop - WIDE_BYTES) % _NODE.size:
            raise ValueError("Invalid Wid phase rule")
        root, phase, bit, reference = _BRANCH.unpack_from(data)
        mask = int.from_bytes(data[_BRANCH.size:stop], "big")
        if phase >= n or bit > 1 or reference > 1 or mask.bit_length() > n or mask & (1 << phase):
            raise ValueError("Invalid Wid phase wires")
        ratio, = decode_coefficients(data[stop:stop+WIDE_BYTES], 1, 1)
        nodes = {}
        for key, wire, low, high in _NODE.iter_unpack(data[stop+WIDE_BYTES:]):
            if (key < 2 or wire >= n or not (mask >> wire) & 1
                    or low >= key or high >= key or key in nodes):
                raise ValueError("Invalid Wid phase node")
            nodes[key] = wire, low, high
        if ((root > 1 and root not in nodes) or
                any(k > 1 and k not in nodes for _, a, b in nodes.values() for k in (a, b))):
            raise ValueError("Missing Wid phase node")
        return cls(root, phase, bit, mask, (ratio, 1) if reference else (1, ratio), nodes)


def _independent_value(word, known):
    """For proved product outputs, use one occupied edge per differing wire."""
    for base, value in known.items():
        if not value:
            continue
        result = wide.mpc(value)
        for i, bit in enumerate(word):
            if base[i] != bit:
                changed = base[:i] + bit + base[i+1:]
                if changed not in known:
                    break
                result *= wide.mpc(known[changed]) / value
        else:
            return complex(result) if abs(result) >= PROMOTE else result
    raise ValueError("More independent amplitudes are needed for this word")


@dataclass(frozen=True)
class SlotSnapshot:
    """One immutable update. A vacant entry is distinct from a known zero."""

    register: int
    address: int
    clock_bits: int
    qubits: int
    entries: tuple
    derived: frozenset[str]
    _rule: _AffineRule | _PhaseRule | bytes | None
    _field_bits: int = 0

    def select(self, words):
        """Read stored values or derive other words without re-opening the program."""
        known = self.amplitudes
        if isinstance(words, str):
            words = words.replace(",", " ").split()
        anchor = None
        result = {}
        for word in words:
            if not isinstance(word, str) or len(word) != self.qubits or set(word) - {"0", "1"}:
                raise ValueError(f"Expected a {self.qubits}-bit word")
            if word in known:
                result[word] = known[word]
                continue
            if self._rule is None:
                raise ValueError("Requested slot is still empty and no relation is available")
            if self._rule == b"K":
                if not any(known.values()):
                    raise ValueError("The occupied basis word has not been published yet")
                result[word] = 0j
                continue
            if self._rule == b"P":
                result[word] = _independent_value(word, known)
                continue
            factor = self._rule.factor(word)
            if not factor:
                result[word] = 0j
                continue
            if anchor is None:
                for key, value in known.items():
                    if value:
                        reference = self._rule.factor(key)
                        if not reference:
                            raise ValueError("Invalid Wid anchor")
                        anchor = value / reference
                        break
                else:
                    raise ValueError("The oracle has not supplied a nonzero anchor yet")
            value = anchor * factor
            result[word] = complex(value) if abs(value) >= PROMOTE else value
        return result

    @property
    def capacity(self):
        return len(self.entries)

    @property
    def slot_bits(self):
        return self._field_bits or _stride(self.qubits)

    @property
    def amplitudes(self):
        return dict(entry for entry in self.entries if entry is not None)


def read_slots(register):
    """Decode live output slots or the fixed ranks of a step snapshot."""
    from .wid_integer import INTEGER, IntegerState

    register = index(register)
    size = (register.bit_length() + 7) // 8
    if register <= 0 or size < _HEADER.size:
        raise ValueError("Expected a live Wid integer")
    if register >> (8*(size-4)) == int.from_bytes(INTEGER, "big"):
        state = IntegerState(register)
        if state.rank_positions is None:
            raise ValueError("This snapshot has no stored step ranks")
        entries = tuple(state.rank(i) for i in range(WID_LEADERS))
        return SlotSnapshot(register, state.address, state.rank_positions.offset, state.qubits,
                            entries, frozenset(), None, state.rank_positions.stride)
    data = memoryview(register.to_bytes(size, "big"))
    tag, n, count, clock = _HEADER.unpack_from(data)
    stride = _stride(n) // 8
    if (tag != LIVE or not n or not count or not clock
            or size < _HEADER.size + stride * count + clock):
        raise ValueError("Invalid live Wid layout")
    entries, derived, seen = [], set(), set()
    end = size - clock
    for _ in range(count):
        item = _decode(int.from_bytes(data[end-stride:end], "big"), n)
        end -= stride
        if item is None:
            entries.append(None)
            continue
        word, value, inferred = item
        if word in seen:
            raise ValueError("Duplicate Wid slot")
        seen.add(word)
        if inferred:
            derived.add(word)
        entries.append((word, value))
    payload = data[_HEADER.size:end]
    if not payload:
        rule = None
    elif payload in (b"P", b"K"):
        rule = bytes(payload)
    elif payload[:1] == b"A":
        rule = _AffineRule.unpack(payload[1:], n)
    elif payload[:1] == b"B":
        rule = _PhaseRule.unpack(payload[1:], n)
    else:
        raise ValueError("Unknown Wid slot relation")
    return SlotSnapshot(register, int.from_bytes(data[-clock:], "big"), 8 * clock, n,
                        tuple(entries), frozenset(derived), rule)


class AmplitudeSlots:
    """The oracle writes one field at a time. Dependencies read the integer itself."""

    def __init__(self, qubits, capacity, clock_bits, address, on_update):
        self.n, self.capacity = qubits, capacity
        self.clock_bits, self.stride = clock_bits, _stride(qubits)
        self.mask = (1 << self.stride) - 1
        header = _HEADER.pack(LIVE, qubits, capacity, clock_bits // 8)
        self.register = (int.from_bytes(header, "big") << (clock_bits + capacity * self.stride)) | address
        self.on_update = on_update
        self.filled = 0

    def set_frame(self, signs, phase, free):
        """Attach a proved relation above the fields before the first write."""
        labels = sum(2 << i for i, row in enumerate(signs) if row and not free & (2 << i))
        links = sum(1 << i for i, edge in enumerate(phase.edges) if edge)
        fields = [free, phase.low, phase.high, labels, links]
        fields.extend(signs[i-1] for i in _positions(labels))
        fields.extend(phase.edges[i] for i in _positions(links))
        width = (self.n + 8) // 8
        self._set_rule(b"A" + b"".join(v.to_bytes(width, "big") for v in fields))

    def set_product(self):
        self._set_rule(b"P")

    def set_basis(self):
        """Once the single occupied word is present, every other word is zero."""
        self._set_rule(b"K")

    def set_phase(self, readout, bit):
        a, b = readout.values
        reference = int(abs(b) > abs(a))
        ratio = wide.mpc(a) / b if reference else wide.mpc(b) / a
        _, payload = encode_coefficients([ratio])
        mask = sum(1 << q for q in readout.wires)
        nodes = b"".join(_NODE.pack(k, readout.wires[pos], lo, hi)
                         for k, (pos, lo, hi, _) in readout.nodes.items() if k > 1)
        header = _BRANCH.pack(readout.root, readout.phase, bit, reference)
        data = header + mask.to_bytes((self.n+7)//8, "big") + payload + nodes
        self._set_rule(b"B" + data)
        return _PhaseRule.unpack(memoryview(data), self.n)

    def _set_rule(self, data):
        if self.filled:
            raise ValueError("Cannot change a live layout")
        top = self.clock_bits + self.capacity * self.stride
        header = self.register >> top
        self.register = ((header << (top + 8*len(data))) | (int.from_bytes(data, "big") << top)
                         | (self.register & ((1 << self.clock_bits) - 1)))

    def _offset(self, slot):
        slot = index(slot)
        if not 0 <= slot < self.capacity:
            raise ValueError("Oracle slot outside this request")
        return self.clock_bits + slot * self.stride

    def value(self, slot):
        item = _decode((self.register >> self._offset(slot)) & self.mask, self.n)
        if item is None:
            raise ValueError(f"Oracle slot {slot} is still empty")
        return item[1]

    def put(self, slot, word, value, *, derived=False, replace=False):
        shift = self._offset(slot)
        if isinstance(value, FromSlot):
            value = self.value(value.slot) * value.factor
            derived = True
        flags = _PRESENT | (_DERIVED if derived else 0)
        if isinstance(value, (wide.mpc, wide.mpf)):
            value = wide.mpc(value)
            flags |= _WIDE
            _, payload = encode_coefficients([value])
        else:
            value = complex(value)
            payload = _COMPLEX.pack(value.real, value.imag)
        if not wide.isfinite(value):
            raise ValueError("Oracle returned a non-finite amplitude")
        field = (flags << (self.stride - 8)) | (int(word, 2) << _COEFF_BITS) | int.from_bytes(payload, "big")
        if replace:
            self.register &= ~(self.mask << shift)
        elif (self.register >> shift) & self.mask:
            raise ValueError("Oracle slot already filled")
        else:
            self.filled += 1
        self.register |= field << shift
        if self.on_update is not None:
            self.on_update(self.register)
        return value
