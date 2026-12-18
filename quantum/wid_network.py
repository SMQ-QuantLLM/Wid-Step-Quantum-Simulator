"""Fixed output positions for wide circuits with a narrow interaction boundary.

A controlled gate has two terms, P0 x I + P1 x U. The matching integer
fields on its two wires carry one common binary index. Close each index as
soon as both ends are present. Only the current boundary remains live.
"""

from collections import Counter
from operator import index
import struct

import numpy as np

from ..clock import advance
from ..positions import Positions
from .wid_jump import _check, _local_unitary
from .wid_step import AmplitudeClock, instructions


NETWORK = b"WID\x0f"
NETWORK_QUBITS = 24
_HEADER = struct.Struct(">4sQQQQ")  # tag, wires, fields per wire, clock bytes, gate step
_FIELD = struct.Struct(">Q64s")     # link and role, preceding two-by-two gate product
_BITS = 8 * _FIELD.size
_IDENTITY = np.eye(2, dtype=complex)
_TARGETS = {"CX": 2, "CY": 3, "CZ": 4, "CH": 5}
_MATRICES = {code: _local_unitary(name[1:], (), 2) for name, code in _TARGETS.items()}


def _boundary(ports, order, opened=()):
    """Maximum number of live binary indices for this wire order."""
    live = set()
    width = 0
    for q in order:
        live.symmetric_difference_update(ports[q])
        if q in opened:
            live.add(-q-1)
        width = max(width, len(live), len(ports[q])+1)
    return width


def _wire_order(ports, distances):
    """For regularly numbered grids, sweep along the shorter cross section."""
    n = len(ports)
    order = list(range(n))
    width = _boundary(ports, order)
    for stride, _ in distances.most_common(4):
        if stride > 1:
            columns = sorted(range(n), key=lambda q: (q % stride, q // stride))
            current = _boundary(ports, columns)
            if current < width:
                order, width = columns, current
    return order, width


def _matrix(raw):
    return np.frombuffer(raw, dtype=">c16").reshape(2, 2) if any(raw) else _IDENTITY


def _layers(n, gates, budget):
    """Check the interaction boundary before allocating local products."""
    ports = [[] for _ in range(n)]
    distances = Counter()
    links = 0
    for name, wires, _ in gates:
        if len(wires) == 1:
            continue
        if name not in _TARGETS or len(wires) != 2 or wires[0] == wires[1]:
            return None
        a, b = wires
        links += 1
        ports[a].append(links)
        ports[b].append(links)
        distances[abs(a-b)] += 1
        if max(len(ports[a]), len(ports[b])) >= budget.bit_length()-6:
            return None
    if links < n-1:
        return None
    _, width = _wire_order(ports, distances)
    if 64 << width > budget:
        return None
    return max(map(len, ports))+1


def fixed_words(n, limit):
    """Jump's automatic output positions when there is no source ranking."""
    return [format(i, f"0{n}b") for i in range(min(index(limit), 1 << n))]


def selected_rows(n, gates, words, budget):
    """Contract selected output rows directly, without a network integer."""
    if _layers(n, gates, budget) is None:
        return None
    inputs = _wire_inputs(n, 0, b"", reversed(gates), budget)
    return _block_values(words, *inputs)


def build_network(n, operations, source, budget, on_position=None, trace=False, project=None):
    """Write local products and shared control IDs directly into fixed slots."""
    layers = _layers(n, operations(), budget)
    if layers is None:
        return None
    clock = (source.bit_length()+7)//8
    _check(n*layers*_FIELD.size + clock, budget)
    shift = 8*clock + _BITS*n*layers
    offsets = list(range(n))
    fields = Positions(source, _BITS, 8*clock)
    cursor = AmplitudeClock.start(source, budget)

    def snapshot(step):
        header = _HEADER.pack(NETWORK, n, layers, clock, step)
        return (int.from_bytes(header, "big") << shift) | fields.integer

    def stream():
        if project is None:
            yield from instructions(operations(), cursor, issue=True)
            return
        from .wid_projection import split_stream
        prefix, pending, active = split_stream(operations(), budget, n)
        yield from instructions(prefix, cursor, issue=True)
        if pending and project(NetworkState(snapshot(step)), pending, active) and on_position is None:
            return
        yield from instructions(pending, cursor, issue=True)

    if trace and on_position:
        on_position(snapshot(0))
    link = step = 0
    for step, (name, wires, args) in enumerate(stream(), 1):
        if len(wires) == 1:
            slot = offsets[wires[0]]
            raw = fields.read(slot).to_bytes(_FIELD.size, "big")
            value = _local_unitary(name, args, 2) @ _matrix(raw[8:])
            fields = fields.write(slot, int.from_bytes(value.astype(">c16").tobytes(), "big"))
        else:
            link += 1
            for q, role in zip(wires, (1, _TARGETS[name])):
                slot = offsets[q]
                fields = fields.write(slot, fields.read(slot) | ((8*link+role) << 512))
                offsets[q] += n
        if trace and on_position:
            on_position(snapshot(step))
    number = snapshot(step)
    if on_position and not trace:
        on_position(number)
    return number


class NetworkState:
    """A self-contained wire register. Output words select boundary conditions."""

    def __init__(self, register):
        register = index(register)
        size = (register.bit_length()+7)//8
        if register <= 0 or size < _HEADER.size:
            raise ValueError("Expected a Wid network integer")
        data = memoryview(register.to_bytes(size, "big"))
        tag, n, layers, clock, step = _HEADER.unpack_from(data)
        from .wid_integer import _HEADER as vault_header, _RANKED_POOL, vault_fields
        start = _HEADER.size
        self.vault_record = None
        if layers & _RANKED_POOL:
            self.vault_record, coordinate, step = vault_fields(register)
            _, _, pool, _, layers, _ = vault_header.unpack_from(data)
            start = vault_header.size + (pool & ~_RANKED_POOL)
        if (tag != NETWORK or not n or not layers or not clock
                or size != start + n*layers*_FIELD.size + clock):
            raise ValueError("Invalid Wid network layout")
        self.qubits, self.layers, self.step = n, layers, step
        self.positions = Positions(register, _BITS, 8*clock)
        source = int.from_bytes(data[-clock:], "big")
        self.address = advance(8*clock, source, -1)
        self.amplitude_bits = AmplitudeClock.width
        seed = AmplitudeClock.start(source, 0).coordinate
        self.amplitude_coordinate = advance(self.amplitude_bits, seed, -step)
        if self.vault_record is not None and self.amplitude_coordinate != coordinate:
            raise ValueError("Invalid Wid network endpoint")
        self._data = data[start:size-clock]

    @property
    def register(self):
        return self.positions.integer

    def _wires(self, budget, tail=()):
        n = self.qubits
        start = advance(self.amplitude_bits, self.amplitude_coordinate, len(tail))
        cursor = AmplitudeClock(start, budget)
        backward = instructions(reversed(tail), cursor, issue=True)
        return _wire_inputs(n, self.layers, self._data, backward, budget)

    def iter_amplitudes(self, *, words=None, limit=16, budget=1 << 30, tail=()):
        """Yield completed output blocks while retaining the shared wire fields."""
        n = self.qubits
        if words is None:
            words = fixed_words(n, limit)
        if not words or any(len(w) != n or set(w) - {"0", "1"} for w in words):
            raise ValueError(f"Expected {n}-bit output positions")
        if self.vault_record is not None and not tail:
            from .wid_register import read_top
            stored = read_top(self.vault_record)
            if all(word in stored for word in words):
                for word in words:
                    yield word, stored[word]
                return
        yield from _block_values(words, *self._wires(budget, tail))

    def read(self, *, words=None, limit=16, budget=1 << 30):
        return dict(self.iter_amplitudes(words=words, limit=limit, budget=budget))


def _wire_inputs(n, layers, data, backward, budget):
    ports = [[] for _ in range(n)]
    endpoints, distances = {}, Counter()
    # The output rows face the input columns at the cut. Use disjoint
    # link numbers on the two sides, including for repeated wire pairs.
    rows = [[] for _ in range(n)]
    for link, (name, wires, args) in enumerate(backward, n*layers+1):
        if len(wires) == 1:
            rows[wires[0]].append((0, _local_unitary(name, args, 2)))
        else:
            a, b = wires
            distances[abs(a-b)] += 1
            rows[a].append((link, None))
            rows[b].append((link, _MATRICES[_TARGETS[name]]))
    local = []
    used = 0
    for q in range(n):
        state = np.array([[1., 0.]], complex)
        for slot in range(q, n*layers, n):
            token, raw = _FIELD.unpack_from(data, len(data)-(slot+1)*_FIELD.size)
            if any(raw):
                state = state @ _matrix(raw).T
            if not token:
                break
            link, role = divmod(token, 8)
            if not link or not 1 <= role <= 5 or link in ports[q]:
                raise ValueError("Invalid Wid interaction field")
            if link in endpoints:
                other, previous = endpoints.pop(link)
                if (role == 1) == (previous == 1):
                    raise ValueError("Unmatched Wid control")
                distances[abs(q-other)] += 1
            else:
                endpoints[link] = q, role
            ports[q].append(link)
            _check(used + 4*state.nbytes, budget)
            if role == 1:
                state = np.stack((state*[1., 0.], state*[0., 1.]), axis=1).reshape(-1, 2)
            else:
                state = np.stack((state, state @ _MATRICES[role].T), axis=1).reshape(-1, 2)
        if rows[q]:
            # Keep the output bit as the first axis until the row meets
            # its input. Multiplication uses U, including complex phases.
            row = _IDENTITY
            for link, matrix in rows[q]:
                if not link:
                    row = row @ matrix
                    continue
                ports[q].append(link)
                _check(used + state.nbytes + 4*row.nbytes, budget)
                parts = ((row*[1., 0.], row*[0., 1.]) if matrix is None
                         else (row, row @ matrix))
                row = np.stack(parts, axis=1).reshape(-1, 2)
            _check(used + state.nbytes * len(row), budget)
            state = (state @ row.T).reshape(len(state), 2, -1).swapaxes(1, 2)
        used += state.nbytes
        local.append(state.reshape((2,)*(len(ports[q])+1)))
    if endpoints:
        raise ValueError("Unpaired Wid interaction")
    order, width = _wire_order(ports, distances)
    _check(used + (64 << width), budget)
    return local, ports, order, budget-used


def _block_values(words, local, ports, order, available):
    n = len(local)

    def block(group):
        opened = {q for q in range(n) if any(w[q] != group[0][q] for w in group[1:])}
        # Leave a short output suffix as open indices. Split unrelated
        # requests instead of expanding their Cartesian product.
        if len(group) > 1 and ((1 << len(opened)) > 2*len(group)
                               or 64 << _boundary(ports, order, opened) > available):
            middle = len(group)//2
            yield from block(group[:middle])
            yield from block(group[middle:])
            return
        boundary = np.array(1.+0j)
        labels = []
        for q in order:
            incoming = ports[q]
            shared = [i for i in incoming if i in labels]
            axes = ([labels.index(i) for i in shared], [incoming.index(i) for i in shared])
            site = local[q] if q in opened else local[q][..., int(group[0][q])]
            boundary = np.tensordot(boundary, site, axes=axes)
            labels = [i for i in labels if i not in shared] + [i for i in incoming if i not in shared]
            if q in opened:
                labels.append(-q-1)
        for word in group:
            yield word, complex(boundary[tuple(int(word[-label-1]) for label in labels)])

    yield from block(words)
