"""Exact Wid leaders computed from a stream of source operations."""

from functools import lru_cache
from itertools import chain

import numpy as np

from ._clifford import _affine_frame
from .wid_jump import _local_unitary, _matrix, _mix_rows, _positions, _scatter
from .wid_precision import SCALE_BITS, uniform_scale, wide
from .wid_slots import FromSlot, relative_phase


def macro_reader(registry):
    """Compose each small parameterized gate once, including nested calls."""
    from .qasm import _qasm_eval, _qasm_gate

    @lru_cache(maxsize=256)
    def resolve(name, params):
        definition = registry[name]
        env = dict(zip(definition.params, params))
        n = len(definition.qubits)
        size = 1 << n
        # Each batch item is one input column of the local operator.
        table = np.eye(size, dtype=complex).reshape((size,) + (2,)*n)
        for op in definition.body:
            wires = tuple(definition.qubit_pos[q] for q in op.operands)
            args = tuple(_qasm_eval(expr, env) for expr in op.params)
            if len(set(wires)) != len(wires) or not all(np.isfinite(args)):
                raise ValueError(f"Invalid operation in gate {name}")
            if op.name in registry:
                gate, args = resolve(op.name, args)
            else:
                gate, args = _qasm_gate(op.name, args)
            if len(definition.body) == 1 and wires == tuple(range(n)):
                return gate, tuple(args)
            _mix_rows(table, [(gate, wires, tuple(args))], n)
        matrix = table.reshape(size, size).T
        # Repeated squaring can amplify roundoff in the column norms.
        matrix = matrix @ (1.5*np.eye(size) - .5*(matrix.conj().T @ matrix))
        return "_UNITARY", tuple(matrix.ravel())

    return resolve


def streamed_paths(n, operations, progress, *, fallback=False):
    """Plan path estimates for a connected, deeply mixed source.

    Keep short cones, sparse preparations, chains and inverse pairs on
    their specialized readouts. Only wire summaries survive the first scan.
    """
    from .wid_jump import _PathPopulation, _WORKING_TERMS, _path_transition

    if not fallback and n <= 16:
        return None
    cones = [1 << q for q in range(n)]
    neighbours = [0] * n
    first = np.tile(np.eye(2, dtype=complex), (n, 1, 1))
    local = first.copy()
    for i, (name, wires, params) in enumerate(operations()):
        if progress and i % 256 == 0:
            progress("gates", i, 0, i, 0)
        if len(wires) == 1:
            q, = wires
            local[q] = _local_unitary(name, params, 2) @ local[q]
            continue
        inputs = 0
        mask = sum(1 << q for q in wires)
        for q in wires:
            inputs |= cones[q]
        for q in wires:
            if not neighbours[q]:
                first[q] = local[q]
            cones[q] = inputs
            neighbours[q] |= mask ^ (1 << q)
            local[q] = np.eye(2)
    if not fallback and (any(c.bit_count() <= 16 for c in cones) or
            all(adj.bit_count() <= 2 for adj in neighbours)):
        return None
    reached = pending = 1
    while pending:
        bit = pending & -pending
        pending ^= bit
        new = neighbours[bit.bit_length()-1] & ~reached
        pending |= new
        reached |= new
    if not fallback and reached.bit_count() != n:
        return None
    mixed = (np.abs(first[:, 0, 0] * first[:, 1, 0]) > 1e-12)
    if not fallback and (mixed.sum() < _WORKING_TERMS.bit_length() or
            np.any(np.abs(local[:, 0, 0] * local[:, 1, 0]) < 1e-12) or
            np.allclose(local @ first, np.eye(2))):
        return None

    population = _PathPopulation(n, {0: (1, 0)}, (), ())

    def transitions():
        # Local gates on separate wires commute. Flush each 2x2 product
        # only at its next interaction. Remaining products are the readout.
        pending = {}
        for i, (name, wires, params) in enumerate(operations()):
            if progress and i % 256 == 0:
                progress("gates", i, 0, i, 0)
            if len(wires) == 1:
                q, = wires
                u = _local_unitary(name, params, 2)
                pending[q] = u @ pending[q] if q in pending else u
                continue
            for q in wires:
                if q in pending:
                    args = tuple(pending.pop(q).ravel())
                    yield (q,), *_path_transition("_UNITARY", args, 1)
            yield wires, *_path_transition(name, params, len(wires))

    population.tail = local
    population.ops = transitions()
    return population


def _finish(bits, values, tail):
    """A monomial suffix maps every input to a different word of equal weight."""
    for name, wires, params in tail:
        columns, a, b = _matrix(name, params, len(wires))
        if any(len(col) != 1 for col in columns):
            return None  # Another mixer could change the ranking.
        codes = bits[:, wires[0]].copy()
        for wire in wires[1:]:
            codes = 2 * codes + bits[:, wire]
        targets = np.empty(len(columns), np.uint8)
        phases = np.empty(len(columns), complex)
        for i, ((dest, x, y),) in enumerate(columns):
            targets[i] = dest
            phases[i] = complex(x*a/b, y*a/b)
        values *= phases[codes]
        dest = targets[codes]
        for j, wire in enumerate(reversed(wires)):
            bits[:, wire] = (dest >> j) & 1
    order = np.argsort(-np.abs(values), kind="stable")
    return bits[order], values[order]


def _frame_data(n, operations):
    """Consume the Clifford prefix and retain the first unsupported operation."""
    tail = []

    def updates():
        for name, wires, params in operations:
            if len(set(wires)) != len(wires):
                raise ValueError(f"Repeated wire in {name}")
            a = wires[0]
            if name == "H":
                yield "H", a, 0
            elif name in ("CX", "CZ"):
                yield name, a, wires[1]
            elif name in ("S", "SDG", "Z"):
                yield "S", a, {"S": 1, "SDG": -1, "Z": 2}[name]
            elif name == "X":
                yield "H", a, 0
                yield "S", a, 2
                yield "H", a, 0
            elif name not in ("ID", "I"):
                tail.append((name, wires, params))
                return

    signs, phase, free = _affine_frame(n, updates())
    return signs, phase, free, tail


def _anchor(phase, rank):
    extended = rank >= 2 * SCALE_BITS
    scale = uniform_scale(rank) if extended else 2. ** (-rank / 2)
    base = phase.phase / abs(phase.phase)
    if extended:
        base = wide.mpc(base)
    return base * scale


def frame_slots(n, operations, slots, rows, *, whole):
    """Recover an arbitrary set of Clifford words from one occupied field."""
    signs, phase, free, tail = _frame_data(n, operations)
    if tail:
        return False
    if whole:
        slots.set_frame(signs, phase, free)
    anchor = None
    for i, word, row, suffix in rows:
        x = (int.from_bytes(np.packbits(row, bitorder="little"), "little") << 1) & free
        if any(((mask & (x | 1)).bit_count() & 1) != bit for mask, bit in zip(signs, row)):
            slots.put(i, word, 0)
            continue
        factor = relative_phase(phase, x) * suffix
        if anchor is None:
            anchor, reference = i, factor
            slots.put(i, word, _anchor(phase, free.bit_count()) * factor)
        else:
            slots.put(i, word, FromSlot(anchor, factor / reference))
    return True


def _permutation_suffix(operations, window):
    """Prove a label/phase map before requesting any initial coefficients."""
    result = []
    for op in operations:
        name, wires, params = op
        if 192*(len(result)+1) > window:
            return None
        columns, _, _ = _matrix(name, params, len(wires))
        if any(len(col) != 1 for col in columns):
            return None
        result.append(op)
    return result


def _frame_leaders(n, operations, limit, slots=None, window=0):
    """All assignments of the free Clifford coordinates have the same mass."""
    signs, phase, free, tail = _frame_data(n, operations)
    if slots is not None and tail:
        tail = _permutation_suffix(chain(tail, operations), window)
        if tail is None:
            return None, False
    rank = free.bit_count()
    count = min(limit, 1 << rank)
    bits = np.empty((count, n), np.uint8)
    values = np.empty(count, object if rank >= 2 * SCALE_BITS else complex)
    anchor = _anchor(phase, rank)
    if slots is not None and not tail:
        slots.set_frame(signs, phase, free)
    # Use complementary pairs to spread a tie across the free coordinates.
    positions = tuple(_positions(free))[:(count - 1).bit_length()]
    for i in range(count):
        x = _scatter(i >> 1, positions) ^ (free if i & 1 else 0)
        bits[i] = [((row & (x | 1)).bit_count() & 1) for row in signs]
        factor = relative_phase(phase, x)
        if slots is not None and not tail:
            word = (bits[i] + 48).tobytes().decode("ascii")
            values[i] = slots.put(i, word, FromSlot(0, factor) if i else anchor)
        else:
            values[i] = anchor * factor
    return _finish(bits, values, chain(tail, operations)), (1 << rank) > limit


def _commute_h(states, tail, window):
    """Move a terminal H layer through an XOR network using H X H = Z.

    Conjugating both ends of a CNOT reverses the control and target.
    A partial layer crossing only one end cannot use this identity.
    """
    network = []
    for name, wires, params in tail:
        if name == "H":
            break
        if name not in ("CX", "X", "Z", "SWAP", "I", "ID") or (len(network)+1)*192 > window:
            return chain(network, [(name, wires, params)], tail)
        network.append((name, wires, params))
    else:
        return iter(network)
    layer = {wires[0]}
    for op in tail:
        if op[0] != "H":
            suffix = chain([op], tail)
            break
        layer.symmetric_difference_update(op[1])
    else:
        suffix = ()
    for j, (name, wires, params) in enumerate(network):
        if len(wires) == 2 and ((wires[0] in layer) != (wires[1] in layer)):
            return None
        if wires[0] in layer:
            if name == "CX":
                wires = tuple(reversed(wires))
            elif name in ("X", "Z"):
                name = "Z" if name == "X" else "X"
            network[j] = name, wires, params
    h = _local_unitary("H", (), 2)
    for wire in layer:
        states[wire] = h @ states.get(wire, (1., 0.))
    return chain(network, suffix)


def local_prefix(operations):
    """Collect independent single-wire operations up to the first coupling."""
    states = {}
    for op in operations:
        name, wires, params = op
        if len(wires) != 1:
            tail = chain((op,), operations)
            break
        q, = wires
        states[q] = _local_unitary(name, params, 2) @ states.get(q, (1., 0.))
    else:
        tail = ()
    return states, tail


def _product_leaders(n, operations, limit, slots=None, window=0):
    """Find the strongest independent products before transforming their labels."""
    from .wid_jump import _OracleGroup
    from .wid_register import _sparse_products

    states, tail = local_prefix(operations)
    if slots is not None:
        if not tail:
            slots.set_product()
        else:
            tail = _commute_h(states, tail, window)
            if tail is not None:
                tail = _permutation_suffix(tail, window)
            if tail is None:
                return None
    factors = [((q,), _OracleGroup.from_state(state)) for q, state in states.items()]
    bits, values = _sparse_products(factors, n, limit)
    return _finish(bits, values, tail)


def source_leaders(n, operations, limit, window, progress, *, allow_ties, allow_dense=True, slots=None,
                   direct=False):
    """Read a restartable source without creating an invocation or transition list."""
    def calls():
        for i, op in enumerate(operations()):
            if progress and i % 256 == 0:
                progress("gates", i, 0, i, 0)
            yield op

    # Account for the bit rows, phase adjacency and returned words before
    # constructing a frame. A product state only needs linear storage.
    if n * (512 + (n + 2) // 3) <= window:
        result, tied = _frame_leaders(n, calls(), limit, slots, window)
        if result is not None:
            # Keep the seeded tie-break for regular OpenQASM 2 archives.
            # Direct jumps and indexed sources can take any members of a tie.
            if tied and not allow_ties:
                return None
            return result
    if n * 1024 <= window:
        # The general frame treats work-wire flips as independent axes.
        # Prove the Boolean oracle first, while those wires are still explicit.
        from .wid_phase_oracle import phase_prefix
        phase = phase_prefix(calls(), n, window, limit, progress, direct=direct)
        if phase is not None:
            readout, suffix = phase
            ranked = _finish(readout.words, readout.amplitudes, suffix)
            if ranked is not None:
                bits, amps = ranked
                bits, amps = bits[:limit], amps[:limit]
                # A suffix confined to the phase wire contributes a common
                # phase and leaves the two decision classes intact.
                if (slots is not None and hasattr(readout, "coefficient_class")
                        and all(tuple(wires) == (readout.phase,) for _, wires, _ in suffix)):
                    rule = slots.set_phase(readout, int(bits[0, readout.phase]))
                    for i, row in enumerate(bits):
                        word = (row + 48).tobytes().decode("ascii")
                        if not i:
                            reference = rule.factor(word)
                            slots.put(0, word, amps[0])
                        else:
                            factor = rule.factor(word) / reference
                            if amps.dtype != object:
                                factor = complex(factor)
                            slots.put(i, word, FromSlot(0, factor))
                return bits, amps
        result = _product_leaders(n, calls(), limit, slots, window)
        if result is not None:
            return result
        if slots is not None:
            return None
        from .wid_frame import frame_leaders
        return frame_leaders(n, calls, limit, window, allow_dense=allow_dense)
    return None
