"""Seek the Wid clock once and publish only the final amplitude slots."""

from .wid_integer import VaultState
from .wid_jump import WID_LEADERS, WidWorkspaceExceeded, _check, _connected_groups
from .wid_network import NETWORK_QUBITS, fixed_words, selected_rows
from .wid_precision import PROMOTE, wide
from .wid_slots import AmplitudeSlots
from .wid_step import AmplitudeClock, work_suffix, y_width


def _local_suffix(n, wires, suffix):
    """Restrict a fixed suffix to a sorted subset of the output wires."""
    if suffix is None:
        return None
    first = n - len(suffix)
    return "".join(suffix[q-first] for q in wires if q >= first)


def _missing_one(n, active, suffix):
    return suffix and any(bit == "1" and q not in active
                          for q, bit in enumerate(suffix, n-len(suffix)))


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


def _rows(n, gates, words, limit, budget, suffix=None):
    from .wid_bounds import bounded_rows

    try:
        rows = bounded_rows(n, gates, words, limit, budget, suffix=suffix)
    except WidWorkspaceExceeded:
        rows = None
    if rows is None and words is not None and _wide(n, budget):
        rows = selected_rows(n, gates, words, budget)
    if rows is None:
        from .wid_spectrum import spectrum_rows

        rows = spectrum_rows(n, gates, words, limit, budget, suffix)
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
            values = dict(_rows(len(wires), program, local, limit, budget))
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
        for bits, amp in _rows(len(wires), program, None, limit, budget, fixed):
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


def vault(n, state, start, operations, endpoint, budget, progress, *, finished=False, y_bits=None):
    """Resolve the transfer addressed by the terminal step."""
    from .wid_bounds import basis_output, basis_rows
    from .wid_register import _bitstrings, _request, _word_record

    text, _, _, top, _, words = _request(endpoint.source, with_words=True)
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
    target, remaining = endpoint.span(start, previous, tick)
    if remaining:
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
            rows = _rows(n, gates, words, limit, available, suffix)
    elif state is not None:
        rows = state.iter_amplitudes(words=words, limit=limit, y_bits=y_bits)
    elif suffix is not None:
        rows = []
    else:
        zero = "0"*n
        rows = [(word, int(word == zero)) for word in (words or [zero])]

    record = _word_record(n, list(rows), requested=words is not None, y_bits=y_bits)
    return VaultState(record, n, tick, target, y_bits)
