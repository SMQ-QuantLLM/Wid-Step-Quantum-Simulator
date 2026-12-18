"""Seek the Wid clock once and publish only the final amplitude slots."""

from .wid_integer import VaultState
from .wid_jump import WID_LEADERS, WidWorkspaceExceeded, _check, _connected_groups
from .wid_network import NETWORK_QUBITS, fixed_words, selected_rows
from .wid_precision import PROMOTE, wide
from .wid_readout import _by_probability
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


def _jump_record(n, gates, limit, target, budget, *, rank_only=False):
    """Use Jump's automatic readout on the gates addressed by the single Vault seek."""
    from .wid_register import _leader_record, _word_record, read_top

    slots = AmplitudeSlots(n, limit, AmplitudeClock.width, target, None)
    ranked = _leader_record(n, lambda: iter(gates), limit, budget, slots, direct=True)
    if ranked is not None:
        if rank_only:
            rows = _by_probability(read_top(ranked, limit=None).items(), limit)
            return _word_record(n, rows, requested=False)
        return ranked

    if rank_only:
        return None
    # Fixed words are only available in automatic, unranked readout.
    rows = selected_rows(n, gates, fixed_words(n, limit), budget)
    if rows is not None:
        return _word_record(n, list(rows), requested=True)
    return None


def _ranking(n, gates, limit, budget, endpoint, on_stream):
    """Use a single complete register for each independent operator."""
    if 64 << n <= budget:
        from .wid_radix import radix_rows

        return radix_rows(n, gates, limit, budget, endpoint, on_stream)
    from .wid_spectrum import frame_ranking

    try:
        return frame_ranking(n, gates, limit, budget, endpoint, on_stream)
    except WidWorkspaceExceeded:
        # Read-only controls can certify the global winners without storing
        # all independent coefficients of the Clifford frame.
        from .wid_bounds import bounded_rows

        rows = bounded_rows(n, gates, None, limit, budget)
        if rows is None:
            raise
        return rows


def _rows(n, gates, words, limit, budget, suffix=None, *, on_stream=None):
    from .wid_bounds import bounded_rows

    try:
        rows = bounded_rows(n, gates, words, limit, budget, suffix=suffix)
    except WidWorkspaceExceeded:
        rows = None
    if rows is None and words is not None and _wide(n, budget):
        rows = selected_rows(n, gates, words, budget)
    if rows is None:
        from .wid_spectrum import spectrum_rows

        rows = spectrum_rows(n, gates, words, limit, budget, suffix, on_stream=on_stream)
    return rows


def _independent(n, groups, words, limit, budget, suffix=None, *, on_stream=None, endpoint=None):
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
            values = dict(_rows(len(wires), program, local, limit, budget, on_stream=on_stream))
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
        if endpoint is not None:
            entries = _ranking(len(wires), program, limit, budget, endpoint, on_stream)
        else:
            entries = _rows(len(wires), program, None, limit, budget, fixed, on_stream=on_stream)
        for bits, amp in entries:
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


def vault(n, state, start, operations, endpoint, budget, progress, *, finished=False, y_bits=None,
          rank_only=False, on_stream=None):
    """Resolve the transfer addressed by the terminal step."""
    from .wid_bounds import basis_output, basis_rows
    from .wid_register import _bitstrings, _request, _word_record

    text, _, _, top, _, words = _request(endpoint.source, with_words=True)
    if sum((y_bits is not None, words is not None, rank_only)) > 1:
        raise ValueError("Choose either top states, explicit words or a y ranking.")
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
            record = _jump_record(n, gates, limit, target, available, rank_only=rank_only)
            if record is not None:
                return VaultState(record, n, tick, target)
        if words is None and suffix is None:
            groups = _connected_groups(gates) if 64 << n > available else ()
            if groups and (len(groups) > 1 or len(groups[0][0]) < n):
                rows = _independent(n, groups, None, limit, available, endpoint=endpoint,
                                    on_stream=on_stream)
            else:
                rows = _ranking(n, gates, limit, available, endpoint, on_stream)
            record = _word_record(n, rows, requested=False)
            return VaultState(record, n, tick, target)
        groups = _connected_groups(gates) if _wide(n, available) else ()
        if len(groups) > 1:
            rows = _independent(n, groups, words, limit, available, suffix, on_stream=on_stream)
        else:
            rows = _rows(n, gates, words, limit, available, suffix, on_stream=on_stream)
    elif state is not None:
        rows = state.iter_amplitudes(words=words, limit=limit, y_bits=y_bits)
    elif suffix is not None:
        rows = []
    else:
        zero = "0"*n
        rows = [(word, int(word == zero)) for word in (words or [zero])]

    entries = _by_probability(rows, limit) if rank_only else list(rows)
    record = _word_record(n, entries, requested=words is not None, y_bits=y_bits)
    return VaultState(record, n, tick, target, y_bits)
