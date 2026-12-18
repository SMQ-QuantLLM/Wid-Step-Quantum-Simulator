"""Direct readout of populated fields in a saved Wid integer."""

from heapq import nsmallest
from operator import index

from .wid_integer import INTEGER, IntegerState, VaultState, vault_fields
from .wid_jump import WID_LEADERS, WidJumpUnavailable
from .wid_precision import PROMOTE, coefficient_layout, wide
from .wid_slots import LIVE, read_slots


def _result_field(register, tag):
    """Extract the high record from (record << input_bits) | request."""
    from .wid_register import _LAYOUT, _START, _Y_LAYOUT, _Y_RANKED

    layout = _Y_LAYOUT if tag == _Y_RANKED else _LAYOUT
    size = (register.bit_length() + 7) // 8
    head = 8 + layout.size  # tag and CRC precede the dimensions
    if size < head:
        raise ValueError("Truncated Wid result")
    header = (register >> (8*(size-head))).to_bytes(head, "big")
    n, field, *_ = layout.unpack_from(header, 8)
    count, coefficient_bytes = coefficient_layout(field)
    length = head + count*((n+7)//8 + coefficient_bytes)
    if length == size:
        return register
    shift = 8*(size-length)
    if shift < 64 or (register >> (shift-32)) & 0xffffffff != int.from_bytes(_START, "big"):
        raise ValueError("Invalid Wid result length or request trailer")
    # _ranked_fields checks the CRC of the record itself. No instruction
    # or clock field from the low request participates in this read.
    return register >> shift


def _by_probability(entries, limit):
    """Largest |amplitude|² first, breaking ties by the displayed word."""
    def key(item):
        word, amp = item
        real, imag = amp.real, amp.imag
        if 0 < max(abs(real), abs(imag)) < PROMOTE:
            # Keep tiny nonzero probabilities distinct when squaring.
            real, imag = wide.mpf(real), wide.mpf(imag)
        return -(real*real + imag*imag), word

    return nsmallest(limit, entries, key=key)


def read_vault(register, *, limit=None, words=None, y_bits=None, rank_only=False):
    """Read a result integer, a published Step, or the occupied live slots.

    A request holds source text and settings only. A position without rank
    slots cannot be promoted to a completed result by reading its address.
    With rank_only, rank the available rows before applying the limit.
    Explicit selections retain their selection tag even when reordered.
    """
    from .wid_register import (_END, _RANKED_SHOTS, _SELECTED, _START, _VAULT_RECORDS,
                               _ranked_fields, _stored_words, _tag, _word_record,
                               read_run, read_top)

    register = index(register)
    if rank_only:
        if words is not None or y_bits is not None:
            raise ValueError("Choose either top states, explicit words or a y ranking.")
        limit = WID_LEADERS if limit is None else min(index(limit), WID_LEADERS)
    if limit is not None:
        limit = index(limit)
        if limit < 1:
            raise ValueError("Top states must be positive")
    tag = _tag(register)
    if tag == _START:
        raise WidJumpUnavailable("The request integer contains QASM and settings. "
                                 "It has no stored amplitude fields.")
    coordinate = tick = width = None
    selected = False
    legacy = vault_fields(register)
    if legacy is not None:
        register, coordinate, tick = legacy
        tag = _tag(register)
    if tag in _VAULT_RECORDS:
        register = _result_field(register, tag)
    if tag in _VAULT_RECORDS or tag == _RANKED_SHOTS:
        n, count, _, _, width = _ranked_fields(register, with_y=True)
        selected = tag == _SELECTED
        if y_bits is not None and (width is None or y_bits not in ("auto", width)):
            raise WidJumpUnavailable("This integer has no matching stored y ranking.")
        if (not rank_only and tag in _VAULT_RECORDS and words is None
                and (selected or limit is None or limit >= count)):
            return VaultState(register, n, tick, coordinate, width)
        values = read_top(register, limit=None if rank_only or selected or words is not None else limit)
    elif tag == INTEGER:
        state = IntegerState(register)
        if state.rank_positions is None:
            raise WidJumpUnavailable("This step has no stored rank slots.")
        n, tick, coordinate, width = state.qubits, state.step, state.amplitude_coordinate, state.y_bits
        # Never ask leaders() for more than the physical rank fields.
        count = WID_LEADERS if rank_only or words is not None or limit is None else min(limit, WID_LEADERS)
        values = dict(row for i in range(count) if (row := state.rank(i)) is not None)
    elif tag == LIVE:
        live = read_slots(register)
        n, values, selected = live.qubits, live.amplitudes, True
        if not values:
            raise WidJumpUnavailable("No live amplitude slots have been written yet.")
    elif tag == _END:
        values = read_run(register).amplitudes
        n = len(next(iter(values)))
    else:
        raise WidJumpUnavailable("This integer has no published amplitude fields.")

    if y_bits is not None and (width is None or y_bits not in ("auto", width)):
        raise WidJumpUnavailable("This integer has no matching stored y ranking.")
    if words is not None:
        values = _stored_words(values, words)
        selected, width = True, None
    if rank_only and width is None:
        entries = _by_probability(values.items(), limit)
    else:
        entries = list(values.items())
        if not selected:
            entries = entries[:limit]
    record = _word_record(n, entries, requested=selected, y_bits=width)
    return VaultState(record, n, tick, coordinate, width)
