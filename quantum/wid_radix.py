"""One clock-coupled band-five readout of a circuit's output coefficients."""

from heapq import nsmallest

from .wid_jump import WID_LEADERS, _matrix, _scatter, invert, mpz
from .wid_slots import AmplitudeSlots, read_slots
from .wid_precision import ratio


def _digits(transition, band, source):
    """S / (3(1-P)) in the six-band register, including the request bits."""
    modulus = mpz(1) << (6*band)
    return (invert(3 * (1-transition), modulus) * source) & (modulus-1)


def _band_five(a, v, band, source, clock_bits):
    """Read the clock and signed AV from the same request-scaled residue."""
    transition = (a << (2*band)) + (v << (3*band))
    digits = _digits(transition, band, source)
    address = int(digits & ((mpz(1) << clock_bits) - 1))

    # 3*Digits = S(1 + P + P²) modulo R⁶. Round away the lower bands,
    # then sign-extend 2SAV after removing its factor of two.
    scaled = (3*digits) & ((mpz(1) << (6*band))-1)
    cross = (scaled + (mpz(1) << (5*band-1))) >> (5*band+1)
    sign = mpz(1) << (band-2)
    signed = ((cross & (2*sign-1)) ^ sign) - sign
    # S can be even. Divide exactly here, never by a modular inverse of S.
    product, remainder = divmod(signed, source)
    if remainder:
        raise ArithmeticError("Wid transition overflowed band five")
    return address, product


def _operands(gates, outputs, links, stride, lane):
    """Encode each local matrix directly, without traversing basis histories.

    Each internal bit is written by one gate and complemented by its
    consumer. The first input on each wire is the fixed zero bit.
    """
    pair = [(mpz(1), mpz(0)), (mpz(1), mpz(0))]
    last = {q: i for i, (_, wires, _) in enumerate(gates) for q in wires}
    incoming = {}
    offset = 0
    for i, (name, wires, params) in enumerate(gates):
        columns, _, _ = _matrix(name, params, len(wires))
        src_bits = [incoming.get(q) for q in reversed(wires)]
        dst_bits = []
        for q in reversed(wires):
            if last[q] == i:
                dst_bits.append(links + outputs.index(q))
            else:
                incoming[q] = offset
                dst_bits.append(offset)
                offset += 1
        real = imag = mpz(0)
        for src, col in enumerate(columns):
            if any(pos is None and src >> j & 1 for j, pos in enumerate(src_bits)):
                continue
            tag = sum(1 << pos for j, pos in enumerate(src_bits)
                      if pos is not None and not src >> j & 1)
            for dst, x, y in col:
                shift = stride * (tag | _scatter(dst, dst_bits))
                if x:
                    real += mpz(x) << shift
                if y:
                    imag += mpz(y) << shift
        r, j = pair[i & 1]
        pair[i & 1] = r*real - j*imag, r*imag + j*real
    return tuple(r + (j << lane) for r, j in pair)


def _direct(n, gates, budget, clock_bits, report):
    """Plan the register before constructing any shifted integer."""
    outputs = sorted({q for _, wires, _ in gates for q in wires}, reverse=True)
    bits = sum(len(wires) for _, wires, _ in gates)
    links = bits - len(outputs)
    # Even one bit per entry would exceed the budget. Avoid constructing
    # exponential estimates for long programs.
    if bits >= budget.bit_length():
        return None
    bound = num = den = 1
    imaginary = False
    for name, wires, params in gates:
        columns, a, b = _matrix(name, params, len(wires))
        bound *= sum(abs(x)+abs(y) for col in columns for _, x, y in col)
        imaginary |= any(y for col in columns for _, x, y in col)
        num *= a
        den *= b
    stride = bound.bit_length()+2
    # Two unmatched internal labels may carry into the next output
    # index. Reserve that extra space before the imaginary lane.
    lane = stride * ((1 << bits) + (1 << links))
    band = clock_bits + 2*lane*(2 if imaginary else 1) + 4
    # Long chains of internal labels can make the integer far larger
    # than the entire fused column, even on a small circuit.
    scratch = 8*((6*band+7)//8)
    if scratch > budget or scratch > max(1 << 20, 64 << n):
        return None
    report("Packing transition", 0, 1)
    a, v = _operands(gates, outputs, links, stride, lane)
    report("Packing transition", 1, 1)
    positions = tuple(n-1-q for q in outputs)
    # Only perfectly matched internal labels can sum to all ones.
    fields = ((_scatter(code, positions), (((code+1) << links)-1)*stride)
              for code in range(1 << len(outputs)))
    return a, v, band, stride, lane if imaginary else 0, num, den, fields


def radix_rows(n, gates, limit, budget, endpoint, on_stream=None):
    """Rank exact Gaussian integer digits before applying their shared scale."""
    def report(stage, done, total):
        if on_stream:
            on_stream("RAM", n, stage, done, total, 0)

    plan = _direct(n, gates, budget, endpoint.width, report)
    if plan is None:
        from .wid_fused import fused_operands

        plan = fused_operands(n, gates, limit, budget, endpoint.width, report)
    return _coupled_rows(n, plan, limit, endpoint, report)


def column_rows(column, direction, limit, budget, endpoint, on_stream):
    """Pack the surviving first-column entries or final signed pairs."""
    from .wid_fused import _groups, _integer, pack_rows
    from .wid_stream import _flip

    rank = len(column).bit_length()-1
    if direction:
        pivot = direction.bit_length()-1
        low = direction ^ (1 << pivot)
        pairs = column.reshape(-1, 2, 1 << pivot)
        right = pairs[:, 1]
        if low:
            right[:] = _flip(right, low, pivot).reshape(right.shape).copy()
        inputs = pairs.swapaxes(1, 2).reshape(-1, 2)
        wires = (rank-1-pivot,)
        weights = [[(1, 0), (1, 0)], [(1, 0), (-1, 0)]]
    else:
        inputs = column.reshape(-1, 1)
        wires = ()
        weights = [[(1, 0)]]

    groups, labels = _groups(rank, wires, inputs, weights, limit)
    vectors = [[(_integer(z.real), _integer(z.imag)) for z in row] for _, row in groups]
    bases = [base for base, _ in groups]
    plan = pack_rows(weights, vectors, labels, bases, 1, 1, budget, endpoint.width)

    def report(stage, done, total):
        if on_stream:
            on_stream("RAM", rank, stage, done, total, 0)

    rows = _coupled_rows(max(1, rank), plan, limit, endpoint, report)
    if not direction or not low:
        return rows
    # Undo the input permutation on the negative rows of the signed pairs.
    return [(format(code ^ low if code >> pivot & 1 else code, f"0{rank}b"), value)
            for word, value in rows for code in (int(word, 2),)]


def _coupled_rows(n, plan, limit, endpoint, report):
    """Read all packed rows from one inverse of the request."""
    a, v, band, stride, lane, num, den, fields = plan
    report("Modular inverse", 0, 1)
    address, product = _band_five(a, v, band, endpoint.source, endpoint.width)
    if address != endpoint.register:
        raise ArithmeticError("Wid inverse did not reach the request endpoint")
    report("Modular inverse", 1, 1)

    # GMP slices stop at the magnitude's bit length. Materialize the
    # sign extension once so the leading negative digit and empty rows
    # above it have the same two's-complement bits as an arithmetic shift.
    if product < 0:
        product += mpz(1) << band
    sign = 1 << (stride-1)
    mask = 2*sign-1

    def digit(shift):
        # Round away any borrow from the previous balanced digit.
        if isinstance(product, int):
            value = (product >> shift) & mask
            if shift:
                value += (product >> (shift-1)) & 1
        else:
            # A GMP slice reads just this digit, even for a large register.
            value = int(product[shift:shift+stride])
            if shift:
                value += product[shift-1]
        return ((value & mask) ^ sign) - sign

    def candidates():
        for code, shift in fields:
            real, imag = digit(shift), 0
            if lane:
                real -= digit(shift + 2*lane)
                imag = digit(shift + lane)
            if real or imag:
                yield -(real*real + imag*imag), code, real, imag

    # Truncation modulo 2**width selects bit positions. Populate the high
    # rank fields only after comparing complete coefficients by magnitude.
    slots = AmplitudeSlots(n, WID_LEADERS, endpoint.width, address, None)
    best = nsmallest(min(limit, WID_LEADERS), candidates())
    for rank, (_, code, x, y) in enumerate(best):
        label = format(code, f"0{n}b")
        slots.put(rank, label, ratio(x*num, y*num, den))
    return list(read_slots(slots.register).amplitudes.items())
