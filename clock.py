"""Reversible Wid coordinates on a fixed-width integer register.

P = 2**octave * 65535**side * 3**step (mod 2**width).
"""

from operator import index


def wid_jump(register: int, *, width: int | None = None) -> int:
    """Step back once, using a whole-byte register by default."""
    register = index(register)
    if register <= 0:
        raise ValueError("Expected a positive Wid register")
    if width is None:
        width = (register.bit_length() + 7) & ~7
    return advance(width, register, -1)


def address(width, octave, side, step):
    """Return the register position for a canonical Wid triple."""
    width, octave, side, step = map(index, (width, octave, side, step))
    if width < 1 or not 0 <= octave <= width:
        raise ValueError("Invalid width or octave")
    m = width - octave
    if not 0 <= side < (2 if m >= 2 else 1) or not 0 <= step < 1 << max(0, m - 2):
        raise ValueError("Noncanonical side or step")
    mod = 1 << m
    return ((65535**side * pow(3, step, mod)) % mod) << octave


def coordinates(width, position):
    """Invert one position in O(width) modular operations, including zero."""
    width, position = index(width), index(position)
    if width < 1 or not 0 <= position < 1 << width:
        raise ValueError("Position outside the register")
    if position == 0:
        return width, 0, 0
    octave = (position & -position).bit_length() - 1
    odd = position >> octave
    m = width - octave
    if m <= 2:
        return octave, odd >> 1, 0

    # Powers of three end in 001 or 011. Multiplying by 65535 gives 111 or 101.
    side = (odd >> 2) & 1
    mask = (1 << m) - 1
    value = 65535 if side else 1
    step = ((odd ^ value) >> 1) & 1
    value = value * 3**step & mask
    power = 3
    for j in range(1, m - 2):
        # 3**(2**j) == 1 + 2**(j+2) modulo 2**(j+3), for j >= 1.
        power = power * power & mask
        if (value ^ odd) & (1 << (j + 2)):
            step |= 1 << j
            value = value * power & mask
    return octave, side, step


def advance(width, position, steps=1):
    """Jump by signed Wid steps on an integer register, without walking its orbit."""
    width, position, steps = map(index, (width, position, steps))
    if width < 1 or position < 0 or position.bit_length() > width:
        raise ValueError("Position outside the register")
    if position == 0 or steps == 0:
        return position

    if steps == -1:
        # The final position is the unique y in [0, 2**width) satisfying
        # 3*y = position + carry*2**width. No orbit or period is needed.
        carry = (position if width & 1 else -position) % 3
        return (position + (carry << width)) // 3
    if steps == 1:
        value = 3 * position
        return value - ((value >> width) << width)

    # The order of 3 is 1 modulo 2, 2 modulo 4 and 2**(m-2) for m >= 3.
    # Use the shorter signed distance, including for a jump to the last step.
    m = width - ((position & -position).bit_length() - 1)
    period = 1 << (m - 2 if m >= 3 else m - 1)
    steps %= period
    if steps > period // 2:
        steps -= period
    modulus = 1 << width
    return position * pow(3, steps, modulus) % modulus


def step_fields(fields):
    """Move all (width, position) fields with one negative Wid tick.

    Two guard bits hold the carry that makes each field divisible by
    three. Division of the combined register then has no cross-field
    borrows, even when different fields use different precisions.
    """
    register = offset = 0
    layout = []
    for width, value in fields:
        width, value = index(width), index(value)
        if width < 1 or value < 0 or value.bit_length() > width:
            raise ValueError("Position outside the register")
        carry = (value if width & 1 else -value) % 3
        register |= (value | (carry << width)) << offset
        layout.append((offset, width))
        offset += width + 2
    if not layout:
        return ()
    moved = advance(offset, register, -1)
    if moved * 3 != register:
        raise ArithmeticError("Wid clock failed to advance the packed fields")
    return tuple((moved >> start) & ((1 << width) - 1) for start, width in layout)


def orbit(width, origin, high_bits):
    """Yield coordinate triples sharing the origin's low width-high_bits bits.

    Adding 2**(width-octave-high_bits-2) to step cycles through all high
    bit patterns when at least three bits of the odd part stay fixed.
    """
    width, high_bits = index(width), index(high_bits)
    octave, side, step = map(index, origin)
    address(width, octave, side, step)
    power = max(0, width - octave - 2)
    if not 0 <= high_bits <= max(0, power - 1):
        raise ValueError("Orbit must preserve the three low bits of the odd part")
    mask = (1 << power) - 1
    stride = 1 << (power - high_bits)
    return ((octave, side, (step + j * stride) & mask) for j in range(1 << high_bits))
