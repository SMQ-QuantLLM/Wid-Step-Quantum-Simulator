"""The Wid clock as a permutation unitary on computational basis labels."""

from dataclasses import dataclass
from operator import index

from ..clock import advance
from .wid_jump import WID_LEADERS
from .wid_precision import SCALE_BITS, ratio, uniform_scale


@dataclass(frozen=True)
class ClockUnitary:
    """Use U|x> = |65535**side * 3**step * x mod 2**n> as the oracle.

    Read the initial single-wire preparation from QASM unless x or h is
    supplied explicitly. U replaces the rest of the circuit. q[0] is the
    low bit and is printed first.
    """

    x: int | None = None
    step: int = 1
    side: int = 0
    h: int | None = None

    def multiplier(self, n):
        side = index(self.side)
        if side not in (0, 1):
            raise ValueError("The clock side must be 0 or 1.")
        return advance(n, (65535**side) % (1 << n), self.step)

    def rows(self, n=64, *, limit=WID_LEADERS, words=None, operations=None):
        """Read selected rows or the strongest k, resolving ties in word order."""
        n, limit = index(n), index(limit)
        x = 0 if self.x is None else index(self.x)
        h = 0 if self.h is None else index(self.h)
        if n < 1 or not 0 <= x < 1 << n or not 0 <= h <= n or limit < 1:
            raise ValueError("Check the clock width, input x, Hadamard count and result limit.")
        modulus = 1 << n
        factor = self.multiplier(n)
        if self.x is None and self.h is None and operations is not None:
            yield from _prepared_rows(n, operations(), factor, words, limit)
            return
        inverse = pow(factor, -1, modulus)
        low = (1 << h) - 1
        scale = uniform_scale(h) if h >= 2*SCALE_BITS else 2.**(-h/2)

        def amplitude(column):
            return -scale if (column & x & low).bit_count() & 1 else scale

        if words is not None:
            from .wid_register import _bitstrings

            for word in _bitstrings(words, n):
                column = (int(word[::-1], 2) * inverse) % modulus
                yield word, amplitude(column) if column >> h == x >> h else 0j
            return

        # An odd multiplier permutes all low h-bit prefixes bijectively.
        # Each has exactly one occupied completion. Invert only the prefixes
        # needed to resolve ties in the displayed q[0]-first order.
        for i in range(min(limit, 1 << h)):
            prefix = int(format(i, f"0{h}b")[::-1], 2)
            column = (x & ~low) | ((prefix * inverse) & low)
            row = column * factor % modulus
            yield format(row, f"0{n}b")[::-1], amplitude(column)


def _prepared_rows(n, operations, factor, words, limit):
    """Apply the clock to the product state before the first coupled gate."""
    from .wid_leaders import local_prefix

    states, _ = local_prefix(operations)
    # Convert the fused binary64 inputs once. Use a common denominator for
    # both options on each wire so all comparisons use exact integer scores.
    denominator = 1
    weights = {}
    for q, pair in states.items():
        parts = [float(x).as_integer_ratio() for z in pair for x in (z.real, z.imag)]
        scale = max(b for _, b in parts)
        a, b, c, d = (x*(scale//y) for x, y in parts)
        weights[q] = ((a, b), (c, d))
        denominator *= scale

    if words is not None:
        from .wid_register import _bitstrings

        inverse = pow(factor, -1, 1 << n)
        for word in _bitstrings(words, n):
            column = (int(word[::-1], 2)*inverse) % (1 << n)
            x, y = 1, 0
            for q in range(n):
                a, b = weights.get(q, ((1, 0), (0, 0)))[column >> q & 1]
                x, y = x*a-y*b, x*b+y*a
            yield word, ratio(x, y, denominator)
        return

    # Multiplication by an odd number preserves distinct low-bit prefixes.
    # Higher input bits cannot change an output prefix. Every continuation
    # multiplies competing probabilities by the same independent factor.
    best = [(-1, 0, 0, 1, 0)]
    for q in range(n):
        candidates = []
        for _, label, column, x, y in best:
            for bit, (a, b) in enumerate(weights.get(q, ((1, 0),))):
                if a or b:
                    source = column | (bit << q)
                    prefix = (label << 1) | ((source*factor >> q) & 1)
                    r, j = x*a-y*b, x*b+y*a
                    candidates.append((-(r*r+j*j), prefix, source, r, j))
        best = sorted(candidates)[:limit]
    for _, label, _, real, imag in best:
        yield format(label, f"0{n}b"), ratio(real, imag, denominator)
