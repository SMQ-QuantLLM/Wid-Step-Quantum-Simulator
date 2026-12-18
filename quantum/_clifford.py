"""Clifford updates extracted from Triple's amplitude and parity routines."""

from math import sqrt

from .wid_jump import _positions


def _mul(p, q):
    x, z, r = p
    a, b, s = q
    return x ^ a, z ^ b, (r + s + 2 * (z & a).bit_count()) % 4


class _FramePhase:
    """Quadratic exponent of i on the active wires, bit zero is constant.

    The two bit planes hold all linear coefficients mod 4. Each row of
    the symmetric adjacency matrix records the quadratic terms mod 2.
    """

    def __init__(self, n):
        self.phase = 1.
        self.low = self.high = 0
        self.edges = [0] * (n + 1)

    def add(self, mask, k):
        if mask & 1:
            self.phase *= 1j ** (k % 4)
            mask ^= 1
            k = -k
        if k & 2:
            self.high ^= mask
        if k & 1:
            self.high ^= self.low & mask
            self.low ^= mask
            for j in _positions(mask):
                self.edges[j] ^= mask ^ (1 << j)

    def pair(self, a, b):
        if a & 1:
            self.add(b, 2)
            a ^= 1
        if b & 1:
            self.add(a, 2)
            b ^= 1
        self.high ^= a & b
        for j in _positions(a):
            self.edges[j] ^= b
        for j in _positions(b):
            self.edges[j] ^= a

    def pop(self, bit):
        k = int(bool(self.low & bit)) + 2 * bool(self.high & bit)
        self.low &= ~bit
        self.high &= ~bit
        i = bit.bit_length() - 1
        links, self.edges[i] = self.edges[i], 0
        for j in _positions(links):
            self.edges[j] ^= bit
        return k, links

    def substitute(self, bit, value):
        k, links = self.pop(bit)
        self.add(value, k)
        self.pair(value, links)


def _affine_frame(n, gates):
    """Represent C|0> with affine output wires and a quadratic phase.

    Free output wires are coordinates. Each other wire is an affine parity
    of them, with bit zero the constant. The phase is i to a quadratic.
    A basis change before a mixer keeps the sum local to one coordinate.
    """
    signs = [0] * n
    q = _FramePhase(n)
    free = 0

    def replace(bit, value):
        q.substitute(bit, value)
        delta = bit ^ value
        for j, row in enumerate(signs):
            if row & bit:
                signs[j] ^= delta

    for gate, a, b in gates:
        mask = 2 << a
        if gate == "S":
            q.add(signs[a], b)
        elif gate == "CZ":
            q.pair(signs[a], signs[b])
        elif gate == "CX":
            target = 2 << b
            if free & target:
                if signs[a] & target:
                    # Promote the control to a coordinate first.
                    replace(target, target ^ signs[a] ^ mask)
                    free ^= target | mask
                elif signs[a]:
                    replace(target, target ^ signs[a])
                    signs[b] = target
                    continue
            signs[b] ^= signs[a]
        else:  # H
            if free & mask:
                for j, row in enumerate(signs):
                    if j != a and row & mask:
                        replace(mask, mask ^ row ^ (2 << j))
                        free ^= mask | (2 << j)
                        break
            if free & mask:
                k, links = q.pop(mask)
                if k & 1:
                    q.phase *= (1 + 1j**k) / sqrt(2)
                    q.add(links ^ mask, -k)
                else:
                    signs[a] = links ^ (k >> 1)
                    free ^= mask
            else:
                q.pair(signs[a], mask)
                signs[a] = mask
                free |= mask
    return signs, q, free
