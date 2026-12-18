"""Evaluate the binary path sum and its normalized Walsh transform.

Each path contributes the product of its gate weights times its phase.
Sum paths with the same address d before the next factor acts. The frame
supplies the remaining quadratic phase and the kernel of the output map.
Only nonzero blocks of the sum live in RAM.
"""

from functools import lru_cache

import numpy as np

from .wid_jump import _check, _positions, _stream_window


_ITEM = np.dtype(np.complex128).itemsize


def _orbit(shifts):
    """XOR closure of the active high bits. Different orbits never interact."""
    span = {0}
    for shift in shifts:
        if shift not in span:
            span.update([i ^ shift for i in span])
    return sorted(span)


@lru_cache(maxsize=32)
def _signs(bits, mask):
    signs = np.ones(1 << bits, dtype=np.int8)
    for j in _positions(mask):
        signs.reshape(-1, 2, 1 << j)[:, 1] *= -1
    return signs


def _flip(view, mask, bits):
    """A view whose final axes implement a local XOR, without an index array."""
    if not mask:
        return view
    axes = tuple(-1-j for j in _positions(mask))
    return np.flip(view.reshape((-1,) + (2,)*bits), axis=axes)


def _accumulate(out, data, source, shift, mask, weight):
    """Add A_t * exp(i phi_t) times every path sum at the input address.

    For destination d the source is d XOR shift. Its parity includes both
    the high bits in source and the low bits indexing data.
    """
    width = len(out)
    bits = width.bit_length()-1
    split = bits // 2
    cols = 1 << split
    if (source & mask).bit_count() & 1:
        weight = -weight
    local = mask & (width-1)
    if local:
        hi = _signs(bits-split, local >> split)
        term = data.reshape(-1, cols) * (hi[:, None]*weight)
        if local & (cols-1):
            term *= _signs(split, local & (cols-1))
    else:
        term = data * weight
    dest = _flip(out, shift & (width-1), bits)
    dest += term.reshape(dest.shape)


def _phase_block(block, start, n, phase, rank):
    """C_tilde[d] = i**Phi(d) C[d]. Count each quadratic link once."""
    width = len(block)
    bits = width.bit_length()-1
    for j in range(rank):
        if j >= bits and not (start >> j) & 1:
            continue
        bit = 2 << (n+j)
        power = int(bool(phase.low & bit)) + 2*bool(phase.high & bit)
        links = (phase.edges[n+j+1] >> (n+1)) & ((1 << j)-1)
        power = (power + 2*(links & start).bit_count()) % 4
        row = block if j >= bits else block.reshape(-1, 2, 1 << j)[:, 1]
        if power:
            row *= 1j**power
        for i in _positions(links & (width-1)):
            if j >= bits:
                row.reshape(-1, 2, 1 << i)[:, 1] *= -1
            else:
                row.reshape(len(row), -1, 2, 1 << i)[:, :, 1] *= -1


def _local_walsh(block, kernel):
    width = len(block)
    for direction in kernel:
        if direction >= width:
            continue
        pivot = direction.bit_length()-1
        pairs = block.reshape(-1, 2, 1 << pivot)
        right = _flip(pairs[:, 1], direction ^ (1 << pivot), pivot)
        _butterfly(pairs[:, 0].reshape(right.shape), right)


def _butterfly(left, right):
    saved = left.copy()
    left += right
    np.subtract(saved, right, out=right)


def _walsh_bin(blocks, width, b, kernel):
    """2**(-k/2) sum_d (-1)**popcount(b & d) C_tilde[d] in kernel coordinates.

    Non-pivot bits distinguish cosets. Each pivot selects its whole kernel
    vector, which can also flip lower bits of the physical address.
    """
    origin = b
    pivots = 0
    for direction in kernel:
        pivot = 1 << (direction.bit_length()-1)
        pivots |= pivot
        if b & pivot:
            origin ^= direction
    total = 0j
    for d, block in blocks.items():
        # The pivot bits of d are exactly the binary choices in this coset.
        address = origin
        for direction in kernel:
            if d & (1 << (direction.bit_length()-1)):
                address ^= direction
        if address & -width == d:
            weight = block[address & (width-1)]
            total += -weight if (b & d & pivots).bit_count() & 1 else weight
    return complex(total) * 2.**(-len(kernel)/2)


class CoefficientField:
    """Sum gate products coherently, then evaluate the output characters."""

    def __init__(self, rank, budget, max_orbit, factors, n, phase, kernel, on_stream=None,
                 *, selected=False):
        self.on_stream = on_stream
        self.count = 1 << rank
        self.budget = budget
        self.work = 0
        # Retain the inputs of one XOR orbit while its outputs are written.
        buffers = max_orbit + 8
        _check(buffers * _ITEM, budget)
        window = min(_stream_window(budget), 32 << 20, budget // buffers)
        self.block = min(self.count, 1 << ((window // _ITEM).bit_length()-1))
        self.blocks = {0: np.ones(1, np.complex128)}
        self.report("Path sum", 0, len(factors))
        for i, (old, new, routes) in enumerate(factors, 1):
            self.multiply(old, new, routes)
            self.report("Path sum", i, len(factors))

        # The kernel pivots are independent. Compute low characters together
        # and leave only cross-block signs for a selected output word.
        local = [v for v in kernel if v < self.block]
        high = [v for v in kernel if v >= self.block]
        self.remaining = high if selected else ()
        passes = 1 if selected else 1 + len(high)
        self.report("Walsh transform", 0, passes)
        scale = 2.**(-len(local)/2)
        for start, block in self.blocks.items():
            _phase_block(block, start, n, phase, rank)
            _local_walsh(block, local)
            if local:
                block *= scale
            self.work += 1
        self.report("Walsh transform", 1, passes)
        if not selected:
            for i, direction in enumerate(high, 2):
                self._walsh_pairs(direction)
                self.report("Walsh transform", i, passes)

    def report(self, stage, completed, total):
        if self.on_stream is not None:
            self.on_stream("RAM", self.count.bit_length()-1, stage, completed, total, self.work)

    def __getitem__(self, b):
        if self.remaining:
            return _walsh_bin(self.blocks, self.block, b, self.remaining)
        block = self.blocks.get(b & -self.block)
        return 0j if block is None else complex(block[b & (self.block-1)])

    def multiply(self, old, new, routes):
        """C_f[d] = sum_(x,z,w) (-1)^((d xor x).z) w C_(f-1)[d xor x].

        The previous sum already includes the product of all earlier gate
        weights. A missing block is zero. No path is pruned by its magnitude.
        """
        width = min(1 << old, self.block)
        size = min(1 << new, self.block)
        span = _orbit(shift & -size for shift, _, _ in routes)
        previous, self.blocks = self.blocks, {}
        while previous:
            first = next(iter(previous))
            sources = {first ^ x: previous.pop(first ^ x) for x in span if first ^ x in previous}
            for delta in span:
                start = first ^ delta
                out = None
                for shift, mask, weight in routes:
                    source = start ^ (shift & -size)
                    if source not in sources:
                        continue
                    if out is None:
                        live = (len(previous)+len(sources))*width + len(self.blocks)*size
                        _check((live + 4*size)*_ITEM, self.budget)
                        out = np.zeros(size, np.complex128)
                    offset = shift & (size-1) & -width
                    _accumulate(out[offset:offset+width], sources[source], source,
                                shift, mask, weight)
                if out is not None and out.any():
                    self.blocks[start] = out
                self.work += 1
            del sources, out

    def _walsh_pairs(self, direction):
        """Combine both halves of one character, including implicit zeros."""
        width = self.block
        pivot = 1 << (direction.bit_length()-1)
        previous, self.blocks = self.blocks, {}
        while previous:
            first = next(iter(previous))
            other = first ^ (direction & -width)
            lo, hi = (other, first) if first & pivot else (first, other)
            _check((len(previous)+len(self.blocks)+4)*width*_ITEM, self.budget)
            left = previous.pop(lo, None)
            right = previous.pop(hi, None)
            if left is None:
                left = np.zeros_like(right)
            if right is None:
                right = np.zeros_like(left)
            paired = _flip(right, direction & (width-1), width.bit_length()-1)
            _butterfly(left.reshape(paired.shape), paired)
            if left.any():
                left *= .5**.5
                self.blocks[lo] = left
            if right.any():
                right *= .5**.5
                self.blocks[hi] = right
            self.work += 1
