"""Full complex Wid readout, including groups wider than the row cache."""

from heapq import nlargest
from itertools import groupby
from math import fsum

import numpy as np

from .wid_jump import _bits_for_words, _draw_indices, _matrix, _mix_rows, _positions, _stream_window
from .wid_precision import Product


def _block_leaders(blocks, limit):
    """Rank disjoint (first word, amplitudes) blocks after coherent summation."""
    best = []

    def masses():
        for offset, values in blocks:
            mag = np.abs(values)
            keep = min(limit, len(values))
            indices = np.argpartition(mag, -keep)[-keep:]
            for i in indices:
                if mag[i]:
                    best.append((mag[i], offset + int(i), values[i]))
            best[:] = nlargest(limit, best)
            yield np.einsum('i,i->', mag, mag)
            del values, mag, indices

    norm = fsum(masses())
    if not np.isclose(norm, 1., rtol=1e-9, atol=0):
        raise FloatingPointError(f"Wid interference sum has probability {norm}")
    return [word for _, word, _ in best], np.array([z for _, _, z in best])


def _parallel_cz(ops):
    """Schedule disjoint CZs first within each uninterrupted commuting run."""
    for cz, run in groupby(ops, lambda op: op[0] == "CZ"):
        if not cz:
            yield from run
            continue
        layers, busy = [], {}
        for op in run:
            a, b = op[1]
            used = busy.get(a, 0) | busy.get(b, 0)
            bit = (used + 1) & ~used
            layer = bit.bit_length() - 1
            if layer == len(layers):
                layers.append([])
            layers[layer].append(op)
            busy[a] = busy.get(a, 0) | bit
            busy[b] = busy.get(b, 0) | bit
        for layer in layers:
            yield from layer


def _schedule(n, ops, capacity, *, remap=True):
    """Choose finished outputs by the size of their outstanding input cones."""
    support = [1 << q for q in range(n)]
    for _, qs, _ in ops:
        wires = 0
        for q in qs:
            wires |= support[q]
        for q in qs:
            support[q] = wires

    seen = retired = 0
    active, stages = [], []
    indices, needed = [], [None] * n
    pending = list(range(n))
    while pending:
        q = min(pending, key=lambda q: (support[q] & ~seen).bit_count())
        new = list(_positions(support[q] & ~seen))
        seen |= support[q]
        active.extend(new)
        if len(active) > capacity:
            return None
        # Finish every output whose inputs are already live. In a dense
        # circuit this shares one complete calculation across all draws.
        index = {wire: j for j, wire in enumerate(active)}
        if remap:
            indices.append(index)
        ready = [w for w in active if not support[w] & ~seen]
        for w in ready:
            needed[w] = len(stages)
        retired |= sum(1 << w for w in ready)
        pending = [w for w in pending if not (retired >> w) & 1]
        live = [w for w in active if not (retired >> w) & 1]
        axes = (0, *(index[w] + 1 for w in ready + live))
        stages.append((len(new), [], ready, axes))
        active = live
    # Walk the gates backward once. A gate belongs to the earliest stage
    # that consumes any of its outputs. No gate-history bitset per wire.
    for name, qs, params in reversed(ops):
        stage = min(needed[q] for q in qs)
        wires = tuple(indices[stage][q] for q in qs) if remap else qs
        stages[stage][1].append((name, wires, params))
        for q in qs:
            needed[q] = stage
    for _, gates, _, _ in stages:
        gates.reverse()
    return stages


class _ActiveRows:
    """Retire measured wires, preserving the whole conditional ket and its phase."""

    def __init__(self, n, stages, available, progress):
        self.n, self.stages, self.progress = n, stages, progress
        # The first ket is shared by all draws. Only later stages can need
        # separate storage for each distinct prefix.
        self.batch = available // 16
        retired = 0
        for _, _, ready, axes in stages:
            fits = available // (16 << (len(axes) - 1))
            if retired >= fits.bit_length():
                self.batch = min(self.batch, fits)
            retired += len(ready)

    def draw(self, rng, first):
        bits = np.empty((len(first), self.n), np.uint8)
        values = np.empty(len(first), complex)
        for start in range(0, len(first), self.batch):
            end = min(len(first), start + self.batch)
            size = end - start
            state = np.ones((1, 1), complex)
            rows = np.zeros(size, np.intp)
            scale = Product(size)
            for j, (new, gates, ready, axes) in enumerate(self.stages):
                if self.progress:
                    self.progress("frontier", start, len(first), j, len(self.stages))
                width = len(axes) - 1
                if new:
                    expanded = np.zeros((len(state), 1 << width), complex)
                    expanded[:, ::(1 << new)] = state
                    state = expanded
                    del expanded
                table = state.reshape((-1,) + (2,) * width)
                _mix_rows(table, gates, width, self.progress)
                out = table.transpose(axes).reshape(len(state), 1 << len(ready), -1)
                m = np.einsum("ijk,ijk->ij", out.real, out.real)
                m += np.einsum("ijk,ijk->ij", out.imag, out.imag)
                cdf = m.cumsum(axis=1)
                u = first[start:end] if j == 0 else rng.random(size)
                # Query the shared CDF for each prefix without duplicating it per shot.
                if len(state) == 1:
                    chosen = _draw_indices(cdf[0], u)
                else:
                    totals = cdf[rows, -1]
                    thresholds = np.minimum(u * totals, np.nextafter(totals, 0.))
                    chosen = np.zeros(size, np.intp)
                    for k in reversed(range(len(ready))):
                        candidate = chosen + (1 << k)
                        chosen = np.where(cdf[rows, candidate-1] <= thresholds, candidate, chosen)
                bits[start:end, ready] = (chosen[:, None] >> np.arange(len(ready)-1, -1, -1)) & 1
                norm = np.sqrt(m[rows, chosen])
                if not np.all(np.isfinite(norm) & (norm > 0)):
                    raise FloatingPointError("Invalid Wid conditional probability")
                scale.multiply(norm)
                indices, rows = np.unique(rows * m.shape[1] + chosen, return_inverse=True)
                state = out[indices // m.shape[1], indices % m.shape[1]]
                state /= np.sqrt(m.ravel()[indices, None])
                del table, out, cdf, m
            factor = scale.result()
            if factor.dtype == object and values.dtype != object:
                values = values.astype(object)
            values[start:end] = state[rows, 0] * factor
        return bits, values


def _sliced_gate(op, fixed, local, untouched=0):
    """Split a gate by its external output and input bits, retaining both signs."""
    name, qs, params = op
    cols, a, b = _matrix(name, params, len(qs))
    external = sum(1 << fixed[q] for q in qs if q in fixed)
    active = tuple(local[q] for q in qs if q in local)
    def parts(code):
        word = col = 0
        for j, q in enumerate(qs):
            bit = (code >> (len(qs) - 1 - j)) & 1
            if q in fixed:
                word |= bit << fixed[q]
            else:
                col = (col << 1) | bit
        return word, col

    blocks = {}
    dim = 1 << len(active)
    for src, transitions in enumerate(cols):
        x, c = parts(src)
        if x & untouched:
            continue  # These external wires still have their initial zero bits.
        for dst, r, i in transitions:
            y, d = parts(dst)
            block = blocks.setdefault(y, {}).setdefault(x, np.zeros((dim, dim), complex))
            block[d, c] = complex(r*a/b, i*a/b)
    return external, active, blocks


class _StreamedRows:
    """Resolve one output block at a time. Never sample a boundary history."""

    def __init__(self, n, ops, width, progress):
        self.n, self.width, self.progress = n, width, progress
        # Keep frequently mixed wires resident. Diagonal gates and unchanged
        # controls don't introduce extra predecessor choices on a sliced wire.
        changes = [0] * n
        for g, qs, params in ops:
            cols = _matrix(g, params, len(qs))[0]
            mask = 0
            for src, col in enumerate(cols):
                for dst, _, _ in col:
                    mask |= src ^ dst
            for j, q in enumerate(reversed(qs)):
                changes[q] += (mask >> j) & 1
        high = sorted(range(n), key=changes.__getitem__)[:n-width]
        fixed = {q: i for i, q in enumerate(reversed(high))}
        low = [q for q in range(n) if q not in fixed]
        local = {q: i for i, q in enumerate(low)}
        self.order = high + low
        self.crossings, self.runs = [], [[]]
        untouched = (1 << len(high)) - 1
        for op in ops:
            g, qs, p = op
            if all(q in local for q in qs):
                self.runs[-1].append((g, tuple(local[q] for q in qs), p))
            else:
                crossing = _sliced_gate(op, fixed, local, untouched)
                untouched &= ~crossing[0]
                self.crossings.append(crossing)
                self.runs.append([])

    def _histories(self, word):
        # Explicit DFS. At depth zero the external input must be |0...0>.
        path = [None] * len(self.crossings)
        stack = [(len(path), word, 1.+0j, None)]
        visits = 0
        while stack:
            j, current, weight, matrix = stack.pop()
            if matrix is not None:
                path[j] = matrix
            visits += 1
            if self.progress and visits % 2048 == 0:
                self.progress("blocks", word, self.n-self.width, visits, 0)
            if not j:
                if current == 0:
                    yield path, weight
                continue
            mask, axes, blocks = self.crossings[j-1]
            for src, matrix in blocks.get(current & mask, {}).items():
                factor = weight if axes else weight * matrix[0, 0]
                stack.append((j-1, (current & ~mask) | src, factor, matrix))

    def _block(self, word):
        width = self.width
        total = np.zeros(1 << width, complex)
        table = np.empty((2,) * width, complex)
        for h, (path, weight) in enumerate(self._histories(word)):
            if self.progress:
                self.progress("blocks", word, self.n-width, h, 0)
            table.fill(0)
            table.flat[0] = weight
            for i, matrix in enumerate(path):
                if self.progress and i % 32 == 0:
                    self.progress("blocks", word, self.n-width, h, 0)
                _mix_rows(table[None], self.runs[i], width, self.progress)
                axes = self.crossings[i][1]
                if axes:
                    front = np.moveaxis(table, axes, range(len(axes)))
                    front[:] = (matrix @ front.reshape(len(matrix), -1)).reshape(front.shape)
            _mix_rows(table[None], self.runs[-1], width, self.progress)
            total += table.ravel()
        return total

    def _blocks(self):
        width = self.n - self.width
        for word in range(1 << width):
            if self.progress:
                self.progress("blocks", word, width, 0, 0)
            yield word, self._block(word)

    def leaders(self, limit):
        """Merge exact block leaders after all histories in each block interfere."""
        blocks = ((word << self.width, values) for word, values in self._blocks())
        words, amps = _block_leaders(blocks, limit)
        return _bits_for_words(words, self.n)[:, np.argsort(self.order)], amps

    def draw(self, rng, first):
        order = first.argsort()
        draws = first[order]
        bits = np.empty((len(first), self.n), np.uint8)
        amps = np.empty(len(first), complex)
        offset = error = 0.
        start = 0
        # Unitary input gives total probability one. Sweep sorted thresholds
        # once, checking the norm separately from the ranking and shot count.
        for word, values in self._blocks():
            mass = np.abs(values)**2
            weight = mass.sum() - error
            stop = offset + weight
            error = (stop - offset) - weight
            end = int(np.searchsorted(draws, stop, side="left"))
            if end > start:
                rows = order[start:end]
                idx = _draw_indices(mass.cumsum(), (draws[start:end] - offset) / (stop - offset))
                bits[np.ix_(rows, self.order)] = _bits_for_words(
                    [(word << self.width) | int(k) for k in idx], self.n)
                amps[rows] = values[idx]
            start, offset = end, stop
            del values, mass
        if not np.isclose(offset, 1., rtol=1e-9, atol=0) or start != len(first):
            raise FloatingPointError(f"Wid interference sum has probability {offset}")
        return bits, amps


def full_readout(n, ops, budget, progress):
    """Plan conditional readout first, then stream coherent output blocks."""
    ops = list(_parallel_cz(ops))
    # Reserve scratch for the gate kernel, CDFs and conditioning. Batch
    # large populations independently of the total number of shots.
    available = _stream_window(budget)
    capacity = min(62, (available // 16).bit_length() - 1)
    stages = _schedule(n, ops, capacity)
    if stages is not None:
        return _ActiveRows(n, stages, available, progress)
    return _StreamedRows(n, ops, capacity, progress)


class _ReplayRows(_StreamedRows):
    """Exact blocks from a restartable source, without a gate or history list.

    A pass follows one compatible sequence of changes on the external wires.
    Only the resident state, the coherent accumulator and a mixed-radix cursor
    survive between gates. The cursor records choices at branching gates only.
    """

    def __init__(self, n, operations, budget, progress):
        self.n, self.operations, self.progress = n, operations, progress
        self.width = min(n, (_stream_window(budget) // 16).bit_length() - 1)
        changes = [0] * n
        self.last = [-1] * n
        for i, (name, wires, params) in enumerate(operations()):
            if progress and i % 256 == 0:
                progress("gates", i, 0, i, 0)
            changed = 0
            for code, column in enumerate(_matrix(name, params, len(wires))[0]):
                for dest, _, _ in column:
                    changed |= code ^ dest
            for j in _positions(changed):
                q = wires[-1-j]
                self.last[q] = i
                changes[q] += 1
        # Slicing a rarely changed wire creates fewer independent histories.
        high = sorted(range(n), key=changes.__getitem__)[:n-self.width]
        self.fixed = {q: i for i, q in enumerate(reversed(high))}
        low = [q for q in range(n) if q not in self.fixed]
        self.local = {q: i for i, q in enumerate(low)}
        self.order = high + low
        self.variable = sum(changes[q] > 0 for q in high)

    def _blocks(self):
        # The other external wires always read zero.
        for word in range(1 << self.variable):
            yield word, self._block(word)

    def _block(self, word):
        width = self.width
        total = np.zeros(1 << width, complex)
        if word >> self.variable:
            return total
        table = np.empty((2,)*width, complex)
        cursor = 0
        while True:
            table.fill(0)
            table.flat[0] = 1.
            external = prefix = 0
            stride = 1
            successor = None
            run = []
            for i, op in enumerate(self.operations()):
                if self.progress and i % 256 == 0:
                    self.progress("blocks", word, self.variable, i, 0)
                name, wires, params = op
                if all(q in self.local for q in wires):
                    run.append((name, tuple(self.local[q] for q in wires), params))
                    if len(run) == 64:
                        _mix_rows(table[None], run, width)
                        run.clear()
                    continue

                mask, axes, blocks = _sliced_gate(op, self.fixed, self.local)
                done = sum(1 << self.fixed[q] for q in wires
                           if q in self.fixed and self.last[q] <= i)
                src = external & mask
                choices = [(dst, entries[src]) for dst, entries in blocks.items()
                           if src in entries and not ((dst ^ word) & done)]
                if not choices:
                    break
                # Remember the deepest unvisited sibling. A replay selects
                # the same prefix, then that sibling, then first children.
                cursor, choice = divmod(cursor, len(choices))
                if choice + 1 < len(choices):
                    successor = prefix + (choice + 1) * stride
                prefix += choice * stride
                stride *= len(choices)
                dst, matrix = choices[choice]
                external = (external & ~mask) | dst
                _mix_rows(table[None], run, width)
                run.clear()
                if axes:
                    front = np.moveaxis(table, axes, range(len(axes)))
                    front[:] = (matrix @ front.reshape(len(matrix), -1)).reshape(front.shape)
                else:
                    table *= matrix[0, 0]
            else:
                if external == word:
                    _mix_rows(table[None], run, width)
                    total += table.ravel()
            if successor is None:
                return total
            cursor = successor

    def coefficients(self, bits):
        """Visit only blocks that contain a requested word."""
        groups = {}
        result = np.empty(len(bits), complex)
        for i, row in enumerate(np.packbits(bits[:, self.order], axis=1)):
            word = int.from_bytes(row, "big") >> (-self.n % 8)
            high, low = divmod(word, 1 << self.width)
            groups.setdefault(high, []).append((i, low))
        for high, entries in groups.items():
            values = self._block(high)
            for i, low in entries:
                result[i] = values[low]
            del values
        return result

    def items(self):
        for high, values in self._blocks():
            for low in np.flatnonzero(values):
                index = (high << self.width) | int(low)
                word = sum(((index >> j) & 1) << (self.n - q - 1)
                           for j, q in enumerate(reversed(self.order)))
                yield word, values[low]
