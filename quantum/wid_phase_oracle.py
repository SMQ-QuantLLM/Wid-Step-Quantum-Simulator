"""Exact Wid oracle for clean, repeated Boolean phase and reflection circuits."""

from math import comb, prod, sqrt

import numpy as np

from .wid_precision import SCALE_BITS, amplitudes, uniform_scale


class _TooLarge(Exception):
    pass


class _BooleanFunctions:
    """Reduced ordered binary decision diagram with shared AND and XOR results."""

    def __init__(self, width, budget):
        self.nodes = [(width, 0, 0), (width, 1, 1)]
        self.unique = {}
        self.memo = {}
        self.budget = budget

    def node(self, wire, low, high):
        if low == high:
            return low
        key = wire, low, high
        index = self.unique.setdefault(key, len(self.nodes))
        if index == len(self.nodes):
            self.nodes.append(key)
        return index

    def apply(self, xor, a, b):
        if a > b:
            a, b = b, a
        if not a:
            return b if xor else 0
        if a == b:
            return 0 if xor else a
        if not xor and a == 1:
            return b
        key = xor, a, b
        if key in self.memo:
            return self.memo[key]
        if 256 * (len(self.nodes) + len(self.memo)) > self.budget:
            raise _TooLarge
        i, al, ah = self.nodes[a]
        j, bl, bh = self.nodes[b]
        if i > j:
            al = ah = a
        if j > i:
            bl = bh = b
        low = self.apply(xor, al, bl)
        high = self.apply(xor, ah, bh)
        result = self.node(min(i, j), low, high)
        self.memo[key] = result
        return result

    def phase(self, block, initial, phase):
        # A target in |-> records XOR as a sign. A controlled use of this
        # wire is excluded by the caller. All other bits must be restored.
        bits = initial.copy()
        for _, qs, _ in block:
            control = 1
            for q in qs[:-1]:
                control = self.apply(False, control, bits[q])
            bits[qs[-1]] = self.apply(True, bits[qs[-1]], control)
        sign, bits[phase] = bits[phase], 0
        return sign if bits == initial else None


class _DecisionCounts:
    """Count both truth values under each prefix, including skipped variables."""

    def __init__(self, nodes, root, wires, phase, n):
        self.root, self.wires, self.phase, self.n = root, wires, phase, n
        width = len(wires)
        self.nodes = {0: (width, 0, 0, 0), 1: (width, 1, 1, 1)}

        def visit(key, depth):
            if key not in self.nodes:
                pos, low, high = nodes[key]
                count = visit(low, pos+1) + visit(high, pos+1)
                self.nodes[key] = pos, low, high, count
            pos, _, _, count = self.nodes[key]
            return count << (pos - depth)

        self.marked = visit(root, 0)

    def _locate(self, rank, weights):
        """Read a lexicographic interval without listing its basis words."""
        key, word = self.root, 0
        for pos in range(len(self.wires)):
            q, low, high, _ = self.nodes[key]
            if q > pos:
                low = high = key
            j, _, _, count = self.nodes[low]
            remaining = len(self.wires) - pos - 1
            marked = count << (j - pos - 1)
            left = marked * weights[1] + ((1 << remaining) - marked) * weights[0]
            one = rank >= left
            if one:
                rank -= left
            key = high if one else low
            word = (word << 1) | one
        return word, key


def _phase_values(width, marked, rounds):
    """Signed amplitudes of the two classes, with a shared scale."""
    size = 1 << width
    # The two amplitudes are signed integers with a common scale. The
    # actual H-X-MCX-X-H gates implement I - 2|s><s|, including its sign.
    a = b = 1
    for _ in range(rounds):
        total = (size - marked)*b - marked*a
        a, b = -(a << (width-1)) - total, (b << (width-1)) - total
    shift = width + 2*rounds*(width-1)
    weights = b*b, a*a
    if width >= 2 * SCALE_BITS:
        scale = uniform_scale(shift)
        values = (b * scale, a * scale)
    else:
        scale = 1 << (shift // 2)
        factor = sqrt(.5) if shift % 2 else 1.
        values = (b/scale * factor, a/scale * factor)
    return shift, weights, values


class _PhaseReadout(_DecisionCounts):
    """Keep the full Born distribution using counts on decision branches."""

    def __init__(self, nodes, root, wires, phase, n, rounds, limit):
        super().__init__(nodes, root, wires, phase, n)
        width = len(wires)
        marked = self.marked
        size = 1 << width
        self.shift, self.weights, self.values = _phase_values(width, marked, rounds)

        # Equal-amplitude classes need only representatives for top-k.
        # Shots below use every member, independently of this display list.
        rows = []
        for outcome, count in enumerate((size - marked, marked)):
            if not self.weights[outcome]:
                continue
            k = min(limit, count)
            for i in range(k):
                rank = i * count // k
                rows.append(self._select(rank, (1-outcome, outcome)))
        self.words, self.amplitudes = self._arrays(rows)

    def _select(self, rank, weights):
        word, key = self._locate(rank, weights)
        return word, self.values[key]

    def coefficient_class(self, row):
        """Words on the same Boolean leaf have exactly the same amplitude."""
        if not row[self.phase] or row.sum() != row[self.wires].sum() + 1:
            return None
        key = self.root
        while key > 1:
            pos, low, high, _ = self.nodes[key]
            key = high if row[self.wires[pos]] else low
        return key

    def coefficients(self, bits):
        """Follow one decision path per requested word, including unlisted ties."""
        values = np.zeros(len(bits), dtype=self.amplitudes.dtype)
        for i, row in enumerate(bits):
            key = self.coefficient_class(row)
            if key is not None:
                values[i] = self.values[key]
        return values

    def _arrays(self, rows):
        from .wid_jump import _bits_for_words
        words, values = zip(*rows)
        bits = np.zeros((len(rows), self.n), np.uint8)
        bits[:, self.wires] = _bits_for_words(words, len(self.wires))
        bits[:, self.phase] = 1  # H|-> before the reversible suffix
        return bits, amplitudes(values)

    def draw(self, rng, first):
        rows = []
        for u in first:
            # Start with the normal seeded 53-bit uniform. Supply additional
            # random low bits for intervals finer than a binary64 draw.
            rank = int(u * (1 << 53))
            extra = self.shift - 53
            if extra > 0:
                tail = int.from_bytes(rng.bytes((extra+7)//8), "big") >> (-extra % 8)
                rank = (rank << extra) | tail
            else:
                rank >>= -extra
            rows.append(self._select(rank, self.weights))
        return self._arrays(rows)


def _wire_groups(layers, wires, phase):
    """Group wires only when their complete RZ and phase-target CZ histories agree."""
    history = {q: [] for q in wires}
    for layer in layers:
        angles = {q: [] for q in wires}
        swaps = set()
        for name, qs, params in layer:
            if name == "RZ":
                if qs[0] not in history:
                    return None
                angles[qs[0]].append(params[0])
            elif name == "CZ":
                # The Boolean proof establishes that work bits are zero here.
                if any(q != phase and q not in history for q in qs):
                    continue
                if phase not in qs:
                    return None
                other = qs[0] if qs[1] == phase else qs[1]
                swaps.symmetric_difference_update((other,))
            else:
                return None
        for q in wires:
            history[q].append((tuple(angles[q]), q in swaps))
    groups = {}
    for bit, q in enumerate(reversed(wires)):
        groups.setdefault(tuple(history[q]), []).append(bit)
    return groups


class _LayeredPhaseReadout(_DecisionCounts):
    """Propagate both X eigenstates of the phase qubit through every round.

    A word's oracle bit and Hamming weight in each group determine its whole
    evolution. Store the smaller truth set as ranks within weight classes.
    Every other word is represented by the complement of those ranks.
    """

    def __init__(self, nodes, root, wires, phase, n, groups, limit, budget, progress):
        super().__init__(nodes, root, wires, phase, n)
        self.groups = tuple(groups.values())
        width = len(wires)
        size = 1 << width
        bins = prod(len(g)+1 for g in self.groups)
        self.minority = int(self.marked <= size // 2)
        small = min(self.marked, size-self.marked)
        # Include both sectors, class indices, scratch, and the sparse ranks.
        need = bins*(384 + 16*len(groups)) + small*(256 + width//8)
        if need + 256*len(self.nodes) > budget:
            raise _TooLarge
        self.exceptions = {}
        weights = (1-self.minority, self.minority)
        for i in range(small):
            if progress and i % 4096 == 0:
                progress("frontier", 0, 1, i, small)
            word, _ = self._locate(i, weights)
            code, rank = self._index(word)
            self.exceptions.setdefault(code, []).append(rank)

        # Count every input once without building a 2**width state vector.
        dtype = object if width >= 63 else np.int64
        counts = np.ones(1, dtype=dtype)
        for g in self.groups:
            multiplicity = [comb(len(g), k) for k in range(len(g)+1)]
            counts = np.multiply.outer(counts, np.asarray(multiplicity, dtype=dtype)).ravel()
        rare = np.zeros_like(counts)
        for code, ranks in self.exceptions.items():
            ranks.sort()
            rare[code] = len(ranks)
        populations = np.stack((counts-rare, rare))
        if not self.minority:
            populations = populations[::-1]
        marked, self.codes = np.nonzero(populations)
        self.marked_classes = marked.astype(bool)
        self.sizes = populations[marked, self.codes]
        fractions = np.asarray(self.sizes / size, dtype=float)
        self.values = self._evolve(tuple(groups), fractions, progress)
        mass = np.abs(self.values)**2 * fractions
        if not np.isclose(mass.sum(), 1., rtol=1e-10, atol=0.):
            raise FloatingPointError("Invalid Wid phase-class probability")
        self.cdf = mass.ravel().cumsum()
        # Every class shares this factor. Apply it only to the selected rows.
        self.scale = uniform_scale(width) if width >= 2 * SCALE_BITS else 2.**(-width/2)
        self.nbytes = (sum(a.nbytes for a in (self.values, self.cdf, self.sizes,
                       self.codes, self.marked_classes)) + small*(256 + width//8))

        # Rank by the individual Born amplitudes, never the class masses.
        leaders = []
        for key in np.argsort(-np.abs(self.values.ravel()), kind="stable")[:limit]:
            if self.values.flat[key] == 0:
                break
            count = int(self.sizes[key % len(self.codes)])
            k = min(limit-len(leaders), count)
            leaders.extend((key, j*count//k) for j in range(k))
            if len(leaders) == limit:
                break
        self.words, self.amplitudes = self._rows(leaders)

    def _evolve(self, histories, fractions, progress):
        # Coefficients are relative to the uniform amplitude. Oracle X gates
        # change only |-> signs. The diffuser subtracts twice the weighted
        # mean in that sector and acts as identity on |+>.
        values = np.zeros((2, len(self.codes)), complex)
        values[1] = 1.
        digits = []
        left = self.codes
        for group in reversed(self.groups):
            left, k = np.divmod(left, len(group)+1)
            digits.append(k)
        digits.reverse()
        rounds = len(histories[0])
        for i in range(rounds):
            if progress:
                progress("frontier", 0, 1, i, rounds)
            values[1, self.marked_classes] *= -1
            values[1] -= 2 * np.sum(fractions * values[1])
            angle = np.zeros(len(self.codes))
            swap = np.zeros(len(self.codes), bool)
            for history, group, k in zip(histories, self.groups, digits):
                rotations, toggle = history[i]
                for theta in rotations:
                    angle += (k - len(group)/2) * theta
                if toggle:
                    swap ^= (k & 1).astype(bool)
            # Z maps |+> to |-> and vice versa. The terminal H maps these
            # sectors to computational bits 0 and 1 before Wid's suffix.
            values[:, swap] = values[::-1, swap]
            values *= np.exp(1j * angle)
        return values

    def _index(self, word):
        """Mixed-radix weights and combinatorial rank within those weights."""
        code = rank = 0
        for group in self.groups:
            weight = local = 0
            for i, bit in enumerate(group):
                if word >> bit & 1:
                    weight += 1
                    local += comb(i, weight)
            code = code * (len(group)+1) + weight
            rank = rank * comb(len(group), weight) + local
        return code, rank

    def _word(self, index, rank):
        code = int(self.codes[index])
        skipped = self.exceptions.get(code, ())
        if self.marked_classes[index] == self.minority:
            rank = skipped[rank]
        else:
            # Locate the requested rank in the complement of the sparse set.
            lo, hi = 0, len(skipped)
            while lo < hi:
                mid = (lo + hi) // 2
                if skipped[mid] - mid <= rank:
                    lo = mid + 1
                else:
                    hi = mid
            rank += lo
        word = 0
        for group in reversed(self.groups):
            code, k = divmod(code, len(group)+1)
            rank, local = divmod(rank, comb(len(group), k))
            for i in reversed(range(len(group))):
                if k and local >= comb(i, k):
                    word |= 1 << group[i]
                    local -= comb(i, k)
                    k -= 1
        return word

    def _rows(self, selections):
        from .wid_jump import _bits_for_words
        keys, ranks = zip(*selections)
        sectors, indices = np.divmod(keys, len(self.codes))
        words = [self._word(i, rank) for i, rank in zip(indices, ranks)]
        bits = np.zeros((len(words), self.n), np.uint8)
        bits[:, self.wires] = _bits_for_words(words, len(self.wires))
        bits[:, self.phase] = sectors
        return bits, self.values[sectors, indices] * self.scale

    def draw(self, rng, first):
        from .wid_jump import _draw_indices
        keys = _draw_indices(self.cdf, first)
        sizes = self.sizes[keys % len(self.codes)]
        if sizes.dtype == object:
            def choose(count):
                bits = (count-1).bit_length()
                while True:
                    candidate = int.from_bytes(rng.bytes((bits+7)//8), "big") >> (-bits % 8)
                    if candidate < count:
                        return candidate
            ranks = [choose(int(count)) for count in sizes]
        else:
            ranks = rng.integers(sizes).tolist()
        return self._rows(zip(keys, ranks))


def _explicit_phase(sections, wires, phase, n, rounds, limit):
    """Recognize the reversible equality tests emitted by phase_oracle."""
    from itertools import islice
    from types import SimpleNamespace
    from .wid_jump import _bits_for_words

    width = len(wires)
    masks = {q: 1 << (width-1-i) for i, q in enumerate(wires)}
    scratch = sorted(set(range(n)) - masks.keys() - {phase})
    if len(scratch) < width-2:
        return None
    prefix = wires[0]
    compute = []
    for q, work in zip(wires[1:-1], scratch):
        compute.append(("CCX", (prefix, q, work), ()))
        prefix = work
    toggle = ("CCX", (prefix, wires[-1], phase), ()) if width > 1 else ("CX", (prefix, phase), ())
    test = compute + [toggle] + compute[::-1]

    def marked_words(ops):
        result = set()
        i = 0
        while i < len(ops):
            word = (1 << width)-1
            start = i
            while i < len(ops) and ops[i][0] == "X":
                q, = ops[i][1]
                if q not in masks:
                    return None
                word ^= masks[q]
                i += 1
            flips = ops[start:i]
            if ops[i:i+len(test)] != test:
                return None
            i += len(test)
            if ops[i:i+len(flips)] != flips:
                return None
            i += len(flips)
            result.symmetric_difference_update((word,))
        return result

    if marked_words(sections[1]) != {0}:
        return None
    marked = marked_words(sections[0])
    if marked is None:
        return None
    _, weights, values = _phase_values(width, len(marked), rounds)
    candidates = []
    if weights[1]:
        candidates.extend(sorted(marked)[:limit])
    if weights[0]:
        unmarked = (i for i in range(1 << width) if i not in marked)
        candidates.extend(islice(unmarked, limit))
    candidates.sort(key=lambda word: (-weights[word in marked], word))
    chosen = candidates[:limit]
    bits = np.zeros((len(chosen), n), np.uint8)
    bits[:, wires] = _bits_for_words(chosen, width)
    bits[:, phase] = 1
    return SimpleNamespace(words=bits, amplitudes=amplitudes([values[w in marked] for w in chosen]))


def phase_prefix(operations, n, budget, limit, progress, *, direct=False):
    """Recognize a clean phase circuit before planning an exponential readout.

    Reject other preparations as soon as possible. Keep the terminal
    permutation separate so only the winning words need to pass through it.
    """
    ops = []
    end = 0
    prepared = False
    for name, wires, params in operations:
        if not prepared and name != "H":
            if not ops or name != "X":
                return None
            prepared = True
        if (len(ops) + n + 1) * 256 > budget:
            return None
        if len(set(wires)) != len(wires) or (params and not np.isfinite(params).all()):
            raise ValueError(f"Invalid gate {name} on wires {wires}")
        ops.append((name, wires, params))
        if name == "H":
            end = len(ops)
    if not prepared or not end:
        return None
    readout = phase_readout(ops[:end], n, budget - len(ops)*256, limit, progress, direct=direct)
    if readout is not None:
        return readout, ops[end:]


def phase_readout(ops, n, budget, limit, progress, *, direct=False):
    """Prove a repeated sign block and a zero-word reflection from the gates."""
    if not ops or ops[-1][0] != "H" or ops[0][0] != "H":
        return None
    phase = ops[-1][1][0]
    width = next((i for i, op in enumerate(ops) if op[0] != "H"), len(ops))
    wires = sorted(op[1][0] for op in ops[:width])
    if (not width or len(set(wires)) != width or phase in wires or width+3 >= len(ops)
            or ops[width][:2] != ("X", (phase,)) or ops[width+1][:2] != ("H", (phase,))):
        return None
    start = width + 2
    sections = []
    i = start
    for _ in range(2):
        j = i
        while j < len(ops)-1 and ops[j][0] != "H":
            name, qs, _ = ops[j]
            if name not in ("X", "CX", "CCX") or phase in qs[:-1]:
                return None
            j += 1
        layer = ops[j:j+width]
        if any(g != "H" for g, _, _ in layer) or sorted(q[0] for _, q, _ in layer) != wires:
            return None
        sections.append(ops[i:j])
        i = j + width
    period = i - start
    block = ops[start:i]
    layers = []
    while True:
        j = i
        while i < len(ops)-1 and ops[i][0] in ("CZ", "RZ"):
            i += 1
        layers.append(ops[j:i])
        if i == len(ops)-1:
            break
        if i+period > len(ops)-1 or ops[i:i+period] != block:
            return None
        i += period
    if direct:
        if any(layers):
            return None
        return _explicit_phase(sections, wires, phase, n, len(layers), limit)
    groups = _wire_groups(layers, wires, phase) if any(layers) else None
    if any(layers) and groups is None:
        return None
    if progress:
        progress("gates", 0, len(ops), 0, 0)
    functions = _BooleanFunctions(width, budget)
    initial = [0]*n
    try:
        zero = 1
        for pos in reversed(range(width)):
            initial[wires[pos]] = functions.node(pos, 0, 1)
            zero = functions.node(pos, zero, 0)
        if functions.phase(sections[1], initial, phase) != zero:
            return None
        root = functions.phase(sections[0], initial, phase)
        if root is None:
            return None
        nodes = functions.nodes
        del functions
        if groups is not None:
            return _LayeredPhaseReadout(nodes, root, wires, phase, n, groups, limit,
                                        budget, progress)
        return _PhaseReadout(nodes, root, wires, phase, n, len(layers), limit)
    except (_TooLarge, RecursionError):
        # Never approximate a Boolean function by dropping a branch.
        return None
