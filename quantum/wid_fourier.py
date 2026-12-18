"""Bounded, exhaustive Fourier readout for a phase-tagged reversible circuit."""

import numpy as np


def _transitions(program, wires):
    """Tabulate the actual work update for both values of the selected bit."""
    width = len(wires)
    size = 1 << width
    state = np.arange(2 * size, dtype=np.uint32)
    offsets = {q: i for i, q in enumerate(wires)}
    offsets[-2] = width  # The high bit is the read-only stage control.

    def bit(q):
        return 1 if q == -1 else (state >> offsets[q]) & 1

    for swap, a, b, c in program:
        if swap:
            toggle = bit(a) & (bit(b) ^ bit(c))
            state ^= (toggle << offsets[b]) | (toggle << offsets[c])
        else:
            state ^= (bit(a) & bit(b)) << offsets[c]
    state &= size - 1
    return state.reshape(2, size)


def _fill_column(column, labels, word, positions, angles):
    """Load input phases only for histories ending in this work word."""
    column.fill(0)
    chunk = 1 << 16
    for start in range(0, len(labels), chunk):
        ids = np.flatnonzero(labels[start:start+chunk] == word)
        if not len(ids):
            continue
        ids += start
        bins = np.zeros_like(ids)
        phase = np.zeros(len(ids))
        for i, (position, angle) in enumerate(zip(positions, angles)):
            bits = (ids >> i) & 1
            bins |= bits << position
            phase += angle * bits
        column[bins] = np.exp(1j * phase)


def fourier_peaks(n, program, ones, angles, order, limit, budget):
    """Rank full output words, keeping only one work sector's FFT at a time."""
    from .wid_jump import _ROW_BYTES

    inputs, outputs = order
    width = len(inputs)
    work = [q for q in range(n) if q not in angles]
    size = 1 << width
    # Histories, FFT buffers, selection indices, transition tables and scratch.
    needed = 56 * size + 48 * (1 << len(work)) + 64 * min(size, 1 << 16)
    if needed > min(budget, _ROW_BYTES):
        return None

    transitions = _transitions(program, work)
    labels = np.empty(size, dtype=np.uint32)
    labels[0] = sum(1 << i for i, q in enumerate(work) if q in ones)
    for i in range(width):
        half = 1 << i
        # Both branches use the old labels. Even the zero branch may write
        # to ancillas that affect later stages.
        labels[half:2*half] = transitions[1, labels[:half]]
        labels[:half] = transitions[0, labels[:half]]
    del transitions

    counts = np.bincount(labels)
    positions = [inputs.index(q) for q in angles]
    column = np.empty(size, dtype=np.complex128)
    best = []
    take = min(limit, size)
    tolerance = 16 * width * np.finfo(float).eps
    for word in np.argsort(-counts, kind="stable"):
        # Each path has magnitude 1/size after the two uniform transforms.
        # Stop only when even perfectly aligned paths cannot reach the cutoff.
        bound = counts[word] / size
        if not bound or (len(best) == limit and bound + tolerance < best[-1][0]):
            break
        _fill_column(column, labels, word, positions, angles.values())
        spectrum = np.fft.fft(column, norm="forward")
        magnitudes = np.abs(spectrum)
        for j in np.argpartition(magnitudes, -take)[-take:]:
            if magnitudes[j]:
                best.append((magnitudes[j], int(word), int(j), spectrum[j]))
        best.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
        del best[limit:], spectrum, magnitudes

    bits = np.zeros((len(best), n), np.uint8)
    for row, (_, word, frequency, _) in zip(bits, best):
        for value, wires in ((word, work), (frequency, outputs)):
            for i, q in enumerate(wires):
                row[q] = (value >> i) & 1
    return n, np.packbits(bits, axis=1).tobytes(), [entry[3] for entry in best], width
