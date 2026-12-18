"""Wid readout for open chains with one diagonal interaction per link."""

from heapq import nlargest

import numpy as np

from .wid_precision import PROMOTE, Product, amplitudes, wide


def chain_readout(n, operations, budget, unitary, leaders=0):
    """Build a two-dimensional bond for the bit shared at each interaction."""
    if n < 2 or n * 1024 > budget:
        return None
    adjacent = [[] for _ in range(n)]
    for name, qs, _ in operations():
        if len(qs) == 1:
            continue
        if name not in ("CZ", "CP", "RZZ"):
            return None
        a, b = qs
        if b in adjacent[a] or len(adjacent[a]) == 2 or len(adjacent[b]) == 2:
            return None
        adjacent[a].append(b)
        adjacent[b].append(a)
    ends = [q for q in range(n) if len(adjacent[q]) == 1]
    if len(ends) != 2:
        return None
    path = [ends[0]]
    while path[-1] != ends[1]:
        previous = path[-2] if len(path) > 1 else None
        path.append(next(q for q in adjacent[path[-1]] if q != previous))
    if len(path) != n:
        return None

    # Axes are output bit, incoming bit, outgoing bit. At a diagonal gate,
    # copy the left endpoint's current bit and apply the phase on the right.
    # Local gates between the links must stay in their original time order.
    pos = {q: i for i, q in enumerate(path)}
    sites = []
    for i in range(n):
        site = np.zeros((2, 1 if i == 0 else 2, 1 if i == n - 1 else 2), complex)
        site[0] = 1
        sites.append(site)
    for name, qs, params in operations():
        if len(qs) == 1:
            site = sites[pos[qs[0]]]
            site[:] = (unitary(name, params, 2) @ site.reshape(2, -1)).reshape(site.shape)
        else:
            i, j = sorted(map(pos.get, qs))
            sites[i][0, :, 1] = sites[i][1, :, 0] = 0
            sites[j] *= unitary(name, params, 4).diagonal().reshape(2, 2, 1)

    ranked = _leaders(sites, path, leaders, budget - n * 1024) if leaders else None
    return _Chain(path, sites, ranked)


class _Chain:
    def __init__(self, path, sites, ranked):
        self.path, self.sites, self.ranked = path, sites, ranked
        # Right-canonical form makes each branch's squared norm its conditional
        # probability. QR transfers the whole remaining factor, with no cutoff.
        for i in range(len(sites) - 1, 0, -1):
            site = sites[i]
            q, r = np.linalg.qr(site.transpose(0, 2, 1).reshape(-1, 2))
            sites[i] = q.reshape(2, -1, 2).transpose(0, 2, 1)
            sites[i - 1] = sites[i - 1] @ r.T

    def coefficients(self, bits):
        """Follow each requested word through the chain, retaining its phase."""
        prefix = np.ones((len(bits), 1), complex)
        scale = Product(len(bits), len(self.path))
        for wire, site in zip(self.path, self.sites):
            prefix = np.einsum("bi,bij->bj", prefix, site[bits[:, wire]])
            norm = np.max(np.abs(prefix), axis=1)
            # An impossible prefix stays zero for the rest of the chain.
            prefix /= np.where(norm, norm, 1.)[:, None]
            scale.multiply(norm)
        return prefix[:, 0] * scale.result()

    def draw(self, rng, first):
        bits = np.empty((len(first), len(self.path)), np.uint8)
        prefix = np.ones((len(first), 1), complex)
        scale = Product(len(first))
        for i, (wire, site) in enumerate(zip(self.path, self.sites)):
            zero, one = prefix @ site[0], prefix @ site[1]
            p0 = np.sum(np.abs(zero)**2, axis=1)
            p1 = np.sum(np.abs(one)**2, axis=1)
            u = first if i == 0 else rng.random(len(first))
            selected = u >= p0 / (p0 + p1)
            bits[:, wire] = selected
            norm = np.sqrt(np.where(selected, p1, p0))
            prefix = np.where(selected[:, None], one, zero) / norm[:, None]
            scale.multiply(norm)
        return bits, prefix[:, 0] * scale.result()


def _split(matrix):
    """Recognize exact outer products. Never drop a small singular value."""
    if matrix.shape[1] == 1:
        return matrix[:, 0], np.ones(1)
    if matrix.shape[0] == 1:
        return np.ones(1), matrix[0]
    for j in (0, 1):
        if not matrix[:, 1-j].any():
            return matrix[:, j], np.eye(2)[j]
        if not matrix[1-j].any():
            return np.eye(2)[j], matrix[j]
    for sign in (1, -1):
        if np.array_equal(matrix[0], sign * matrix[1]):
            return np.array([1, sign]), matrix[0]
    return None


def _leaders(sites, path, limit, budget):
    """Rank whole words when fixing a bit separates adjacent chain segments.

    At a split, every prefix ending in the same bit has the same remaining
    vector up to a scalar. Only the strongest 'limit' such scalars can win.
    Between splits carry both coherent components for every local word.
    """
    best = [[(0, 1.+0j)]]
    rows = np.ones((1, 1, 1), complex)
    for site in sites:
        parts = [_split(m) for m in site]
        if any(part is None for part in parts):
            if rows.nbytes * 8 > budget:
                return None  # Exact draws remain available for long segments.
            step = site.transpose(1, 0, 2).reshape(site.shape[1], -1)
            rows = (rows @ step).reshape(len(best), -1, site.shape[2])
            continue

        left, right = zip(*parts)
        scores = rows @ np.stack(left, axis=1)
        shift = rows.shape[1].bit_length()
        next_best = []
        for bit in (0, 1):
            candidates = []
            for prefixes, segment in zip(best, scores[:, :, bit]):
                ids = np.flatnonzero(segment)
                if len(ids) > limit:
                    ids = ids[np.argpartition(np.abs(segment[ids]), -limit)[-limit:]]
                for word, amp in prefixes:
                    if abs(amp) < PROMOTE:
                        amp = wide.mpc(amp)
                    for j in ids:
                        suffix = 2 * int(j) + bit
                        candidates.append(((word << shift) | suffix, amp * segment[j]))
            next_best.append(nlargest(limit, candidates, key=lambda pair: abs(pair[1])))
        rows = np.stack(right)[:, None, :]
        best = next_best

    winners = nlargest(limit, best[0] + best[1], key=lambda pair: abs(pair[1]))
    bits = np.empty((len(winners), len(path)), np.uint8)
    for i, (word, _) in enumerate(winners):
        bits[i, path] = list(map(int, format(word, f"0{len(path)}b")))
    return bits, amplitudes([amp for _, amp in winners])
