"""NumPy gate matrices, gate catalogue and inverse-pair simplification."""

from collections import deque
from itertools import islice
import math
import os

import numpy as np


# name -> (number of qubits, number of continuous parameters)
GATE_SPECS: dict[str, tuple[int, int]] = {
    "ID": (1, 0), "H": (1, 0), "X": (1, 0), "Y": (1, 0), "Z": (1, 0),
    "S": (1, 0), "SDG": (1, 0), "T": (1, 0), "TDG": (1, 0),
    "SX": (1, 0), "SXDG": (1, 0),
    "RX": (1, 1), "RY": (1, 1), "RZ": (1, 1), "P": (1, 1), "U": (1, 3),
    "CX": (2, 0), "CY": (2, 0), "CZ": (2, 0), "CH": (2, 0),
    "SWAP": (2, 0), "ISWAP": (2, 0),
    "CP": (2, 1), "CRX": (2, 1), "CRY": (2, 1), "CRZ": (2, 1),
    "RZZ": (2, 1), "RXX": (2, 1), "RYY": (2, 1),
    "CCX": (3, 0), "CSWAP": (3, 0),
}

GATE_ALIASES = {
    "CNOT": "CX", "I": "ID", "IDENTITY": "ID", "PHASE": "P", "U3": "U",
    "TOFFOLI": "CCX", "FREDKIN": "CSWAP", "CPHASE": "CP",
}


def norm_gate_name(name: str) -> str:
    n = str(name).strip().upper()
    return GATE_ALIASES.get(n, n)


def cmath_exp(phi: float) -> complex:
    return complex(math.cos(phi), math.sin(phi))


def gate_1q(
    name: str,
    params: tuple[float, ...] | float = (),
) -> np.ndarray:
    """Return the exact 2x2 complex128 unitary matrix for any 1-qubit gate."""
    if isinstance(params, (int, float)):
        p = (float(params),)
    else:
        p = tuple(float(x) for x in params)
    theta = p[0] if len(p) >= 1 else 0.0
    phi = p[1] if len(p) >= 2 else 0.0
    lam = p[2] if len(p) >= 3 else 0.0

    op = name.strip().upper()
    inv_s2 = 1.0 / math.sqrt(2.0)
    if op in ("I", "ID"):
        return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    if op == "H":
        return np.array([[inv_s2, inv_s2], [inv_s2, -inv_s2]], dtype=complex)
    if op == "X":
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    if op == "Y":
        return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    if op == "Z":
        return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    if op == "S":
        return np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=complex)
    if op == "SDG":
        return np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=complex)
    if op == "T":
        return np.array([[1.0, 0.0], [0.0, cmath_exp(math.pi / 4.0)]], dtype=complex)
    if op == "TDG":
        return np.array([[1.0, 0.0], [0.0, cmath_exp(-math.pi / 4.0)]], dtype=complex)
    if op == "SX":
        return np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], dtype=complex)
    if op == "SXDG":
        return np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]], dtype=complex)
    if op == "RX":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        return np.array([[c, s], [s, c]], dtype=complex)
    if op == "RY":
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        return np.array([[c, -s], [s, c]], dtype=complex)
    if op == "RZ":
        return np.array([[cmath_exp(-0.5 * theta), 0.0], [0.0, cmath_exp(0.5 * theta)]], dtype=complex)
    if op in ("P", "PHASE", "U1"):
        return np.array([[1.0, 0.0], [0.0, cmath_exp(theta)]], dtype=complex)
    if op == "U2":
        # U2(phi, lam) = U3(pi/2, phi, lam)
        phi_u2, lam_u2 = theta, phi
        return np.array(
            [
                [inv_s2, -inv_s2 * cmath_exp(lam_u2)],
                [inv_s2 * cmath_exp(phi_u2), inv_s2 * cmath_exp(phi_u2 + lam_u2)],
            ],
            dtype=complex,
        )
    if op in ("U", "U3"):
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        return np.array(
            [
                [c, -cmath_exp(lam) * s],
                [cmath_exp(phi) * s, cmath_exp(phi + lam) * c],
            ],
            dtype=complex,
        )
    raise ValueError(f"Unknown 1-qubit gate {name!r}")


def gate_2q(
    name: str,
    params: tuple[float, ...] | float = (),
) -> np.ndarray:
    """Return the exact (2, 2, 2, 2) complex128 unitary tensor U[i', j', i, j]."""
    if isinstance(params, (int, float)):
        theta = float(params)
    else:
        theta = float(params[0]) if len(params) >= 1 else 0.0
    op = name.strip().upper()

    if op in ("CNOT", "CX"):
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=complex,
        )
    elif op == "CY":
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]],
            dtype=complex,
        )
    elif op == "CZ":
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]],
            dtype=complex,
        )
    elif op == "CH":
        s = 1.0 / math.sqrt(2.0)
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, s, s], [0, 0, s, -s]],
            dtype=complex,
        )
    elif op == "SWAP":
        mat = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=complex,
        )
    elif op == "ISWAP":
        mat = np.array(
            [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]],
            dtype=complex,
        )
    elif op in ("CP", "CU1", "CRZ_PHASE"):
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, cmath_exp(theta)]],
            dtype=complex,
        )
    elif op == "CRX":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, s], [0, 0, s, c]],
            dtype=complex,
        )
    elif op == "CRY":
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, -s], [0, 0, s, c]],
            dtype=complex,
        )
    elif op == "CRZ":
        em = cmath_exp(-0.5 * theta)
        ep = cmath_exp(0.5 * theta)
        mat = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, em, 0], [0, 0, 0, ep]],
            dtype=complex,
        )
    elif op == "RZZ":
        ep = cmath_exp(0.5 * theta)
        em = cmath_exp(-0.5 * theta)
        mat = np.array(
            [[em, 0, 0, 0], [0, ep, 0, 0], [0, 0, ep, 0], [0, 0, 0, em]],
            dtype=complex,
        )
    elif op == "RXX":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        mat = np.array(
            [[c, 0, 0, s], [0, c, s, 0], [0, s, c, 0], [s, 0, 0, c]],
            dtype=complex,
        )
    elif op == "RYY":
        c = math.cos(0.5 * theta)
        s = -1.0j * math.sin(0.5 * theta)
        mat = np.array(
            [[c, 0, 0, -s], [0, c, s, 0], [0, s, c, 0], [-s, 0, 0, c]],
            dtype=complex,
        )
    else:
        raise ValueError(f"Unknown 2-qubit gate {name!r}")
    return mat.reshape(2, 2, 2, 2)


def extract_gate_ops_ccx(c1: int, c2: int, t: int) -> list[tuple[str, tuple[int, ...], tuple[float, ...]]]:
    return [
        ("H", (t,), ()), ("CX", (c2, t), ()), ("TDG", (t,), ()), ("CX", (c1, t), ()),
        ("T", (t,), ()), ("CX", (c2, t), ()), ("TDG", (t,), ()), ("CX", (c1, t), ()),
        ("T", (c2,), ()), ("T", (t,), ()), ("H", (t,), ()), ("CX", (c1, c2), ()),
        ("T", (c1,), ()), ("TDG", (c2,), ()), ("CX", (c1, c2), ()),
    ]


_SELF_INV_1Q = {"H", "X", "Y", "Z", "ID"}
_INV_PAIR_1Q = {"S": "SDG", "SDG": "S", "T": "TDG", "TDG": "T", "SX": "SXDG", "SXDG": "SX"}
_ROT_1Q = {"RX", "RY", "RZ", "P"}
_SELF_INV_2Q = {"CX", "CY", "CZ", "SWAP"}
_ROT_2Q = {"CP", "CRZ", "CRX", "CRY", "RZZ", "RXX", "RYY"}


def _angles_negate(a: float, b: float) -> bool:
    s = (float(a) + float(b)) % (2.0 * math.pi)
    return min(s, 2.0 * math.pi - s) < 1e-9


def _is_ccx_block(op) -> bool:
    # _phase_blocks verifies all 15 primitives. The 17-gate H CCX H is CCZ.
    return op[0] == "_PHASE_BLOCK" and len(op[2]) == 15


def _is_inverse_gate(prev, cur) -> bool:
    pname, pqs, pps = prev
    cname, cqs, cps = cur
    if pname == "_PHASE_BLOCK":
        if _is_ccx_block(prev) and _is_ccx_block(cur):
            # The two controls are interchangeable, the target is fixed.
            return pqs == cqs or pqs == (cqs[1], cqs[0], cqs[2])
        # Never confuse a protected CCZ with a CCX on the same wires.
        return prev == cur
    if tuple(pqs) != tuple(cqs):
        return False
    if len(pqs) == 1:
        if pname in _SELF_INV_1Q:
            return cname == pname
        if pname in _INV_PAIR_1Q:
            return cname == _INV_PAIR_1Q[pname]
        if pname in _ROT_1Q:
            return cname == pname and len(pps) == 1 and len(cps) == 1 and _angles_negate(pps[0], cps[0])
        if pname == "U":
            return (
                cname == "U" and len(pps) == 3 and len(cps) == 3
                and _angles_negate(pps[0], cps[0])
                and _angles_negate(pps[1], cps[2])
                and _angles_negate(pps[2], cps[1])
            )
        return False
    if pname in _SELF_INV_2Q:
        return cname == pname
    if pname in _ROT_2Q:
        return cname == pname and len(pps) == 1 and len(cps) == 1 and _angles_negate(pps[0], cps[0])
    return False


def simplify_gate_ops(ops):
    return list(iter_simplified_ops(ops, window=0))


def _wire_basis(op, q):
    """Pauli basis in which this operator is diagonal on wire q, if known."""
    name, wires, params = op
    if name in ("CZ", "CP", "Z", "RZ", "S", "SDG", "T", "TDG"):
        return "Z"
    if name in ("X", "RX", "SX", "SXDG"):
        return "X"
    if name == "CX" or name == "_PHASE_BLOCK":
        # The protected H CCX H block is a CCZ.
        return "Z" if q != wires[-1] or len(params) == 17 else "X"
    return None


STREAM_SIMPLIFY_WINDOW = int(os.environ.get("SMQ_STREAM_SIMPLIFY_WINDOW", "16384"))
_BLOCK_LOOKAHEAD = 17  # H, the 15 Toffoli primitives, H


class _StreamingSimplifier:
    """Incremental ``simplify_gate_ops`` with a bounded look-back window."""

    __slots__ = ("window", "slots", "alive", "per_q", "next_slot", "_first_removed")

    def __init__(self, window: int = STREAM_SIMPLIFY_WINDOW) -> None:
        self.window = int(window)
        self.slots: dict[int, tuple] = {}
        self.alive: dict[int, None] = {}
        self.per_q: dict[int, list[int]] = {}
        self.next_slot = 0
        self._first_removed: int | None = None

    def _clean(self, q: int) -> list[int]:
        st = self.per_q.get(q)
        if st:
            alive = self.alive
            while st and st[-1] not in alive:
                st.pop()
        return st or []

    def _inverse(self, cur):
        """Find a cancellable slot and the parity of target Z gates crossed."""
        candidate = None
        target = cur[1][-1] if cur[0] == "CX" or _is_ccx_block(cur) else None
        kickback = False
        # Start on the shortest stack so a fresh target of a common control
        # immediately rules out cancellation.
        for q in sorted(cur[1], key=lambda q: len(self.per_q.get(q, ()))):
            basis = _wire_basis(cur, q)
            for sid in reversed(self._clean(q)):
                prev = self.slots.get(sid)
                if prev is None:
                    continue
                if q == target and prev[0] == "Z":
                    # CCX Z_t CCX = Z_t CZ_ab and CX Z_t CX = Z_t Z_a.
                    # Leave Z_t in place. All other crossed gates must
                    # commute with the controlled X and the control phase.
                    kickback = not kickback
                    continue
                if _is_inverse_gate(prev, cur):
                    # Crossing a controlled gate must also preserve global
                    # phase. A lone 2*pi spin rotation contributes a minus.
                    if (sid != self.per_q[q][-1] and cur[0] in ("RX", "RZ")
                            and prev[2][0] != -cur[2][0]):
                        return None
                    if candidate is not None and candidate != sid:
                        return None
                    candidate = sid
                    break
                # A surviving Z can sit between diagonal inverses on one wire.
                if basis == "Z" and prev[0] == "Z":
                    continue
                if basis is None or prev[1] == cur[1] or _wire_basis(prev, q) != basis:
                    return None
            else:
                return None
        return (candidate, kickback) if candidate is not None else None

    def _insert(self, op) -> None:
        name, qs, ps = op
        cur = (name, tuple(qs), tuple(ps))
        qset = cur[1]
        match = self._inverse(cur)
        if match is not None:
            cand, kickback = match
            del self.alive[cand]
            del self.slots[cand]
            if self._first_removed is None or cand < self._first_removed:
                self._first_removed = cand
            if kickback:
                self._insert(("Z" if name == "CX" else "CZ", qset[:-1], ()))
        else:
            sid = self.next_slot
            self.next_slot += 1
            self.slots[sid] = cur
            self.alive[sid] = None
            for q in qset:
                self.per_q.setdefault(int(q), []).append(sid)

    def _settle(self) -> None:
        # A cancellation can leave earlier gates adjacent, e.g. two Zs
        # stranded by kickback. Each changed pass removes at least one
        # primitive, even when it also inserts a control phase.
        while self._first_removed is not None:
            first = self._first_removed
            self._first_removed = None
            # Replay only the affected suffix, including enough preceding
            # blocks for a new pattern spanning the gap. The intact prefix
            # stays indexed, so a match can still reach any earlier wire.
            pending = deque()
            overlap = 0
            while self.alive and overlap < _BLOCK_LOOKAHEAD - 1:
                sid, _ = self.alive.popitem()
                item = self.slots.pop(sid)
                for q in item[1]:
                    self._clean(q)
                pending.appendleft(item)
                if sid < first:
                    overlap += 1
            primitives = (op for item in pending for op in _expand_block(item))
            for op in _controlled_phases(_phase_blocks(primitives)):
                self._insert(op)

    def push(self, op) -> list:
        self._insert(op)
        emit: list = []
        if self.window > 0:
            alive = self.alive
            if len(alive) > self.window:
                # Once emitted, a gate cannot be revisited by a later pass.
                self._settle()
            while len(alive) > self.window:
                oldest = next(iter(alive))
                emit.append(self.slots.pop(oldest))
                del alive[oldest]
            if self.next_slot > 1024 and self.next_slot % 4096 == 0:
                self._compact()
        return emit

    def _compact(self) -> None:
        alive = self.alive
        slots = self.slots
        per_q: dict[int, list[int]] = {}
        for sid in alive:
            for q in slots[sid][1]:
                per_q.setdefault(int(q), []).append(sid)
        self.per_q = per_q

    def flush(self) -> list:
        self._settle()
        out = [self.slots[sid] for sid in self.alive]
        self.slots.clear()
        self.alive.clear()
        for st in self.per_q.values():
            st.clear()
        self.per_q.clear()
        return out


def _controlled_phases(blocks):
    """Expose H(target) CX H(target) as CZ after protecting Toffoli blocks."""
    pending = deque()
    for op in blocks:
        pending.append(op)
        if len(pending) == 3:
            first, middle, last = pending
            if (first[0] == "H" and first == last and middle[0] == "CX"
                    and first[1][0] == middle[1][1]):
                yield "CZ", middle[1], ()
                pending.clear()
            else:
                yield pending.popleft()
    yield from pending


def iter_simplified_ops(ops, window: int = STREAM_SIMPLIFY_WINDOW):
    """Simplify to a fixed point within the live window, or globally for window=0."""
    simplifier = _StreamingSimplifier(window)
    for op in _controlled_phases(_phase_blocks(ops)):
        for item in simplifier.push(op):
            yield from _expand_block(item)
    for item in simplifier.flush():
        yield from _expand_block(item)


def _expand_block(item):
    if item[0] == "_PHASE_BLOCK":
        yield from item[2]
    else:
        yield item


def _phase_blocks(ops):
    """Protect both CCX and H CCX H using at most 17 primitive lookahead slots."""
    source = iter(ops)
    pending = deque(islice(source, _BLOCK_LOOKAHEAD))
    while pending:
        if pending[0][0] == "H" and len(pending) >= 15:
            for j in (1, 0):
                if (len(pending) < 15 + 2*j or pending[j + 1][0] != "CX"
                        or pending[j + 3][0] != "CX"):
                    continue
                t = pending[0][1][0]
                wires = (pending[j + 3][1][0], pending[j + 1][1][0], t)
                body = extract_gate_ops_ccx(*wires)
                if j:
                    body = [pending[0], *body, pending[0]]
                if all(a == b for a, b in zip(body, pending)):
                    yield "_PHASE_BLOCK", wires, tuple(pending.popleft() for _ in body)
                    break
            else:
                yield pending.popleft()
        else:
            yield pending.popleft()
        pending.extend(islice(source, _BLOCK_LOOKAHEAD - len(pending)))
