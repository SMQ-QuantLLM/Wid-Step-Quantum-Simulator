"""Compile a user-supplied Boolean oracle into Wid's reversible phase circuit."""

from collections.abc import Callable, Iterable
from operator import index


def _mark(width: int, word: str) -> list[str]:
    """Toggle the phase wire exactly on word, returning all work wires to zero."""
    flip = [f"x q[{i}];" for i, bit in enumerate(word) if bit == "0"]
    if width == 1:
        return flip + ["cx q[0],p[0];"] + flip

    # Store prefix ANDs until only two controls remain on the final CCX.
    prefix = "q[0]"
    compute = []
    for i in range(1, width - 1):
        target = f"work[{i-1}]"
        compute.append(f"ccx {prefix},q[{i}],{target};")
        prefix = target
    toggle = f"ccx {prefix},q[{width-1}],p[0];"
    return flip + compute + [toggle] + compute[::-1] + flip


def phase_oracle(width: int, marked: Callable[[str], bool] | Iterable[str], *,
                 rounds: int = 1) -> str:
    """Build OpenQASM 2 for repeated sign flips and zero-word reflections.

    A predicate is called once per word in binary order. Pass marked words
    directly to avoid that enumeration. The first width bits are the answer.
    The phase wire and max(0, width-2) work wires finish in zero.
    """
    width, rounds = index(width), index(rounds)
    if width < 1 or rounds < 1:
        raise ValueError("width and rounds must be positive")
    if callable(marked):
        words = (format(i, f"0{width}b") for i in range(1 << width))
        selected = filter(marked, words)
    else:
        selected = [marked] if isinstance(marked, str) else marked

    program = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{width}];", "qreg p[1];"]
    if width > 2:
        program.append(f"qreg work[{width-2}];")
    program.extend(["h q;", "x p[0];", "h p[0];"])

    block = []
    seen = set()
    for word in selected:
        if not isinstance(word, str) or len(word) != width or set(word) - {"0", "1"}:
            raise ValueError(f"Expected a {width}-bit binary word")
        if word not in seen:
            block.extend(_mark(width, word))
            seen.add(word)
    block.extend(["h q;", *_mark(width, "0" * width), "h q;"])
    # Wid's reflection is I - 2|s><s|. Correct the overall sign once
    # for odd rounds while the phase wire is in |1>, then clear it.
    program.extend(block * rounds)
    program.append("h p[0];")
    if rounds % 2:
        program.append("z p[0];")
    program.append("x p[0];")
    return "\n".join(program)
