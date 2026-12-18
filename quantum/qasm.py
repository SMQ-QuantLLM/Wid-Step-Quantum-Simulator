"""OpenQASM 2.x and static 3.0 imports with shared lazy instruction expansion."""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

from .gates import GATE_SPECS, norm_gate_name


@dataclass(slots=True)
class Instruction:
    kind: str
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()


@dataclass
class _Circuit:
    n_qubits: int
    instructions: _LazyInstructions
    primitive_count: int
    qasm_mid_measurement: bool
    dispatch: object = None


_MAX_MACRO_DEPTH = 512
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PRIMITIVE_COST_CACHE: dict[tuple[str, int], int] = {}


class QASMExpansionError(ValueError):
    """The requested gate list would exceed the compiler workspace."""


@dataclass(slots=True)
class BodyStmt:
    """One executable statement inside a custom OpenQASM gate body."""

    name: str
    params: tuple[str, ...]
    operands: tuple[str, ...]


@dataclass(slots=True)
class GateDef:
    """A reusable OpenQASM ``gate`` definition."""

    name: str
    params: tuple[str, ...]
    qubits: tuple[str, ...]
    body: tuple[BodyStmt, ...]
    source: tuple[int, int]  # (1-based source line, character offset)
    qubit_pos: dict[str, int]
    param_pos: dict[str, int]

    @property
    def arity(self) -> int:
        """Number of formal qubit arguments."""
        return len(self.qubits)


@dataclass(slots=True)
class _TopInvocation:
    """One fully-resolved top-level gate invocation (after broadcasting)."""

    name: str
    params: tuple[float, ...]
    qubits: tuple[int, ...]
    source: tuple[int, int]


class _LazyInstructions:
    """A re-iterable, streaming primitive-instruction sequence."""

    __slots__ = ("_invocations", "_registry", "primitive_count")

    def __init__(
        self,
        invocations: Sequence[_TopInvocation],
        registry: dict[str, GateDef],
        primitive_count: int,
    ) -> None:
        self._invocations = tuple(invocations)
        self._registry = registry
        self.primitive_count = int(primitive_count)

    def __iter__(self):
        for inv in self._invocations:
            yield from _expand_invocation(inv, self._registry)

    def __len__(self):
        return self.primitive_count


def _qasm_eval(expr: str, env: dict[str, float] | None = None) -> float:
    """Safely evaluate a QASM parameter expression."""
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    funcs = {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "exp": math.exp,
        "ln": math.log,
        "sqrt": math.sqrt,
    }
    text = expr.strip()
    if not text:
        raise ValueError("empty QASM parameter expression")
    environment = env or {}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in environment:
                return float(environment[node.id])
            if node.id == "pi":
                return math.pi
            if node.id == "tau":
                return 2.0 * math.pi
            raise ValueError(f"unknown name {node.id!r} in expression {expr!r}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in funcs
            and len(node.args) == 1
        ):
            return funcs[node.func.id](ev(node.args[0]))
        raise ValueError(f"unsupported expression: {expr!r}")

    try:
        tree = ast.parse(text.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid QASM parameter expression {expr!r}") from exc
    return float(ev(tree))


def _validate_qasm_expr(expr: str, allowed: set[str]) -> None:
    """Check names/operators in a parameter expression without evaluating it."""
    text = expr.strip()
    if not text:
        raise ValueError("empty QASM parameter expression")
    funcs = {"sin", "cos", "tan", "exp", "ln", "sqrt"}
    ops = {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow}

    def check(node) -> None:
        if isinstance(node, ast.Expression):
            check(node.body)
            return
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return
        if isinstance(node, ast.Name):
            if node.id not in allowed and node.id not in ("pi", "tau"):
                raise ValueError(f"unknown name {node.id!r} in expression {expr!r}")
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            check(node.operand)
            return
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            check(node.left)
            check(node.right)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in funcs
            and len(node.args) == 1
        ):
            check(node.args[0])
            return
        raise ValueError(f"unsupported expression: {expr!r}")

    try:
        tree = ast.parse(text.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid QASM parameter expression {expr!r}") from exc
    check(tree)


def _qasm_gate(name: str, params: Sequence[float]) -> tuple[str, list[float]]:
    """Map a QASM primitive name to the existing GATE_SPECS catalogue."""
    n = name.strip().lower()
    p = [float(x) for x in params]
    if n == "u1":
        if len(p) != 1:
            raise ValueError(f"gate 'u1' expects 1 parameter, got {len(p)}")
        return "P", p
    if n == "u2":
        if len(p) != 2:
            raise ValueError(f"gate 'u2' expects 2 parameters, got {len(p)}")
        return "U", [math.pi / 2.0, p[0], p[1]]
    if n == "u3":
        if len(p) != 3:
            raise ValueError(f"gate 'u3' expects 3 parameters, got {len(p)}")
        return "U", p
    if n == "cu1":
        if len(p) != 1:
            raise ValueError(f"gate 'cu1' expects 1 parameter, got {len(p)}")
        return "CP", p
    up = norm_gate_name(name)
    spec = GATE_SPECS.get(up)
    if spec is None:
        raise ValueError(f"QASM gate '{name}' is not supported")
    if len(p) != spec[1]:
        raise ValueError(f"gate '{name}' expects {spec[1]} parameter(s), got {len(p)}")
    return up, p


def _primitive_leaf_cost(name: str, nparams: int) -> int:
    """Number of primitive 1q/2q instructions emitted by one primitive call."""
    key = (name.strip().lower(), int(nparams))
    cached = _PRIMITIVE_COST_CACHE.get(key)
    if cached is not None:
        return cached
    canonical, _ = _qasm_gate(name, [0.0] * nparams)
    if canonical == "CCX":
        cost = 15
    elif canonical == "CSWAP":
        cost = 17
    else:
        cost = 1
    _PRIMITIVE_COST_CACHE[key] = cost
    return cost


def _starts_keyword(text: str, word: str) -> bool:
    word = word.lower()
    if not text[: len(word)].lower() == word:
        return False
    return len(text) == len(word) or not (text[len(word)].isalnum() or text[len(word)] == "_")


def _skip_ws(text: str, index: int, end: int | None = None) -> int:
    limit = len(text) if end is None else end
    while index < limit and text[index].isspace():
        index += 1
    return index


def _matching(
    text: str, start: int, open_ch: str, close_ch: str, end: int | None = None
) -> int:
    """Return the index of the delimiter matching ``text[start]``."""
    limit = len(text) if end is None else end
    if start >= limit or text[start] != open_ch:
        raise ValueError(f"expected {open_ch!r} at offset {start}")
    if open_ch == "(":
        close = text.find(")", start + 1, limit)
        if (
            close >= 0
            and text.find("(", start + 1, close) < 0
            and "'" not in text[start:close]
            and '"' not in text[start:close]
        ):
            return close
    depth = 0
    quote: str | None = None
    escaped = False
    for i in range(start, limit):
        ch = text[i]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unterminated {open_ch!r} starting at offset {start}")


def _find_open_brace(text: str, start: int, end: int) -> int:
    """Find a gate definition's opening brace outside parentheses/brackets."""
    parens = brackets = 0
    quote: str | None = None
    escaped = False
    for i in range(start, end):
        ch = text[i]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            parens += 1
        elif ch == ")":
            parens -= 1
            if parens < 0:
                raise ValueError(f"unbalanced ')' at offset {i}")
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets -= 1
            if brackets < 0:
                raise ValueError(f"unbalanced ']' at offset {i}")
        elif ch == "{" and parens == 0 and brackets == 0:
            return i
        elif ch == ";" and parens == 0 and brackets == 0:
            raise ValueError(f"gate definition is missing '{{' near offset {i}")
    raise ValueError("unterminated gate definition header")


def _scan_statement_end(text: str, start: int, end: int) -> int:
    """Return the semicolon ending a statement, respecting nesting and strings."""
    parens = brackets = braces = 0
    quote: str | None = None
    escaped = False
    for i in range(start, end):
        ch = text[i]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            parens += 1
        elif ch == ")":
            parens -= 1
            if parens < 0:
                raise ValueError(f"unbalanced ')' at offset {i}")
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets -= 1
            if brackets < 0:
                raise ValueError(f"unbalanced ']' at offset {i}")
        elif ch == "{":
            braces += 1
        elif ch == "}":
            if braces == 0:
                raise ValueError(f"unexpected '}}' at offset {i}")
            braces -= 1
        elif ch == ";" and parens == brackets == braces == 0:
            return i
    if quote is not None:
        raise ValueError("unterminated string in QASM statement")
    if parens or brackets or braces:
        raise ValueError("unterminated parenthesized/bracketed/braced QASM statement")
    return end


def _iter_statements(text: str, start: int, end: int):
    """Yield semicolon-terminated gate-body statements in ``[start, end)``."""
    i = start
    while i < end:
        i = _skip_ws(text, i, end)
        if i >= end:
            return
        if text[i] == ";":
            i += 1
            continue
        j = text.find(";", i, end)
        if j < 0:
            j = end
        stmt = text[i:j].strip()
        if stmt:
            yield stmt
        i = j + 1


def _split_operands(text: str) -> tuple[str, ...]:
    """Split a QASM qubit-operand list; operands never contain commas."""
    if not text:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split on *sep* while ignoring separators inside (), [], {}, or strings."""
    parts: list[str] = []
    start = 0
    parens = brackets = braces = 0
    quote: str | None = None
    escaped = False
    for i, ch in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            parens += 1
        elif ch == ")":
            parens -= 1
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets -= 1
        elif ch == "{":
            braces += 1
        elif ch == "}":
            braces -= 1
        elif ch == sep and parens == brackets == braces == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _split_name_list(text: str, what: str) -> tuple[str, ...]:
    if not text.strip():
        return ()
    names = [x for x in re.split(r"[\s,]+", text.strip()) if x]
    for name in names:
        if _IDENTIFIER.fullmatch(name) is None:
            raise ValueError(f"bad {what} name {name!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate name in {what}: {names!r}")
    return tuple(names)


def _parse_call_statement(stmt: str, where: str) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Parse ``name(params) operands`` without splitting nested parentheses."""
    text = stmt.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    m = _IDENTIFIER.match(text)
    if m is None:
        raise ValueError(f"cannot parse gate statement in {where}: {stmt[:80]!r}")
    name = m.group(0)
    i = _skip_ws(text, m.end())
    params: tuple[str, ...] = ()
    if i < len(text) and text[i] == "(":
        close = _matching(text, i, "(", ")", len(text))
        params = tuple(_split_top_level(text[i + 1 : close], ","))
        i = _skip_ws(text, close + 1)
    rest = text[i:].strip()
    operands = _split_operands(rest)
    return name, params, operands


def _parse_gate_header(
    header: str, offset: int, line: int
) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[int, int]]:
    """Parse ``gate name(params) a,b,...`` (without the opening brace)."""
    text = header.strip()
    m = re.match(r"gate\b", text)
    if m is None:
        raise ValueError(f"malformed gate header: {header[:80]!r}")
    i = _skip_ws(text, m.end())
    m = _IDENTIFIER.match(text, i)
    if m is None:
        raise ValueError(f"malformed gate definition name: {header[:80]!r}")
    name = m.group(0)
    i = _skip_ws(text, m.end())
    params: tuple[str, ...] = ()
    if i < len(text) and text[i] == "(":
        close = _matching(text, i, "(", ")", len(text))
        params = _split_name_list(text[i + 1 : close], f"gate {name} parameter")
        i = _skip_ws(text, close + 1)
    qubits = _split_name_list(text[i:], f"gate {name} qubit argument")
    return name, params, qubits, (int(line), int(offset))


def _parse_gate_body(text: str, start: int, end: int, gate_name: str) -> tuple[BodyStmt, ...]:
    body: list[BodyStmt] = []
    forbidden = {
        "if", "reset", "opaque", "gate", "measure", "qreg", "creg",
        "include", "openqasm",
    }
    for stmt in _iter_statements(text, start, end):
        name, params, operands = _parse_call_statement(stmt, f"gate {gate_name}")
        low_name = name.lower()
        if low_name == "barrier":
            continue
        if low_name in forbidden:
            raise ValueError(f"unsupported QASM statement inside gate {gate_name!r}: {stmt[:80]!r}")
        body.append(BodyStmt(name, params, operands))
    return tuple(body)


class _LineTracker:
    """Incremental offset -> line-number conversion over one source string."""

    __slots__ = ("text", "pos", "line")

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.line = 1

    def line_at(self, target: int) -> int:
        if target < self.pos:
            self.pos = 0
            self.line = 1
        self.line += self.text.count("\n", self.pos, target)
        self.pos = target
        return self.line


def _strip_qasm_comments(text: str) -> str:
    text = re.sub(r"//[^\n]*", "", text)
    if "/*" in text:
        text = re.sub(
            r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S
        )
    return text


def _scan_qasm_structure(text: str) -> tuple[dict[str, GateDef], list[tuple[str, int, int]]]:
    """Separate gate-definition blocks from top-level statements structurally."""
    registry: dict[str, GateDef] = {}
    top = list(_iter_qasm_structure(_strip_qasm_comments(text), registry))
    return registry, top


def _iter_qasm_structure(text, registry):
    """Yield statements with their source positions from comment-free text."""
    tracker = _LineTracker(text)
    i = 0
    n = len(text)
    while i < n:
        i = _skip_ws(text, i, n)
        if i >= n:
            break
        if text[i] == ";":
            i += 1
            continue
        is_gate = text.startswith("gate", i) and (
            i + 4 >= n or not (text[i + 4].isalnum() or text[i + 4] == "_")
        )
        if is_gate:
            line = tracker.line_at(i)
            brace = _find_open_brace(text, i + 4, n)
            close = _matching(text, brace, "{", "}", n)
            name, params, qubits, source = _parse_gate_header(text[i:brace], i, line)
            if name in registry:
                raise ValueError(f"duplicate OpenQASM gate definition {name!r} at line {line}")
            body = _parse_gate_body(text, brace + 1, close, name)
            registry[name] = GateDef(
                name=name,
                params=params,
                qubits=qubits,
                body=body,
                source=source,
                qubit_pos={q: k for k, q in enumerate(qubits)},
                param_pos={p: k for k, p in enumerate(params)},
            )
            i = close + 1
            i = _skip_ws(text, i, n)
            if i < n and text[i] == ";":
                i += 1
            continue
        line = tracker.line_at(i)
        j = _scan_statement_end(text, i, n)
        stmt = text[i:j].strip()
        if stmt:
            yield stmt, i, line
        i = j + 1


def _resolve_top_operands(
    operands: Sequence[str], qregs: dict[str, tuple[int, int]], where: str
) -> list[tuple[int, ...]]:
    """Resolve indexed qubits / register-wide operands, including broadcasting."""
    columns: list[tuple[int, int, bool]] = []
    width: int | None = None
    for token in operands:
        text = token.strip()
        if text.endswith("]"):
            left = text.rfind("[")
            if left <= 0:
                raise ValueError(f"bad qubit operand {token!r} in {where}")
            reg = text[:left].strip()
            index_text = text[left + 1 : -1].strip()
            if not index_text.isdigit():
                raise ValueError(f"bad qubit index in operand {token!r} in {where}")
            index = int(index_text)
        else:
            reg = text
            index = None
        if reg not in qregs:
            raise ValueError(f"unknown qubit register {reg!r} in {where}")
        offset, size = qregs[reg]
        if index is None:
            if width is None:
                width = size
            elif width != size:
                raise ValueError(f"mismatched register widths in {where}")
            columns.append((offset, size, True))
        else:
            if index >= size:
                raise ValueError(f"qubit index q[{index}] out of range in {where}")
            columns.append((offset + index, 1, False))
    reps = width if width is not None else 1
    resolved: list[tuple[int, ...]] = []
    for r in range(reps):
        resolved.append(
            tuple(offset + r if is_register else offset for offset, _size, is_register in columns)
        )
    return resolved


def _validate_measure(
    stmt: str, qregs: dict[str, tuple[int, int]], cregs: dict[str, tuple[int, int]]
) -> None:
    m = re.fullmatch(
        r"measure\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[\s*(\d+)\s*\])?"
        r"\s*->\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[\s*(\d+)\s*\])?",
        stmt,
    )
    if m is None:
        raise ValueError(f"malformed measure statement: {stmt[:100]!r}")
    qreg, qidx, creg, cidx = m.groups()
    if qreg not in qregs:
        raise ValueError(f"unknown qreg {qreg!r} in measurement")
    if creg not in cregs:
        raise ValueError(f"unknown creg {creg!r} in measurement")
    qoff, qsize = qregs[qreg]
    coff, csize = cregs[creg]
    if (qidx is None) != (cidx is None):
        raise ValueError(f"cannot mix register and indexed operands in measurement: {stmt!r}")
    if qidx is None:
        if qsize != csize:
            raise ValueError(f"mismatched measurement register widths in {stmt!r}")
        return
    qi, ci = int(qidx), int(cidx)
    if qi >= qsize:
        raise ValueError(f"qreg index out of range in {stmt!r}")
    if ci >= csize:
        raise ValueError(f"creg index out of range in {stmt!r}")
    _ = (qoff, coff)


def _validate_gate_registry(registry: dict[str, GateDef]) -> dict[str, int]:
    """Validate all macro bodies, detect cycles, and compute primitive costs."""
    for gd in registry.values():
        allowed_params = set(gd.params)
        for stmt in gd.body:
            for expr in stmt.params:
                _validate_qasm_expr(expr, allowed_params)
            if stmt.name in registry:
                callee = registry[stmt.name]
                if len(stmt.params) != len(callee.params):
                    raise ValueError(
                        f"gate {gd.name!r} calls {stmt.name!r} with {len(stmt.params)} "
                        f"parameter(s), expected {len(callee.params)}"
                    )
                arity = len(callee.qubits)
            else:
                canonical, _ = _qasm_gate(stmt.name, [0.0] * len(stmt.params))
                arity = GATE_SPECS[canonical][0]
            if len(stmt.operands) != arity:
                raise ValueError(
                    f"gate {gd.name!r} calls {stmt.name!r} with {len(stmt.operands)} "
                    f"qubit(s), expected {arity}"
                )
            for operand in stmt.operands:
                if operand not in gd.qubit_pos:
                    raise ValueError(
                        f"gate {gd.name!r} body references unknown formal qubit {operand!r}"
                    )

    costs: dict[str, int] = {}
    state: dict[str, int] = {}
    for root in registry:
        if state.get(root) == 2:
            continue
        stack: list[tuple[str, int, float]] = [(root, 0, 0.0)]
        path: list[str] = []
        while stack:
            name, index, acc = stack[-1]
            if state.get(name, 0) != 1:
                state[name] = 1
                path.append(name)
            gd = registry[name]
            if index < len(gd.body):
                stmt = gd.body[index]
                stack[-1] = (name, index + 1, acc)
                if stmt.name in registry:
                    child_state = state.get(stmt.name, 0)
                    if child_state == 1:
                        start = path.index(stmt.name)
                        cycle = " -> ".join(path[start:] + [stmt.name])
                        raise ValueError(f"recursive OpenQASM gate definition: {cycle}")
                    if child_state == 2:
                        stack[-1] = (name, index + 1, acc + costs[stmt.name])
                    else:
                        if len(stack) >= _MAX_MACRO_DEPTH:
                            raise ValueError(
                                f"OpenQASM gate nesting exceeds {_MAX_MACRO_DEPTH}: {path + [stmt.name]}"
                            )
                        stack.append((stmt.name, 0, 0.0))
                else:
                    stack[-1] = (
                        name,
                        index + 1,
                        acc + _primitive_leaf_cost(stmt.name, len(stmt.params)),
                    )
            else:
                costs[name] = int(acc)
                state[name] = 2
                stack.pop()
                if not path or path[-1] != name:
                    raise RuntimeError("internal gate-registry traversal error")
                path.pop()
                if stack:
                    parent, pindex, pacc = stack[-1]
                    stack[-1] = (parent, pindex, pacc + costs[name])
    return costs


_CCX_DECOMP: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("H", (2,)), ("CX", (1, 2)), ("TDG", (2,)), ("CX", (0, 2)),
    ("T", (2,)), ("CX", (1, 2)), ("TDG", (2,)), ("CX", (0, 2)),
    ("T", (1,)), ("T", (2,)), ("H", (2,)), ("CX", (0, 1)),
    ("T", (0,)), ("TDG", (1,)), ("CX", (0, 1)),
)


def _emit_primitive(
    name: str, params: Sequence[float], qubits: Sequence[int]
) -> Iterable[Instruction]:
    """Emit only 1q/2q instructions from the existing primitive catalogue."""
    canonical, mapped = _qasm_gate(name, params)
    arity, _ = GATE_SPECS[canonical]
    qs = tuple(int(q) for q in qubits)
    if len(qs) != arity:
        raise ValueError(f"gate {name!r} expects {arity} qubit(s), got {len(qs)}")
    if canonical == "CCX":
        if len(set(qs)) != 3:
            raise ValueError("CCX requires 3 distinct qubits")
        for gate, idxs in _CCX_DECOMP:
            yield Instruction(
                "gate_1q" if len(idxs) == 1 else "gate_2q",
                gate,
                tuple(qs[i] for i in idxs),
            )
        return
    if canonical == "CSWAP":
        ctrl, q1, q2 = qs
        if len(set(qs)) != 3:
            raise ValueError("CSWAP requires 3 distinct qubits")
        yield Instruction("gate_2q", "CX", (q2, q1))
        for gate, idxs in _CCX_DECOMP:
            local = (ctrl, q1, q2)
            yield Instruction(
                "gate_1q" if len(idxs) == 1 else "gate_2q",
                gate,
                tuple(local[i] for i in idxs),
            )
        yield Instruction("gate_2q", "CX", (q2, q1))
        return
    if arity == 1:
        yield Instruction("gate_1q", canonical, qs, tuple(mapped))
    elif arity == 2:
        yield Instruction("gate_2q", canonical, qs, tuple(mapped))
    else:
        raise ValueError(f"gate {name!r} has unsupported primitive arity {arity}")


def _expand_custom(
    gd: GateDef,
    param_values: Sequence[float],
    qubits: Sequence[int],
    registry: dict[str, GateDef],
):
    if len(param_values) != len(gd.params):
        raise ValueError(
            f"gate {gd.name!r} expects {len(gd.params)} parameter(s), got {len(param_values)}"
        )
    if len(qubits) != len(gd.qubits):
        raise ValueError(f"gate {gd.name!r} expects {len(gd.qubits)} qubit(s), got {len(qubits)}")
    actual_qubits = tuple(int(q) for q in qubits)
    penv = (
        {name: float(value) for name, value in zip(gd.params, param_values)}
        if gd.params
        else None
    )
    for stmt in gd.body:
        actual = tuple(actual_qubits[gd.qubit_pos[operand]] for operand in stmt.operands)
        stmt_params = (
            tuple(_qasm_eval(expr, penv) for expr in stmt.params) if stmt.params else ()
        )
        callee = registry.get(stmt.name)
        if callee is not None:
            yield from _expand_custom(callee, stmt_params, actual, registry)
        else:
            yield from _emit_primitive(stmt.name, stmt_params, actual)


def _expand_invocation(inv: _TopInvocation, registry: dict[str, GateDef]):
    callee = registry.get(inv.name)
    if callee is not None:
        yield from _expand_custom(callee, inv.params, inv.qubits, registry)
    else:
        yield from _emit_primitive(inv.name, inv.params, inv.qubits)


def _is_qasm3(text: str) -> bool:
    """Only dispatch on the version directive, ignoring leading comments."""
    prefix = re.match(r"\ufeff?(?:\s+|//[^\r\n]*|/\*.*?\*/)*", text, re.S)
    return bool(re.compile(r"OPENQASM\s+3\b").match(text, prefix.end()))


def circuit_from_qasm(text: str, *, workspace_mib=None, fold_repeats=False):
    """Parse OpenQASM 2.x or static OpenQASM 3.0 into a lazy circuit.

    Custom ``gate`` definitions of arbitrary arity are stored once in a
    registry and expanded recursively/lazily into the existing primitive
    catalogue. Returns ``(circuit, n_qubits)``.
    """
    text = text.removeprefix("\ufeff")
    if _is_qasm3(text):
        from .qasm3 import parse_static
        return parse_static(text, workspace_mib=workspace_mib, fold_repeats=fold_repeats)
    registry, top = _scan_qasm_structure(text)
    macro_costs = _validate_gate_registry(registry)

    qregs: dict[str, tuple[int, int]] = {}
    cregs: dict[str, tuple[int, int]] = {}
    invocations: list[_TopInvocation] = []
    total_primitives = 0
    mid_measurement = False
    for name, params, qubits, location, cost, measured in _iter_qasm2_calls(
            top, registry, macro_costs, qregs, cregs):
        total_primitives += cost
        mid_measurement |= measured
        invocations.append(_TopInvocation(name, params, qubits, location))
    return _assemble(invocations, registry, total_primitives, qregs, cregs, mid_measurement, "2.0")


def gate_reader(text, macro_builder=None):
    """Prepare a restartable OpenQASM 2 source without saving call sites."""
    registry = {}
    if "{" in text:
        # Definitions may follow uses. Retain only the definitions, then
        # replay the statement stream with the validated registry.
        for _ in _iter_qasm_structure(text, registry):
            pass
    costs = _validate_gate_registry(registry)
    macro = macro_builder(registry) if registry and macro_builder else None
    return lambda: _read_gates(text, registry, costs, macro)


def reuse_gates(reader, limit):
    """Share a bounded, lazily parsed prefix between passes over one program."""
    source = iter(reader())
    cache = []

    def read():
        yield from cache
        while len(cache) < limit:
            gate = next(source, None)
            if gate is None:
                return
            cache.append(gate)
            yield gate
        # An unusually large expansion stays streamed. Reopen only the
        # uncached part when a second pass actually reaches it.
        from itertools import islice
        yield from islice(reader(), limit, None)

    return read


def iter_flat_gates(text):
    """Resolve a flat, comment-free OpenQASM 2 source one call at a time."""
    if "{" in text:
        raise ValueError("Flat source expected")
    yield from _read_gates(text, {}, {}, None)


def _read_gates(text, registry, costs, macro):
    top = _iter_qasm_structure(text, {})
    for name, params, wires, _, _, measured in _iter_qasm2_calls(top, registry, costs, {}, {}):
        if measured:
            raise ValueError("Wid Step requires terminal measurements")
        if len(set(wires)) != len(wires) or not all(math.isfinite(v) for v in params):
            raise ValueError(f"Invalid gate {name} on wires {wires}")
        if name in registry:
            if macro is not None and len(wires) <= 3:
                canonical, args = macro(name, tuple(params))
                yield canonical, wires, args
                continue
            for gate in _expand_custom(registry[name], params, wires, registry):
                if len(set(gate.qubits)) != len(gate.qubits) or not all(
                        math.isfinite(v) for v in gate.params or ()):
                    raise ValueError(f"Invalid gate {gate.name} on wires {gate.qubits}")
                yield gate.name, gate.qubits, tuple(gate.params or ())
        else:
            canonical, args = _qasm_gate(name, params)
            yield canonical, wires, tuple(args)


@lru_cache(maxsize=1024)
def _constant(expr):
    """Repeated parameter literals and expressions outside gate definitions."""
    return _qasm_eval(expr)


def _iter_qasm2_calls(top, registry, macro_costs, qregs, cregs):
    total_qubits = total_cbits = 0
    measured = False

    for stmt, offset, line in top:
        if _starts_keyword(stmt, "openqasm"):
            parts = stmt.split()
            if len(parts) < 2 or not parts[1].startswith("2."):
                raise ValueError(f"only OpenQASM 2.x is supported, got: {stmt!r}")
            continue
        if _starts_keyword(stmt, "include"):
            continue
        if _starts_keyword(stmt, "qreg"):
            m = re.fullmatch(r"qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", stmt)
            if m is None:
                raise ValueError(f"malformed qreg declaration: {stmt[:100]!r}")
            name, width = m.group(1), int(m.group(2))
            if width < 1:
                raise ValueError(f"qreg {name!r} must have positive width")
            if name in qregs:
                raise ValueError(f"duplicate qreg declaration {name!r}")
            qregs[name] = (total_qubits, width)
            total_qubits += width
            continue
        if _starts_keyword(stmt, "creg"):
            m = re.fullmatch(r"creg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", stmt)
            if m is None:
                raise ValueError(f"malformed creg declaration: {stmt[:100]!r}")
            name, width = m.group(1), int(m.group(2))
            if width < 1:
                raise ValueError(f"creg {name!r} must have positive width")
            if name in cregs:
                raise ValueError(f"duplicate creg declaration {name!r}")
            cregs[name] = (total_cbits, width)
            total_cbits += width
            continue
        if _starts_keyword(stmt, "if"):
            raise ValueError(f"unsupported dynamic QASM construct 'if': {stmt[:100]!r}")
        if _starts_keyword(stmt, "reset"):
            raise ValueError(f"unsupported QASM statement 'reset': {stmt[:100]!r}")
        if _starts_keyword(stmt, "opaque"):
            raise ValueError(f"unsupported QASM statement 'opaque': {stmt[:100]!r}")
        if _starts_keyword(stmt, "gate"):
            raise ValueError(f"internal error: unparsed gate definition at line {line}")
        if _starts_keyword(stmt, "measure"):
            _validate_measure(stmt, qregs, cregs)
            measured = True
            continue
        if _starts_keyword(stmt, "barrier"):
            rest = stmt[len("barrier") :].strip()
            if rest:
                _resolve_top_operands(
                    _split_operands(rest), qregs, f"barrier at line {line}"
                )
            continue

        name, param_exprs, operands = _parse_call_statement(stmt, f"line {line}")
        params = tuple(_constant(expr) if len(expr) <= 128 else _qasm_eval(expr) for expr in param_exprs)
        qubit_sets = _resolve_top_operands(operands, qregs, f"gate call at line {line}")
        for qubits in qubit_sets:
            if name in registry:
                gd = registry[name]
                if len(params) != len(gd.params):
                    raise ValueError(
                        f"gate {name!r} expects {len(gd.params)} parameter(s), got {len(params)}"
                    )
                if len(qubits) != len(gd.qubits):
                    raise ValueError(
                        f"gate {name!r} expects {len(gd.qubits)} qubit(s), got {len(qubits)}"
                    )
                unit_cost = macro_costs[name]
            else:
                canonical, _ = _qasm_gate(name, params)
                arity = GATE_SPECS[canonical][0]
                if len(qubits) != arity:
                    raise ValueError(
                        f"gate {name!r} expects {arity} qubit(s), got {len(qubits)}"
                    )
                unit_cost = _primitive_leaf_cost(name, len(params))
            yield name, params, qubits, (line, offset), unit_cost, measured

    if total_qubits < 1:
        raise ValueError("no qreg found in QASM input")


def _assemble(invocations, registry, total_primitives, qregs, cregs, mid_measurement, version):
    total_qubits = sum(size for _, size in qregs.values())
    instructions = _LazyInstructions(invocations, registry, total_primitives)
    return _Circuit(total_qubits, instructions, total_primitives, mid_measurement), total_qubits
