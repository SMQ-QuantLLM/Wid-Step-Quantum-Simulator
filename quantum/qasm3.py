"""Compile static OpenQASM 3.0 into the engine's existing gate stream."""

from __future__ import annotations

import math
import operator
import os
import re
import sys
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache

try:
    from openqasm3 import ast as ast3
    from openqasm3.parser import QASM3ParsingError, parse
except ImportError as exc:
    raise ValueError("OpenQASM 3 requires openqasm3[parser]. Install the qasm3 extra for Wid.") from exc

from .gates import GATE_SPECS
from .qasm import (BodyStmt, GateDef, QASMExpansionError, _TopInvocation, _assemble, _primitive_leaf_cost,
                   _qasm_gate, _validate_gate_registry)


_CONSTANTS = {"pi": math.pi, "π": math.pi, "tau": math.tau, "τ": math.tau,
              "euler": math.e, "ℇ": math.e}
_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
           "**": operator.pow, "%": operator.mod, "<<": operator.lshift, ">>": operator.rshift,
           "&": operator.and_, "|": operator.or_, "^": operator.xor}
_FUNCTIONS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "sqrt": math.sqrt,
              "ln": math.log, "exp": math.exp, "arcsin": math.asin, "arccos": math.acos,
              "arctan": math.atan, "ceil": math.ceil, "floor": math.floor}
_INVERSE = {"s": "sdg", "t": "tdg", "sx": "sxdg"}
_INVERSE.update({v: k for k, v in _INVERSE.items()})
_CONTROL = {"x": "cx", "y": "cy", "z": "cz", "h": "ch", "p": "cp", "rx": "crx",
            "ry": "cry", "rz": "crz", "cx": "ccx", "swap": "cswap", "gphase": "p", "u": "cu"}


def _error(node, message):
    raise ValueError(f"OpenQASM 3 line {node.span.start_line}: {message}")


def _integer(value):
    if type(value) is not int:
        raise ValueError(f"expected an integer, got {value!r}")
    return value


def _negative(x):
    return f"-({x})" if isinstance(x, str) else -x


def _inverse(name, args):
    if name in _INVERSE:
        return _INVERSE[name], args
    if name in {"id", "x", "y", "z", "h", "cx", "cy", "cz", "ch", "swap", "ccx", "cswap"}:
        return name, args
    if name in {"p", "rx", "ry", "rz", "cp", "crx", "cry", "crz", "rxx", "ryy", "rzz", "gphase"}:
        return name, (_negative(args[0]),)
    if name in ("u", "cu"):
        return name, tuple(_negative(args[i]) for i in ((0, 2, 1) if name == "u" else (0, 2, 1, 3)))
    raise ValueError(f"unsupported inverse of {name!r}")


# Estimate the list slot, invocation, source location and a single wire tuple.
_CALL_BYTES = (sys.getsizeof([None]) - sys.getsizeof([]) +
               sys.getsizeof(_TopInvocation("x", (), (0,), (1, 0))) +
               sys.getsizeof((1, 0)) + sys.getsizeof((0,)))


_PERIOD = {"x": 2, "y": 2, "z": 2, "h": 2, "s": 4, "sdg": 4, "t": 8, "tdg": 8}


def _repeat_count(indices):
    """Nonempty ranges can have more than sys.maxsize iterations."""
    return (1 + (indices[-1] - indices[0]) // indices.step
            if isinstance(indices, range) else len(indices))


def _fixed_repeats(loop, indices, custom):
    """Reduce a fixed single-qubit operation only when its full matrix repeats."""
    if len(loop.block) != 1 or not indices:
        return None
    gate = loop.block[0]
    if (not isinstance(gate, ast3.QuantumGate) or gate.duration is not None
            or gate.modifiers or gate.arguments or len(gate.qubits) != 1
            or gate.name.name in custom or gate.name.name not in _PERIOD):
        return None
    wire = gate.qubits[0]
    if not isinstance(wire, ast3.Identifier):
        if (not isinstance(wire, ast3.IndexedIdentifier) or len(wire.indices) != 1
                or not isinstance(wire.indices[0], list) or len(wire.indices[0]) != 1
                or not isinstance(wire.indices[0][0], ast3.IntegerLiteral)):
            return None
    # Keep a full period for an identity so the compiler still validates the
    # operands and the ordering of measurements.
    return 1 + (_repeat_count(indices) - 1) % _PERIOD[gate.name.name]


class _Compiler:
    def __init__(self, workspace_mib=None, *, streaming=False):
        self.streaming = streaming
        self.workspace_mib = (int(os.environ.get("SMQ_TENSOR_MB", "5120"))
                              if workspace_mib is None else workspace_mib)
        self.call_limit = (self.workspace_mib << 20) // _CALL_BYTES
        self.qregs, self.cregs = {}, {}
        self.wires, self.bits = {}, {}
        self.constants = dict(_CONSTANTS)
        self.registry = {}
        self.calls = []
        self.measurements = []
        self.n = self.c = 0

    def check_calls(self, node, additional):
        needed = len(self.calls) + additional
        if needed > self.call_limit:
            # Lengths of nested ranges can exceed Python's decimal conversion limit.
            count = f"{needed:,}" if needed.bit_length() < 128 else f"2^{needed.bit_length() - 1}"
            raise QASMExpansionError(
                f"OpenQASM 3 line {node.span.start_line}: gate expansion requires at least "
                f"{count} calls. The {self.workspace_mib:,} MiB workspace fits an estimated "
                f"{self.call_limit:,}.")

    def check_program(self, nodes, fold_repeats):
        """Check combined static loop sizes before emitting any part of the gate list."""
        total = 0
        compact = []
        custom = {node.name.name for node in nodes if isinstance(node, ast3.QuantumGateDefinition)}
        for node in nodes:
            if isinstance(node, (ast3.QubitDeclaration, ast3.ConstantDeclaration, ast3.AliasStatement)):
                self.statements((node,), self.constants)
            elif isinstance(node, ast3.ForInLoop):
                indices = self.indices(node.set_declaration, self.constants)
                repeats = _fixed_repeats(node, indices, custom) if fold_repeats else None
                if repeats is not None:
                    total += repeats
                    self.check_calls(node, total)
                    compact.extend([node.block[0]] * repeats)
                    continue
                total += self.loop_calls(node, indices, self.constants)
                self.check_calls(node, total)
            elif isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)):
                if not any(mod.modifier.name == "pow" for mod in node.modifiers):
                    total += 1
                    self.check_calls(node, total)
            if fold_repeats:
                compact.append(node)
        return compact if fold_repeats else nodes

    def loop_calls(self, loop, indices, env):
        """Count guaranteed gate calls without iterating over a static range."""
        try:
            count = len(indices)
        except OverflowError:
            count = sys.maxsize
        if not count:
            return 0
        # A nested bound may depend on this loop's index. Defer that check
        # until the bound is known, including when the index shadows a constant.
        if loop.identifier.name in env:
            env = env.copy()
            del env[loop.identifier.name]
        calls = 0
        for item in loop.block:
            if isinstance(item, (ast3.QuantumGate, ast3.QuantumPhase)):
                if not any(mod.modifier.name == "pow" for mod in item.modifiers):
                    calls += 1
            elif isinstance(item, ast3.ForInLoop):
                try:
                    inner = self.indices(item.set_declaration, env)
                except (ValueError, ArithmeticError):
                    continue
                calls += self.loop_calls(item, inner, env)
        return count * calls

    def value(self, expr, env):
        # Resolve only the expression nodes allowed in a static circuit. Gate
        # formal parameters remain symbolic for the lazy macro expander.
        if isinstance(expr, (ast3.IntegerLiteral, ast3.FloatLiteral)):
            return expr.value
        if isinstance(expr, ast3.Identifier):
            if expr.name not in env:
                _error(expr, f"unknown or runtime value {expr.name!r}")
            return env[expr.name]
        if isinstance(expr, ast3.SizeOf) and expr.index is None:
            return len(self.resolve(expr.target, self.wires, env))
        if isinstance(expr, ast3.UnaryExpression) and expr.op.name == "-":
            return _negative(self.value(expr.expression, env))
        if isinstance(expr, ast3.BinaryExpression) and expr.op.name in _BINARY:
            left, right = self.value(expr.lhs, env), self.value(expr.rhs, env)
            op = expr.op.name
            if isinstance(left, str) or isinstance(right, str):
                if op not in ("+", "-", "*", "/", "**"):
                    _error(expr, "unsupported operator in a gate parameter")
                return f"({left}){op}({right})"
            if op == "/" and type(left) is type(right) is int:
                return (abs(left) // abs(right)) * (-1 if (left < 0) != (right < 0) else 1)
            return _BINARY[op](left, right)
        if isinstance(expr, ast3.FunctionCall) and expr.name.name in _FUNCTIONS and len(expr.arguments) == 1:
            name = expr.name.name
            arg = self.value(expr.arguments[0], env)
            return f"{name}({arg})" if isinstance(arg, str) else _FUNCTIONS[name](arg)
        _error(expr, f"unsupported static expression {type(expr).__name__}")

    def indices(self, expr, env, width=None):
        if isinstance(expr, ast3.DiscreteSet):
            return tuple(_integer(self.value(i, env)) for i in expr.values)
        if not isinstance(expr, ast3.RangeDefinition):
            _error(expr, "expected a static range or index set")
        step = 1 if expr.step is None else _integer(self.value(expr.step, env))
        if not step:
            _error(expr, "zero range step")
        if width is None and (expr.start is None or expr.end is None):
            _error(expr, "for loops need finite bounds")
        first = (0 if step > 0 else width-1) if expr.start is None else _integer(self.value(expr.start, env))
        last = (width-1 if step > 0 else 0) if expr.end is None else _integer(self.value(expr.end, env))
        return range(first, last + (1 if step > 0 else -1), step)

    def resolve(self, ref, registers, env):
        if isinstance(ref, ast3.Concatenation):
            return tuple(self.resolve(ref.lhs, registers, env)) + tuple(self.resolve(ref.rhs, registers, env))
        if isinstance(ref, ast3.Identifier):
            if ref.name not in registers:
                _error(ref, f"unknown register {ref.name!r}")
            return registers[ref.name]
        if isinstance(ref, ast3.IndexedIdentifier) and len(ref.indices) == 1:
            base, index = ref.name, ref.indices[0]
        elif isinstance(ref, ast3.IndexExpression):
            base, index = ref.collection, ref.index
        else:
            _error(ref, "expected a register or a one-dimensional index")
        wires = self.resolve(base, registers, env)
        if isinstance(index, list):
            if len(index) != 1:
                _error(ref, "expected one register index")
            index = index[0]
        if isinstance(index, (ast3.RangeDefinition, ast3.DiscreteSet)):
            ids = self.indices(index, env, len(wires))
        else:
            ids = (_integer(self.value(index, env)),)
        if not ids or any(i < 0 or i >= len(wires) for i in ids):
            _error(ref, "empty slice or register index out of range")
        return tuple(wires[i] for i in ids)

    def declare(self, name, node):
        if name in self.constants or name in self.wires or name in self.bits or name in self.registry:
            _error(node, f"duplicate declaration {name!r}")

    def measure(self, source, target, env):
        wires = self.resolve(source, self.wires, env)
        bits = self.resolve(target, self.bits, env) if target is not None else None
        if bits is not None and len(wires) != len(bits):
            _error(source, "mismatched measurement widths")
        if self.streaming:
            # Wid only needs to enforce terminal measurement ordering.
            self.measurements[:] = [True]
        else:
            self.measurements.extend(zip(wires, bits if bits is not None else [None] * len(wires)))

    def gates(self, node, env, formal=None):
        if isinstance(node, ast3.QuantumPhase):
            name, args = "gphase", (self.value(node.argument, env),)
        elif isinstance(node, ast3.QuantumGate) and node.duration is None:
            name = node.name.name
            args = tuple(self.value(a, env) for a in node.arguments)
        else:
            _error(node, "expected an untimed gate call")
        if name in self.registry:
            definition = self.registry[name]
            arity = definition.arity
            if node.modifiers or len(args) != len(definition.params):
                _error(node, f"invalid arguments or unsupported modifier for gate {name!r}")
        elif name == "gphase":
            arity = 0
        elif name == "cu":
            if len(args) != 4:
                _error(node, "cu expects four angles")
            arity = 2
        else:
            name = {"phase": "p", "cphase": "cp", "U": "u", "CX": "cx"}.get(name, name)
            canonical, _ = _qasm_gate(name, [0.] * len(args))
            arity = GATE_SPECS[canonical][0]

        repeats = 1
        controls = []
        for mod in node.modifiers:
            kind = mod.modifier.name
            arg = 1 if mod.argument is None else _integer(self.value(mod.argument, env))
            if kind in ("ctrl", "negctrl"):
                if arg < 1 or arg > len(node.qubits):
                    _error(mod, "invalid control count")
                controls.extend([kind == "negctrl"] * arg)
            elif kind == "inv":
                repeats *= -1
            elif kind == "pow":
                repeats *= arg
            else:
                _error(mod, f"unsupported modifier {kind!r}")
        if repeats < 0:
            name, args = _inverse(name, args)
        if len(node.qubits) != arity + len(controls):
            _error(node, f"gate {name!r} expects {arity + len(controls)} operands")
        for _ in controls:
            if name in ("s", "sdg", "t", "tdg"):
                args = ({"s": math.pi/2, "sdg": -math.pi/2, "t": math.pi/4, "tdg": -math.pi/4}[name],)
                name = "p"
            if name not in _CONTROL:
                _error(node, f"unsupported controlled gate {name!r}")
            if name == "u":
                args += (0.,)
            name = _CONTROL[name]

        if formal is None:
            columns = [self.resolve(q, self.wires, env) for q in node.qubits]
        else:
            if any(not isinstance(q, ast3.Identifier) or q.name not in formal for q in node.qubits):
                _error(node, "gate body must use its formal qubits")
            columns = [(q.name,) for q in node.qubits]
        count = max(map(len, columns), default=1)
        if any(len(col) not in (1, count) for col in columns):
            _error(node, "mismatched register widths")
        if formal is None and not self.streaming:
            self.check_calls(node, count * abs(repeats))
        if self.streaming and formal is None and abs(repeats) > 1:
            if name in _PERIOD and name not in self.registry:
                repeats = abs(repeats) % _PERIOD[name]
            elif name == "gphase":
                args = (args[0] * abs(repeats),)
                repeats = 1
            elif name != "cu":
                from .wid_precision import wide
                gate, values = _qasm_gate(name, args)
                ctx = wide.clone()
                with ctx.extraprec(abs(repeats).bit_length()):
                    power = _gate_matrix(ctx, gate, values) ** abs(repeats)
                name = "_UNITARY"
                args = tuple(complex(z) for row in power.tolist() for z in row)
                repeats = 1
        for row in range(count):
            qs = tuple(col[0 if len(col) == 1 else row] for col in columns)
            if len(set(qs)) != len(qs):
                _error(node, "repeated qubit in gate")
            if not repeats:
                continue
            negative = [q for q, flip in zip(qs, controls) if flip]
            for q in negative:
                yield "x", (), (q,)
            for _ in range(abs(repeats)):
                if name == "cu" and name not in self.registry:
                    # U = P(phi) RY(theta) P(lambda). Its controlled global
                    # phase becomes a relative phase on the control wire.
                    theta, phi, lam, gamma = args
                    if gamma:
                        yield "p", (gamma,), (qs[0],)
                    yield "cp", (lam,), qs
                    yield "cry", (theta,), qs
                    yield "cp", (phi,), qs
                elif name == "gphase":
                    # X P(a) X P(a) = exp(ia) I on any existing wire.
                    wire = formal[0] if formal else 0
                    for g in ("p", "x", "p", "x"):
                        yield g, args if g == "p" else (), (wire,)
                else:
                    yield name, args, qs
            for q in reversed(negative):
                yield "x", (), (q,)

    def define_gate(self, node):
        name = node.name.name
        self.declare(name, node)
        params = tuple(x.name for x in node.arguments)
        wires = tuple(x.name for x in node.qubits)
        if len(set(params + wires)) != len(params + wires):
            _error(node, "duplicate gate parameter")
        env = dict(self.constants)
        env.update({k: k for k in params})
        body = []
        for item in node.body:
            if isinstance(item, ast3.QuantumBarrier):
                continue
            for g, args, ids in self.gates(item, env, wires):
                body.append(BodyStmt(g, tuple(map(str, args)), ids))
        self.registry[name] = GateDef(name, params, wires, tuple(body),
                                      (node.span.start_line, node.span.start_column),
                                      {q: i for i, q in enumerate(wires)},
                                      {p: i for i, p in enumerate(params)})

    def statements(self, block, env, *, local=False):
        for node in block:
            if isinstance(node, ast3.Include) and not local:
                if node.filename not in ("stdgates.inc", "qelib1.inc"):
                    _error(node, f"unsupported include {node.filename!r}")
            elif isinstance(node, ast3.QubitDeclaration) and not local:
                name = node.qubit.name
                self.declare(name, node)
                size = 1 if node.size is None else _integer(self.value(node.size, env))
                if size <= 0:
                    _error(node, "expected a positive qubit width")
                self.qregs[name] = self.n, size
                self.wires[name] = range(self.n, self.n + size)
                self.n += size
            elif isinstance(node, (ast3.ClassicalDeclaration, ast3.IODeclaration)) and not local:
                if not isinstance(node.type, ast3.BitType) or (
                        isinstance(node, ast3.IODeclaration) and node.io_identifier.name != "output"):
                    _error(node, "only bit declarations and bit outputs are supported")
                name = node.identifier.name
                self.declare(name, node)
                size = 1 if node.type.size is None else _integer(self.value(node.type.size, env))
                if size <= 0:
                    _error(node, "expected a positive bit width")
                self.cregs[name] = self.c, size
                self.bits[name] = range(self.c, self.c + size)
                self.c += size
                init = getattr(node, "init_expression", None)
                if isinstance(init, ast3.QuantumMeasurement):
                    self.measure(init.qubit, node.identifier, env)
                elif init is not None:
                    _error(node, "unsupported classical bit initializer")
            elif isinstance(node, ast3.ConstantDeclaration) and not local:
                name = node.identifier.name
                self.declare(name, node)
                if not isinstance(node.type, (ast3.IntType, ast3.UintType, ast3.FloatType, ast3.AngleType)):
                    _error(node, "expected a numeric constant")
                value = self.value(node.init_expression, env)
                if isinstance(node.type, (ast3.IntType, ast3.UintType)):
                    value = _integer(value)
                    if isinstance(node.type, ast3.UintType) and value < 0:
                        _error(node, "negative unsigned constant")
                else:
                    value = float(value)
                env[name] = value
            elif isinstance(node, ast3.AliasStatement) and not local:
                self.declare(node.target.name, node)
                self.wires[node.target.name] = self.resolve(node.value, self.wires, env)
            elif isinstance(node, ast3.QuantumGateDefinition) and not local:
                self.define_gate(node)
            elif isinstance(node, ast3.ForInLoop):
                indices = self.indices(node.set_declaration, env)
                self.check_calls(node, self.loop_calls(node, indices, env))
                for i in indices:
                    self.statements(node.block, {**env, node.identifier.name: i}, local=True)
            elif isinstance(node, ast3.QuantumBarrier):
                for ref in node.qubits:
                    self.resolve(ref, self.wires, env)
            elif isinstance(node, ast3.QuantumMeasurementStatement):
                self.measure(node.measure.qubit, node.target, env)
            elif isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)):
                if self.measurements:
                    _error(node, "only terminal measurements are supported")
                for g, args, qs in self.gates(node, env):
                    if len(self.calls) >= self.call_limit:
                        self.check_calls(node, 1)
                    if not all(math.isfinite(a) for a in args):
                        _error(node, "non-finite gate parameter")
                    self.calls.append(_TopInvocation(g, tuple(map(float, args)), qs,
                                                     (node.span.start_line, node.span.start_column)))
            else:
                _error(node, f"unsupported {type(node).__name__} in a static circuit")


@lru_cache(maxsize=1)
def _compile(text):
    """Share only source syntax. Never keep expanded gate lists in the cache."""
    try:
        program = parse(text)
    except QASM3ParsingError as exc:
        # Some ANTLR errors have no message, but retain the offending token.
        errors = getattr(exc.__cause__, "args", ())
        token = getattr(errors[0], "offendingToken", None) if errors else None
        if token is not None:
            detail = f"line {token.line}, column {token.column + 1} near {token.text!r}"
            if token.text == "OPENQASM":
                detail += ". Found a second program header. Run one program at a time."
        else:
            detail = str(exc)
        raise ValueError(f"Invalid OpenQASM 3 syntax {detail}".rstrip()) from exc
    if program.version not in ("3", "3.0"):
        raise ValueError(f"Unsupported OpenQASM version {program.version}")
    return program.statements


def _prepare(text, *, declarations_only=False, workspace_mib=None, fold_repeats=False):
    nodes = _compile(text)
    if declarations_only:
        nodes = (node for node in nodes if isinstance(node, (
            ast3.QubitDeclaration, ast3.ConstantDeclaration, ast3.AliasStatement)))
    compiler = _Compiler(workspace_mib)
    try:
        if not declarations_only and any(isinstance(node, ast3.ForInLoop) for node in nodes):
            # Use a separate declaration scope. Bounds that depend on an outer
            # index and broadcasts are still checked during emission.
            nodes = _Compiler(workspace_mib).check_program(nodes, fold_repeats)
        compiler.statements(nodes, compiler.constants)
    except ArithmeticError as exc:
        raise ValueError(f"Invalid arithmetic in OpenQASM 3 expression ({exc})") from exc
    if not compiler.n:
        raise ValueError("No qubits declared in OpenQASM 3 program")
    return compiler


def declared_qubits(text):
    """Resolve register widths without expanding gates or entering loops."""
    width = _literal_width(text)
    return width if width is not None else _prepare(text, declarations_only=True).n


def _wire_matrix(ctx, name, args):
    """Build a single-wire matrix at the precision needed for repeated powers."""
    from .gates import gate_1q

    if name == "H":
        return ctx.matrix([[1, 1], [1, -1]]) / ctx.sqrt(2)
    if name in ("T", "TDG"):
        z = ctx.mpc(1, 1 if name == "T" else -1) / ctx.sqrt(2)
        return ctx.diag([1, z])
    if name == "P":
        return ctx.diag([1, ctx.expj(args[0])])
    if name in ("RX", "RY", "RZ", "U"):
        angle = ctx.mpf(args[0]) / 2
        if name == "RZ":
            return ctx.diag([ctx.expj(-angle), ctx.expj(angle)])
        c, s = ctx.cos(angle), ctx.sin(angle)
        if name == "RX":
            return ctx.matrix([[c, -1j*s], [-1j*s, c]])
        if name == "RY":
            return ctx.matrix([[c, -s], [s, c]])
        a, b = ctx.expj(args[1]), ctx.expj(args[2])
        return ctx.matrix([[c, -b*s], [a*s, a*b*c]])
    # The remaining fixed matrices have exactly representable binary entries.
    return ctx.matrix(gate_1q(name, tuple(args)).reshape(2, 2).tolist())


def _gate_matrix(ctx, name, args):
    """Use the same precision for controls and their target rotations."""
    arity = GATE_SPECS[name][0]
    if arity == 1:
        return _wire_matrix(ctx, name, args)
    result = ctx.eye(1 << arity)
    if name in ("CCX", "CSWAP", "SWAP", "ISWAP"):
        i, j = {"CCX": (6, 7), "CSWAP": (5, 6)}.get(name, (1, 2))
        result[i, i] = result[j, j] = 0
        result[i, j] = result[j, i] = 1j if name == "ISWAP" else 1
    elif name in ("RXX", "RYY", "RZZ"):
        # exp(-i theta P (x) P / 2), in operand order.
        half = ctx.mpf(args[0]) / 2
        result *= ctx.cos(half)
        scale = -1j * ctx.sin(half)
        for i in range(4):
            j = i if name == "RZZ" else 3 - i
            negative = ((name == "RYY" and i in (0, 3)) or
                        (name == "RZZ" and i in (1, 2)))
            result[i, j] += -scale if negative else scale
    elif name in ("CX", "CY", "CZ", "CH", "CP", "CRX", "CRY", "CRZ"):
        result[2:, 2:] = _wire_matrix(ctx, name[1:], args)
    else:
        raise ValueError(f"Unsupported loop gate {name}")
    return result


def _uses_index(node, name):
    """Check expressions and nested subscript lists, respecting shadowing."""
    if isinstance(node, ast3.Identifier):
        return node.name == name
    if isinstance(node, ast3.QuantumGate):
        return any(_uses_index(x, name) for x in (node.arguments, node.modifiers, node.qubits))
    if isinstance(node, ast3.ForInLoop):
        return (_uses_index(node.set_declaration, name) or
                (node.identifier.name != name and _uses_index(node.block, name)))
    if isinstance(node, ast3.QASMNode):
        return any(_uses_index(value, name) for value in vars(node).values())
    if isinstance(node, (list, tuple)):
        return any(_uses_index(value, name) for value in node)
    return False


def _xor_period(compiler, loop, env):
    """Bound a fixed triangular XOR network's period, including its phases.

    With a constant bit for X, a one-directional CNOT network has the
    binary matrix I+N with N strictly triangular. In characteristic two
    (I+N)**(2**k) = I + N**(2**k). Once the bits return, only a diagonal
    matrix remains. Its entries are roots of unity, including global phase.
    """
    if compiler.measurements or _uses_index(loop.block, loop.identifier.name):
        return None

    def supported(items):
        for node in items:
            if isinstance(node, ast3.ForInLoop):
                if not supported(node.block):
                    return False
            elif (not isinstance(node, ast3.QuantumGate) or node.modifiers or node.arguments
                    or node.name.name in compiler.registry or node.name.name.lower() in compiler.registry
                    or node.name.name not in
                    ("x", "y", "cx", "CX", "cy", "cz", "z", "s", "sdg", "t", "tdg")):
                return False
        return True

    if not supported(loop.block) or compiler.loop_calls(loop, range(1), env) > compiler.call_limit:
        return None
    direction = links = 0
    flip = False
    phase = 1
    # Resolve aliases, inner indices and broadcasts before testing direction.
    # Only gate calls and loops are allowed, so this scan cannot change the scope.
    for name, wires, _ in _walk_gates(compiler, loop.block, env, local=True):
        if name in ("CX", "CY"):
            order = 1 if wires[0] < wires[1] else -1
            if direction and direction != order:
                return None
            direction = order
            links += 1
        elif name in ("X", "Y"):
            flip = True
        if name in ("Y", "CY"):
            phase = max(phase, 4)
        elif name not in ("X", "CX"):
            phase = max(phase, 2 if name == "CZ" else _PERIOD[name.lower()])
    # A dependency path has at most one edge per CNOT and one extra
    # edge from the constant bit. No matrix or state vector is needed.
    depth = min(links, compiler.n - 1) + flip
    return phase << depth.bit_length()


def _walk_gates(compiler, items, env, local=False, macro=None, *, periods=None):
    """Stream resolved calls and validate declarations and terminal readout."""
    for node in items:
        if isinstance(node, ast3.ForInLoop):
            indices = compiler.indices(node.set_declaration, env)
            count = _fixed_repeats(node, indices, compiler.registry)
            if count is not None:
                if count == _PERIOD[node.block[0].name.name]:
                    # Validate the operand once, then drop the exact identity.
                    for _ in _walk_gates(compiler, node.block, env, True, macro):
                        pass
                    continue
                indices = indices[:count]
            elif indices and not compiler.measurements and _repeat_count(indices) > 1:
                period = (periods.get(id(node)) if periods is not None
                          else _xor_period(compiler, node, env))
                if period:
                    indices = indices[:_repeat_count(indices) % period]
            for i in indices:
                yield from _walk_gates(compiler, node.block, {**env, node.identifier.name: i}, True, macro)
        elif isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)):
            if compiler.measurements:
                _error(node, "only terminal measurements are supported")
            for g, params, wires in compiler.gates(node, env):
                if g == "_UNITARY":
                    yield g, wires, params
                    continue
                if g in compiler.registry:
                    if len(wires) <= 3:
                        name, args = macro(g, tuple(params))
                        yield name, wires, args
                    else:
                        from .qasm import _expand_custom
                        for op in _expand_custom(compiler.registry[g], params, wires, compiler.registry):
                            yield op.name, op.qubits, tuple(op.params or ())
                    continue
                name, args = _qasm_gate(g, params)
                if not all(math.isfinite(a) for a in args):
                    _error(node, "non-finite gate parameter")
                yield name, wires, tuple(args)
        else:
            compiler.statements((node,), env, local=local)


_SEPARATOR = re.compile(r'"[^"\n]*"|[;{}]')
_REGISTER = re.compile(r"qubit\b\s*(?:\[\s*([0-9]+)\s*\])?\s*([A-Za-z_]\w*)\s*;")
_NUMBER = r"-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_OPERAND = r"[A-Za-z_]\w*\s*\[\s*[0-9]+\s*\]"
_CALL = re.compile(rf"([A-Za-z_]\w*)(?:\s*\(\s*({_NUMBER}(?:\s*,\s*{_NUMBER})*)\s*\)\s*|\s+)"
                   rf"({_OPERAND}(?:\s*,\s*{_OPERAND})*)\s*;")
_HEADER = re.compile(r"OPENQASM\s+3(?:\.0)?\s*;")
_INCLUDE = re.compile(r'include\s+"(?:stdgates|qelib1)\.inc"\s*;')


@lru_cache(maxsize=1)
def _literal_width(text):
    """Read literal declarations without parsing the body of a flat program."""
    from .qasm import _strip_qasm_comments

    if "{" in text or "@" in text:
        return None
    source = _strip_qasm_comments(text) if "/" in text else text
    statements = _statements(source)
    if not _HEADER.fullmatch(next(statements, "")):
        return None
    registers = {}
    for statement in statements:
        if _INCLUDE.fullmatch(statement):
            continue
        declaration = _REGISTER.fullmatch(statement)
        if not declaration:
            break
        width, name = declaration.groups()
        if name in registers or not int(width or 1):
            return None
        registers[name] = int(width or 1)
    # Late declarations and expression-based widths need the scoped reader.
    if registers and source.count("qubit") == len(registers):
        return sum(registers.values())
    return None


def _statements(text):
    """Yield top-level instructions, keeping blocks and quoted strings intact."""
    start = depth = 0
    block = False
    for match in _SEPARATOR.finditer(text):
        token = match[0]
        if token == "{":
            depth += 1
            continue
        elif token == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("Unexpected closing brace in OpenQASM 3")
            if not block:  # A discrete index set can end inside a statement.
                continue
        elif token != ";":
            continue
        if depth:
            block = True
        else:
            yield text[start:match.end()].strip()
            start = match.end()
            block = False
    if depth:
        raise ValueError("Unclosed block in OpenQASM 3")
    tail = text[start:].strip()
    if tail:
        yield tail


def vault_gates(text, workspace_mib):
    """Decode instructions at the Vault endpoint without a program syntax tree."""
    from .qasm import _strip_qasm_comments
    from .wid_leaders import macro_reader

    compiler = _Compiler(workspace_mib, streaming=True)
    macro = macro_reader(compiler.registry)

    def read():
        source = _strip_qasm_comments(text) if "/" in text else text
        statements = _statements(source)
        if not _HEADER.fullmatch(next(statements, "")):
            raise ValueError("Expected an OpenQASM 3 header")
        calls = {}
        for statement in statements:
            gate = calls.get(statement)
            if gate is not None:
                yield gate
                continue
            if _INCLUDE.fullmatch(statement):
                continue
            declaration = _REGISTER.fullmatch(statement)
            if declaration:
                width, name = declaration.groups()
                size = int(width or 1)
                if not size or any(name in scope for scope in (
                        compiler.wires, compiler.bits, compiler.constants, compiler.registry)):
                    raise ValueError(f"Invalid qubit declaration {statement}")
                compiler.qregs[name] = compiler.n, size
                compiler.wires[name] = range(compiler.n, compiler.n + size)
                compiler.n += size
                continue

            call = _CALL.fullmatch(statement)
            if call and call[1] not in compiler.registry and call[1] not in ("cu", "gphase", "measure", "barrier"):
                if compiler.measurements:
                    raise ValueError("Only terminal measurements are supported")
                name, args = _qasm_gate(call[1], call[2].split(",") if call[2] else ())
                wires = []
                for operand in call[3].split(","):
                    reg, position = operand.strip()[:-1].split("[")
                    register = compiler.wires.get(reg.strip())
                    index = int(position)
                    if register is None or index >= len(register):
                        raise ValueError(f"Invalid qubit operand {operand}")
                    wires.append(register[index])
                if (len(wires) != GATE_SPECS[name][0] or len(set(wires)) != len(wires)
                        or not all(map(math.isfinite, args))):
                    raise ValueError(f"Invalid gate {statement}")
                gate = calls[statement] = name, tuple(wires), tuple(args)
                yield gate
                continue

            # Declarations, blocks, modifiers and expressions use the same
            # scope and emission rules as manual steps. Never restart the source.
            calls.clear()
            try:
                nodes = parse("OPENQASM 3.0;\n" + statement).statements
            except QASM3ParsingError as exc:
                raise ValueError(f"Invalid OpenQASM 3 statement {statement[:80]!r}") from exc
            yield from _walk_gates(compiler, nodes, compiler.constants, macro=macro)
        if not compiler.n:
            raise ValueError("No qubits declared in OpenQASM 3 program")

    return compiler, read()


def wid_gates(text, workspace_mib):
    """Walk the static syntax tree without storing a resolved invocation list."""
    from .wid_leaders import macro_reader

    compiler = _Compiler(workspace_mib, streaming=True)
    yield from _walk_gates(compiler, _compile(text), compiler.constants,
                           macro=macro_reader(compiler.registry))


def needs_gate_stream(text, workspace_mib):
    """Check source-level repetition before asking the list compiler for storage."""
    nodes = _compile(text)
    if any(isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)) and
           any(m.modifier.name == "pow" for m in node.modifiers) for node in nodes):
        return True
    if any(isinstance(node, (ast3.ForInLoop, ast3.QuantumGateDefinition)) for node in nodes):
        return True
    # One register broadcast can represent many calls.
    limit = _Compiler(workspace_mib).call_limit
    return len(nodes) > limit or (any(
        isinstance(node, ast3.QuantumGate) and
        any(isinstance(q, (ast3.Identifier, ast3.Concatenation)) for q in node.qubits)
        for node in nodes) and declared_qubits(text) * len(nodes) > limit)


def oversized_program(text, workspace_mib):
    """Is the legacy list too large? Never build it just to find out."""
    compiler = _Compiler(workspace_mib)
    try:
        compiler.check_program(_compile(text), False)
    except QASMExpansionError:
        return True
    # Dependent bounds and broadcasts are known only at the call site.
    for i, _ in enumerate(wid_gates(text, workspace_mib)):
        if i >= compiler.call_limit:
            return True
    return False


def indexed_reader(text, workspace_mib, *, chain_only=False):
    """Prove loop periods once for all ranking passes over the same syntax."""
    if not chain_only and _literal_width(text) is not None:
        return lambda: vault_gates(text, workspace_mib)[1]
    nodes = _compile(text)
    scope = _Compiler(workspace_mib, streaming=True)
    periods = {}

    def periodic(node, top_level):
        if chain_only:
            return False
        if _fixed_repeats(node, range(1), ()) is not None:
            return True
        if not top_level:
            return False  # An outer index could change the wire order.
        indices = scope.indices(node.set_declaration, scope.constants)
        if not indices:
            return True
        period = _xor_period(scope, node, scope.constants)
        if period is None or _repeat_count(indices) < period:
            return False
        periods[id(node)] = period
        return True

    def supported(items):
        for node in items:
            if items is nodes and isinstance(node, (
                    ast3.QubitDeclaration, ast3.ConstantDeclaration, ast3.AliasStatement)):
                scope.statements((node,), scope.constants)
            elif isinstance(node, ast3.ForInLoop):
                # Only stream a fixed body if we can bound its repetitions.
                # Otherwise leave it to the operator-power evaluator.
                if (not _uses_index(node.block, node.identifier.name)
                        and not periodic(node, items is nodes)):
                    return False
                if not supported(node.block):
                    return False
            elif isinstance(node, ast3.QuantumGateDefinition):
                return False
            elif isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)):
                if any(m.modifier.name == "pow" for m in node.modifiers):
                    return False
                if chain_only and len(node.qubits) > 1 and node.name.name.lower() not in (
                        "cz", "cp", "cu1", "cphase", "rzz"):
                    return False
        return True

    def read():
        compiler = _Compiler(workspace_mib, streaming=True)
        return _walk_gates(compiler, nodes, compiler.constants, periods=periods)

    return read if supported(nodes) else None


def indexed_gates(text, workspace_mib, *, chain_only=False):
    """Walk indexed calls without retaining the resolved gate sequence."""
    read = indexed_reader(text, workspace_mib, chain_only=chain_only)
    return read() if read is not None else None


def iter_chain_gates(text, workspace_mib):
    yield from indexed_gates(text, workspace_mib, chain_only=True) or ()


def _rotation_sum(ctx, compiler, expr, env, variable, indices):
    """Sum the binary angles with one integer accumulator and no angle list."""
    scope = env.copy()
    total, denominator = 0, 1
    for i in indices:
        scope[variable] = i
        p, q = float(compiler.value(expr, scope)).as_integer_ratio()
        # Every binary64 denominator is a power of two.
        if q > denominator:
            total *= q // denominator
            denominator = q
        total += p * (denominator // q)
    return ctx.mpf(total) / denominator


class _WideOperator(ValueError):
    """The evolving vector may fit even when a square loop matrix cannot."""


def _indexed_permutation(compiler, loop, indices, env, emit):
    """Validate pure relabelling of one wire. Emit only one body, using
    None for that wire. Reject any other dependence on the loop index.
    """
    variable = loop.identifier.name
    selected = None
    fixed = set()

    def visit(items, scope):
        nonlocal selected
        for node in items:
            if isinstance(node, ast3.ForInLoop):
                if node.identifier.name == variable or _uses_index(node.set_declaration, variable):
                    return False
                for i in compiler.indices(node.set_declaration, scope):
                    if not visit(node.block, {**scope, node.identifier.name: i}):
                        return False
                continue
            if (not isinstance(node, ast3.QuantumGate) or node.modifiers or
                    node.name.name not in ("x", "cx", "CX", "ccx", "cswap")):
                return False
            indexed = []
            for ref in node.qubits:
                if not _uses_index(ref, variable):
                    indexed.append(False)
                    continue
                # Only a literal register[index] can be replaced by the same
                # symbolic input throughout the loop. Reject computed indices.
                if (not isinstance(ref, ast3.IndexedIdentifier) or len(ref.indices) != 1
                        or not isinstance(ref.indices[0], list) or len(ref.indices[0]) != 1
                        or not isinstance(ref.indices[0][0], ast3.Identifier)
                        or ref.indices[0][0].name != variable):
                    return False
                if selected is not None and selected != ref.name.name:
                    return False
                selected = ref.name.name
                indexed.append(True)
            for gate, _, wires in compiler.gates(node, scope):
                keys = tuple(None if use_index else q for use_index, q in zip(indexed, wires))
                fixed.update(q for q in keys if q is not None)
                if not emit(gate, keys):
                    return False
        return True

    if not visit(loop.block, {**env, variable: indices[0]}) or selected is None:
        return None
    # Every iteration must be a pure relabelling of the proved instance.
    # Check the full index set, including aliases of fixed operands.
    register = compiler.wires[selected]
    if not all(0 <= i < len(register) and register[i] not in fixed for i in indices):
        return None
    return register


def _reversible_identity(compiler, loop, indices, env, fixed_bit):
    """Check the truth table for both inputs of the selected wire."""
    initial = {None: 0b10}
    values = initial.copy()

    def update(gate, keys):
        if gate == "cswap":
            return False
        for q in keys:
            if q not in values:
                bit = fixed_bit(q)
                if bit is None:
                    return False
                initial[q] = values[q] = 0b11 if bit else 0
        flip = 0b11
        for control in keys[:-1]:
            flip &= values[control]
        values[keys[-1]] ^= flip
        return True

    return (_indexed_permutation(compiler, loop, indices, env, update) is not None
            and values == initial)


def _constructive_readout(compiler, nodes, controls):
    """Prove that selecting zero on every control erases all relative phases."""
    from fractions import Fraction

    done, pending = set(), {}
    for name, wires, args in _walk_gates(compiler, nodes, compiler.constants):
        if not controls.issuperset(wires):
            return False
        q = wires[0]
        if name == "SWAP" and not done and not pending:
            continue  # Permuting inputs preserves their Hamming weight.
        if name == "H" and q not in done and q not in pending:
            done.add(q)
        elif name == "P":
            if q not in done:
                angle = pending.get(q, 0) + Fraction(args[0])
                if angle:
                    pending[q] = angle
                else:
                    pending.pop(q, None)
        elif name in ("CZ", "CP") and done.intersection(wires):
            continue
        elif name == "CX" and q in done and wires[1] not in done:
            # This control has already had its last H. Its output is fixed
            # at zero for the proposed peak, so it cannot flip the target.
            continue
        else:
            return False
    return done == controls


def _weight_peak(n, width, ones, program, limit):
    """Accumulate binomial multiplicities for equal work words, exactly."""
    import numpy as np

    # The last two slots represent the selected bit and constant one.
    # Simulate disabled and enabled together as the low and high bit.
    state = bytearray(n + 2)
    for q in ones:
        state[q] = 1
    duplicate = bytes.maketrans(b'\x00\x01', b'\x00\x03')
    low = bytes.maketrans(bytes(range(4)), bytes((0, 1, 0, 1)))
    high = bytes.maketrans(bytes(range(4)), bytes((0, 0, 1, 1)))
    mass = {}
    choose = 1
    for k in range(width + 1):
        word = np.packbits(np.frombuffer(state, dtype=np.uint8, count=n)).tobytes()
        mass[word] = mass.get(word, 0) + choose
        if k == width:
            break
        pair = state.translate(duplicate)
        pair[-2], pair[-1] = 2, 3
        for swap, a, b, c in program:
            if swap:
                flip = pair[a] & (pair[b] ^ pair[c])
                pair[b] ^= flip
                pair[c] ^= flip
            else:
                pair[c] ^= pair[a] & pair[b]
        pair[-2] = pair[-1] = 0
        if pair.translate(low) != state:
            return None  # Even an inactive stage can change later work bits.
        state = pair.translate(high)
        choose = choose * (width - k) // (k + 1)

    # Every path contributes at most 2^-width to any one full output.
    # The validated zero readout aligns all paths for each work word.
    maximum = max(mass.values())
    words = [w for w, count in mass.items() if count == maximum][:limit]
    from .wid_precision import wide
    amp = wide.mpc(wide.ldexp(wide.mpf(maximum), -width))
    return n, b"".join(words), [amp] * len(words), width


def _fourier_order(compiler, nodes, controls):
    """Recognize a complete inverse Fourier readout, including decomposed CP.

    Return input and output wires in order of increasing binary significance.
    A missing rotation, a different sign or an extra gate invalidates the FFT.
    """
    calls = iter(_walk_gates(compiler, nodes, compiler.constants))
    source = {q: q for q in controls}
    output = []
    call = next(calls, None)
    while call and call[0] == "SWAP":
        a, b = call[1]
        if a not in controls or b not in controls:
            return None
        source[a], source[b] = source[b], source[a]
        call = next(calls, None)
    for i in range(len(controls)):
        target = None
        for j, previous in enumerate(output):
            angle = -math.ldexp(math.pi, j - i)
            if call == ("P", (previous,), (angle/2,)):
                phase = next(calls, None)
                if not phase or phase[0] != "P" or phase[2] != (angle/2,):
                    return None
                q, = phase[1]
                cx = ("CX", (previous, q), ())
                if (next(calls, None) != cx or next(calls, None) != ("P", (q,), (-angle/2,))
                        or next(calls, None) != cx):
                    return None
            elif (call and call[0] == "CP" and call[2] == (angle,) and previous in call[1]):
                a, b = call[1]
                q = b if a == previous else a
            else:
                return None
            if target is not None and target != q:
                return None
            target = q
            call = next(calls, None)
        if not call or call[0] != "H":
            return None
        q, = call[1]
        if q not in controls or q in output or (target is not None and target != q):
            return None
        output.append(q)
        call = next(calls, None)
    if call is not None:
        return None
    return [source[q] for q in reversed(output)], output


@dataclass(frozen=True)
class WorkOverlap:
    """One specified product-state overlap, separate from a bitstring ranking."""
    ket: str
    value: object


def _work_overlap(compiler, tail, controls, angles):
    """Compute <0...0,+...+|psi> only when exactly the controls are measured."""
    from .wid_precision import uniform_scale, wide

    if not _constructive_readout(compiler, tail, controls):
        return None
    measured = [q for q, _ in compiler.measurements]
    if len(measured) != len(controls) or set(measured) != controls:
        return None

    # Each reversible work update is a permutation. Every column has the
    # same overlap with the normalized uniform superposition on those wires.
    value = uniform_scale(compiler.n - len(controls))
    for angle in angles.values():
        value *= (1 + wide.expj(angle)) / 2
    ket = "".join("0" if q in controls else "+" for q in range(compiler.n))
    return WorkOverlap(ket, wide.mpc(value))


def symmetric_peaks(text, workspace_mib, limit, *, allow_overlap=False):
    """Rank peaks for equally prepared controls of one repeated permutation.

    The permutation must be identical across stages. A local phase on the
    selected control may vary if the bounded Fourier evaluator can handle it.
    """
    nodes = _compile(text)

    def names(items):
        for node in items:
            if isinstance(node, ast3.ForInLoop):
                yield from names(node.block)
            elif isinstance(node, ast3.QuantumGate):
                yield node.name.name if not node.modifiers else None
            elif isinstance(node, (ast3.QuantumGateDefinition, ast3.QuantumPhase)):
                yield None

    if None in names(nodes):
        return None
    candidates = []
    for i, node in enumerate(nodes):
        if isinstance(node, ast3.ForInLoop):
            body = set(names(node.block))
            if (body <= {"x", "cx", "CX", "ccx", "cswap", "p", "phase"}
                    and body.intersection(("cx", "CX", "ccx", "cswap"))):
                candidates.append(i)
    if len(candidates) != 1:
        return None
    pos, = candidates
    loop = nodes[pos]
    compiler = _Compiler(workspace_mib)
    controls, ones = set(), set()
    for gate, wires, _ in _walk_gates(compiler, nodes[:pos], compiler.constants):
        q = wires[0]
        if gate == "H" and q not in ones and q not in controls:
            controls.add(q)
        elif gate == "X" and q not in controls:
            ones.symmetric_difference_update((q,))
        else:
            return None
    width = len(controls)
    if not width or compiler.measurements:
        return None
    indices = compiler.indices(loop.set_declaration, compiler.constants)
    if len(indices) != width:
        return None
    budget = workspace_mib << 20
    program = []

    def collect(gate, keys):
        # The selected wire may only control a gate. No stage can write
        # a control or refer to another member of the prepared register.
        if (any(q in controls for q in keys) or None in keys[1:] or
                keys[-1] is None or (len(program) + 1) * 160 > budget):
            return False
        operands = tuple(-2 if q is None else q for q in keys)
        program.append((gate == "cswap", *(-1,) * (3 - len(keys)), *operands))
        return True

    # A phase on a read-only control commutes through the controlled gates.
    # Work-wire phases cannot be moved this way. Validate every operand below.
    phases = [op for op in loop.block if isinstance(op, ast3.QuantumGate)
              and op.name.name in ("p", "phase")]
    template = replace(loop, block=[op for op in loop.block if op not in phases]) if phases else loop
    register = _indexed_permutation(compiler, template, indices, compiler.constants, collect)
    if register is None or {register[i] for i in indices} != controls:
        return None
    if phases:
        from .wid_fourier import fourier_peaks

        angles = {}
        for i in indices:
            scope = {**compiler.constants, loop.identifier.name: i}
            values = []
            for gate, wires, args in _walk_gates(compiler, phases, scope, True):
                if gate != "P" or wires != (register[i],):
                    return None
                values.append(args[0])
            angles[register[i]] = math.fsum(values)
        # Leave small programs to the regular sampler. When neither vector
        # nor the expanded stage list fits the compact workspace, we can
        # still check an overlap. The tail walk consumes measurements.
        from .wid_jump import _ROW_BYTES
        remaining = min(budget - 160 * len(program), _ROW_BYTES)
        if (allow_overlap and 0 < remaining < width * len(program) * _CALL_BYTES
                and min(width, compiler.n - width) >= (remaining // 16).bit_length()):
            return _work_overlap(compiler, nodes[pos + 1:], controls, angles)
        order = _fourier_order(compiler, nodes[pos + 1:], controls)
        if order is None:
            return None
        return fourier_peaks(compiler.n, program, ones, angles, order, limit,
                             budget - 160 * len(program))
    if not _constructive_readout(compiler, nodes[pos + 1:], controls):
        return None
    per_word = 160 + (compiler.n + 7) // 8 + (width + 7) // 8
    if 160 * len(program) + (width + 1) * per_word > budget:
        return None
    return _weight_peak(compiler.n, width, ones, program, limit)


def local_loop_product(text, workspace_mib, *, preserve_range=False, independent=False,
                       dispatch=None):
    """Evaluate compact components from syntax without retaining gate invocations."""
    import numpy as np
    from .wid_jump import _WORKING_TERMS
    from .wid_precision import wide

    nodes = _compile(text)
    compiler = _Compiler(workspace_mib, streaming=True)
    ctx = wide.clone()
    # Account for high-precision cells and temporary copies. Check before
    # joining components, especially before forming a square loop operator.
    capacity = min(_WORKING_TERMS, (workspace_mib << 20) // 1024)

    def block(nodes, env, local=False, into=None):
        # Columns represent all inputs inside a loop and just |0...0> at
        # the top level. Unconnected groups never share a dense array.
        product, owners = ({}, {}) if into is None else into

        def apply(wires, op):
            groups = tuple(dict.fromkeys(owners[q] for q in wires if q in owners))
            fresh = tuple(q for q in wires if q not in owners)
            order = tuple(q for group in groups for q in group) + fresh
            if independent and len(order) > 1:
                raise ValueError("Loop couples multiple wires")
            if len(order) * (2 if local else 1) >= capacity.bit_length():
                if local:
                    raise _WideOperator
                raise ValueError("Connected component exceeds the compact loop workspace")
            if not groups:
                result = op if local else op[:, :1].copy()
            else:
                prior = product.pop(groups[0])
                for group in groups[1:]:
                    prior = np.kron(prior, product.pop(group))
                if fresh:
                    dim = 1 << len(fresh)
                    prior = np.kron(prior, np.eye(dim, dim if local else 1, dtype=object))
                # Move only the affected output axes. Input columns keep the
                # same basis order even for reversed or nonadjacent controls.
                axes = tuple(order.index(q) for q in wires)
                leading = tuple(range(len(wires)))
                tensor = prior.reshape((2,) * len(order) + (prior.shape[1],))
                front = np.moveaxis(tensor, axes, leading)
                updated = op @ front.reshape(len(op), -1)
                result = np.moveaxis(updated.reshape(front.shape), leading, axes).reshape(prior.shape)
            product[order] = result
            for q in order:
                owners[q] = order

        # Cancel adjacent inverse pairs before their wires are joined. Retain
        # only a bounded suffix. Older calls can always be applied in order.
        reversible = deque()
        phases = {}

        def flush_phase(q):
            angle = phases.pop(q, None)
            if angle:
                matrix = _wire_matrix(ctx, "P", [angle])
                apply((q,), np.asarray(matrix.tolist(), dtype=object))

        def fixed_bit(q):
            owner = owners.get(q)
            if owner is None:
                return 0
            if len(owner) == 1:
                if not product[owner][1, 0]:
                    return 0
                if not product[owner][0, 0]:
                    return 1
            return None

        def execute(name, args, wires):
            # These simplifications refer to the actual input state. An
            # operator being built for a loop must accept every input column.
            if not local and name.startswith("C"):
                controls = wires[:2] if name == "CCX" else wires[:1]
                if any(fixed_bit(q) == 0 for q in controls):
                    return
            if name == "P":
                q, = wires
                phases[q] = phases.get(q, ctx.zero) + ctx.mpf(args[0])
                return
            for q in wires:
                flush_phase(q)
            if not local and name == "SWAP":
                a, b = wires
                rename = {a: b, b: a}
                groups = {owners[q] for q in wires if q in owners}
                moved = [(tuple(rename.get(q, q) for q in group), product.pop(group))
                         for group in groups]
                owners.pop(a, None)
                owners.pop(b, None)
                for group, state in moved:
                    product[group] = state
                    for q in group:
                        owners[q] = group
                return
            apply(wires, np.asarray(_gate_matrix(ctx, name, args).tolist(), dtype=object))

        def flush():
            while reversible:
                execute(*reversible.popleft())
            for q in tuple(phases):
                flush_phase(q)

        for node in nodes:
            if not isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)):
                flush()
            if isinstance(node, ast3.ForInLoop):
                indices = compiler.indices(node.set_declaration, env)
                if not indices:
                    continue
                variable = node.identifier.name
                if _uses_index(node.block, variable):
                    if (not local and not compiler.measurements
                            and any(isinstance(item, ast3.ForInLoop) for item in node.block)
                            and _reversible_identity(compiler, node, indices, env, fixed_bit)):
                        continue
                    # A rotation about a fixed generator adds its angles. Only
                    # fuse a single operand tuple, never overlapping broadcasts.
                    gate = node.block[0] if len(node.block) == 1 else None
                    if (isinstance(gate, ast3.QuantumGate) and not gate.modifiers
                            and not compiler.measurements and not _uses_index(gate.qubits, variable)
                            and gate.name.name in ("rx", "ry", "rz", "p", "cp", "crx", "cry",
                                                   "crz", "rxx", "ryy", "rzz")
                            and all(len(compiler.resolve(q, compiler.wires, env)) == 1
                                    for q in gate.qubits)):
                        g, params, wires = next(compiler.gates(gate, {**env, variable: indices[0]}))
                        name, _ = _qasm_gate(g, params)
                        angle = _rotation_sum(ctx, compiler, gate.arguments[0], env, variable, indices)
                        apply(wires, np.asarray(_gate_matrix(ctx, name, [angle]).tolist(), dtype=object))
                        continue
                    # Apply changing operations immediately in iteration order.
                    # The same state persists across iterations, including when
                    # computing the operator of an enclosing fixed loop.
                    for i in indices:
                        if block(node.block, {**env, variable: i}, local, (product, owners)) is None:
                            return None
                    continue
                count = _repeat_count(indices)
                if _fixed_repeats(node, indices, ()) is not None:
                    # Validate even an identity block below, but use the exact
                    # period so roundoff cannot create a spurious amplitude.
                    count %= _PERIOD[node.block[0].name.name]
                inner = env.copy()
                inner.pop(variable, None)
                with ctx.extraprec(count.bit_length()):
                    try:
                        body = block(node.block, inner, True)
                    except _WideOperator:
                        if local:
                            raise
                        # A wider connected loop can still stream through the
                        # current vector, without a stored matrix or gate list.
                        period = _xor_period(compiler, node, inner)
                        remaining = count
                        while remaining:
                            before = len(owners), len(product)
                            batch = min(remaining, period or remaining)
                            for _ in range(batch):
                                if block(node.block, inner, False, (product, owners)) is None:
                                    return None
                            remaining -= batch
                            # These gates can add or join groups, never split
                            # them. Keep the seeded draw order by skipping full
                            # cycles only once the grouping is stable.
                            if period and before == (len(owners), len(product)):
                                remaining %= period
                        continue
                    if body is None:
                        return None
                    operators = body.items() if dispatch is None else dispatch(body.items())
                    for wires, matrix in operators:
                        power = ctx.matrix(matrix.tolist()) ** count
                        apply(wires, np.asarray(power.tolist(), dtype=object))
            elif isinstance(node, (ast3.QuantumGate, ast3.QuantumPhase)):
                if compiler.measurements or any(m.modifier.name == "pow" for m in node.modifiers):
                    return None
                calls = compiler.gates(node, env)
                for gate, params, wires in (calls if dispatch is None else dispatch(calls)):
                    name, args = _qasm_gate(gate, params)
                    if not all(math.isfinite(a) for a in args):
                        return None
                    if name in ("CX", "CY", "CZ", "CH", "CCX", "SWAP", "CSWAP"):
                        call = name, args, wires
                        if reversible and reversible[-1] == call:
                            reversible.pop()
                        else:
                            if len(reversible) >= min(compiler.n, capacity):
                                execute(*reversible.popleft())
                            reversible.append(call)
                    else:
                        while reversible:
                            execute(*reversible.popleft())
                        execute(name, args, wires)
            elif isinstance(node, ast3.QuantumBarrier) or (
                    not local and isinstance(node, ast3.QuantumMeasurementStatement)) or (
                    not local and into is None and isinstance(node, (
                    ast3.Include, ast3.ConstantDeclaration, ast3.AliasStatement, ast3.QubitDeclaration,
                    ast3.ClassicalDeclaration, ast3.IODeclaration))):
                compiler.statements((node,), env, local=local)
            else:
                return None
        flush()
        return product

    try:
        states = block(nodes, compiler.constants)
    except QASMExpansionError:
        raise
    except (ArithmeticError, ValueError):
        # Keep the original compiler's diagnostics and wider circuit methods.
        return None
    if states is None or not compiler.n:
        return None
    groups = {}
    for wires, state in states.items():
        ordered = tuple(sorted(wires))
        axes = tuple(wires.index(q) for q in ordered)
        vector = state.reshape((2,) * len(wires)).transpose(axes).ravel()
        # A requested coefficient can be too small for a binary64 component.
        # Keep the original values until the lookup has selected the rows.
        groups[ordered] = vector if preserve_range else tuple(map(complex, vector))
    return compiler.n, groups


def parse_static(text, *, workspace_mib=None, fold_repeats=False):
    compiler = _prepare(text, workspace_mib=workspace_mib, fold_repeats=fold_repeats)
    registry = compiler.registry
    costs = _validate_gate_registry(registry)
    total = sum(costs[op.name] if op.name in costs else _primitive_leaf_cost(op.name, len(op.params))
                for op in compiler.calls)
    qc, n = _assemble(compiler.calls, registry, total, compiler.qregs, compiler.cregs, False, "3.0")
    qc.qasm_measurements = tuple(compiler.measurements)
    return qc, n
