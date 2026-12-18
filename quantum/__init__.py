"""The standalone Wid Jump circuit engine, with q[0] first in every word."""

from operator import index

from .phase import phase_oracle
from .wid_clock import ClockUnitary
from .wid_integer import CircuitClock, IntegerState, VaultState
from .wid_network import NetworkState
from .wid_slots import FromSlot, SlotSnapshot, read_slots
from .wid_jump import WID_LEADERS, WidJumpUnavailable, WidWorkspaceExceeded
from .wid_step import y_width
from .wid_readout import read_vault
from .wid_register import (
    WidOracle, WidResult, WidSnapshot, encode_run, execute_run, iter_amplitudes,
    iter_shots, jump, jump_record, read_integer, read_position, read_run, read_top, select_amplitudes,
)

__all__ = [
    "CircuitClock", "ClockUnitary", "FromSlot", "IntegerState", "NetworkState", "SlotSnapshot", "VaultState", "WID_LEADERS",
    "WidJumpUnavailable", "WidWorkspaceExceeded", "WidOracle", "WidResult", "WidSnapshot",
    "encode_run", "execute_run", "iter_amplitudes",
    "iter_shots", "jump", "jump_record", "phase_oracle", "rank_y", "read_integer", "read_position", "read_run",
    "read_slots", "read_top", "read_vault", "run", "select_amplitudes", "vault",
]


def vault(circuit, *, top=None, bitstrings=None, y_bits=None, workspace_mib=None,
          progress=None, on_address=None, rank_only=False, on_stream=None, oracle=None):
    """Take a circuit, request integer or live clock to its final Wid step.

    rank_only requests probability leaders across all outputs of a circuit.
    For saved results it orders the stored rows. on_stream receives storage,
    rank, stage, done, total, work. An oracle callable supplies the rows
    for a fresh amplitude request without opening a circuit clock.
    """
    from .wid_register import _START, _request, _tag

    if isinstance(circuit, CircuitClock):
        if oracle is not None:
            raise ValueError("Supply the original circuit or request integer for a custom oracle.")
        if any(opt is not None for opt in (top, bitstrings, y_bits, workspace_mib)):
            raise ValueError("Set output and workspace options when opening the clock.")
        return circuit.vault(progress=progress, on_address=on_address,
                             rank_only=rank_only, on_stream=on_stream)
    if isinstance(circuit, str):
        circuit = encode_run(circuit, top=WID_LEADERS if top is None else top,
                             top_only=True, bitstrings=bitstrings)
    elif _tag(index(circuit)) != _START:
        return read_vault(circuit, limit=top, words=bitstrings, y_bits=y_bits, rank_only=rank_only)
    elif top is not None or bitstrings is not None:
        text, _, _, count, _, words = _request(circuit, with_words=True)
        circuit = encode_run(text, top=count if top is None else top, top_only=True,
                             bitstrings=words if bitstrings is None else bitstrings)
    if oracle is not None:
        if y_bits is not None or (rank_only and _request(circuit, with_words=True)[-1] is not None):
            raise ValueError("Choose either top states or explicit words for an amplitude oracle.")
        record = jump_record(circuit, workspace_mib=workspace_mib, oracle=oracle, on_address=on_address)
        return read_vault(record)
    clock = WidOracle.submit(circuit).circuit_clock(workspace_mib=workspace_mib, y_bits=y_bits)
    return clock.vault(progress=progress, on_address=on_address,
                       rank_only=rank_only, on_stream=on_stream)


def rank_y(circuit, *, y_bits="auto", top=WID_LEADERS, workspace_mib=None):
    """Return {numeric y: joint amplitude} for x=1 and zero scratch, strongest first.

    Accept OpenQASM, a full branching step, or a saved y ranking. The first
    y_bits wires encode y with q[0] least significant. Auto uses the stored
    width when available, otherwise the 4b+2 layout with 2b y wires.
    """
    limit = min(index(top), WID_LEADERS)
    if limit < 1 or y_bits is None:
        raise ValueError("Specify a positive top and a y width or 'auto'.")
    if isinstance(circuit, str):
        job = WidOracle.submit(encode_run(circuit, top=limit, top_only=True))
        state = job.circuit_clock(workspace_mib=workspace_mib, y_bits=y_bits).vault()
    elif isinstance(circuit, (IntegerState, VaultState)):
        state = circuit
    else:
        state = read_integer(circuit)
    if not isinstance(state, (IntegerState, VaultState)):
        raise ValueError("Use the circuit, a full branching step or a saved y ranking.")
    width = state.y_bits if y_bits == "auto" and state.y_bits else y_width(state.qubits, y_bits)
    if isinstance(state, VaultState):
        if state.y_bits != width:
            raise ValueError("This record lacks the requested y ranking. Use the circuit or a full step.")
        rows = state.iter_amplitudes(limit=limit)
    else:
        rows = state.iter_amplitudes(limit=limit, y_bits=width)
    return {int(word[:width][::-1], 2): amp for word, amp in rows}


def run(qasm: str, *, shots: int = 1024, seed: int = 42, top: int = WID_LEADERS,
        top_only: bool = False, bitstrings=None, jump_only: bool = False,
        allow_estimates: bool = False, on_address=None, on_preview=None,
        progress=None, on_update=None, on_position=None, oracle=None) -> WidResult:
    """Evaluate a circuit. A custom amplitude oracle supplies a stream of candidate rows."""
    request = encode_run(qasm, shots, seed, top, top_only=top_only or jump_only or oracle is not None,
                         bitstrings=bitstrings)
    if oracle is not None:
        return read_run(jump_record(request, oracle=oracle, on_address=on_address,
                                    on_preview=on_preview, progress=progress,
                                    on_update=on_update, on_position=on_position))
    _, result = read_position(request, jump_only=jump_only, allow_estimates=allow_estimates,
                              on_address=on_address, on_preview=on_preview, progress=progress,
                              on_update=on_update, on_position=on_position)
    if result is None:
        raise WidJumpUnavailable("No direct readout available for this circuit")
    return result
