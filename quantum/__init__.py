"""The standalone Wid Jump circuit engine, with q[0] first in every word."""

from operator import index

from .phase import phase_oracle
from .wid_integer import CircuitClock, IntegerState, VaultState
from .wid_network import NetworkState
from .wid_slots import FromSlot, SlotSnapshot, read_slots
from .wid_jump import WID_LEADERS, WidJumpUnavailable, WidWorkspaceExceeded
from .wid_step import y_width
from .wid_register import (
    WidOracle, WidResult, WidSnapshot, encode_run, execute_run, iter_amplitudes,
    iter_shots, jump, jump_record, read_integer, read_position, read_run, read_top, select_amplitudes,
)

__all__ = [
    "CircuitClock", "FromSlot", "IntegerState", "NetworkState", "SlotSnapshot", "VaultState", "WID_LEADERS",
    "WidJumpUnavailable", "WidWorkspaceExceeded", "WidOracle", "WidResult", "WidSnapshot",
    "encode_run", "execute_run", "iter_amplitudes",
    "iter_shots", "jump", "jump_record", "phase_oracle", "rank_y", "read_integer", "read_position", "read_run",
    "read_slots", "read_top", "run", "select_amplitudes",
]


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
        progress=None, on_update=None, on_position=None) -> WidResult:
    """Evaluate a circuit. Jump returns an amplitude-only result even in shot mode."""
    request = encode_run(qasm, shots, seed, top, top_only=top_only or jump_only, bitstrings=bitstrings)
    _, result = read_position(request, jump_only=jump_only, allow_estimates=allow_estimates,
                              on_address=on_address, on_preview=on_preview, progress=progress,
                              on_update=on_update, on_position=on_position)
    if result is None:
        raise WidJumpUnavailable("No direct readout available for this circuit")
    return result
