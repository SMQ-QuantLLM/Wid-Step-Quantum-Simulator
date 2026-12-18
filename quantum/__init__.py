"""The standalone Wid Jump circuit engine, with q[0] first in every word."""

from .phase import phase_oracle
from .wid_integer import CircuitClock, IntegerState, VaultState
from .wid_network import NetworkState
from .wid_slots import FromSlot, SlotSnapshot, read_slots
from .wid_jump import WID_LEADERS, WidJumpUnavailable, WidWorkspaceExceeded
from .wid_register import (
    WidOracle, WidResult, WidSnapshot, encode_run, execute_run, iter_amplitudes,
    iter_shots, jump, jump_record, read_integer, read_position, read_run, read_top, select_amplitudes,
)

__all__ = [
    "CircuitClock", "FromSlot", "IntegerState", "NetworkState", "SlotSnapshot", "VaultState", "WID_LEADERS",
    "WidJumpUnavailable", "WidWorkspaceExceeded", "WidOracle", "WidResult", "WidSnapshot",
    "encode_run", "execute_run", "iter_amplitudes",
    "iter_shots", "jump", "jump_record", "phase_oracle", "read_integer", "read_position", "read_run",
    "read_slots", "read_top", "run", "select_amplitudes",
]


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
