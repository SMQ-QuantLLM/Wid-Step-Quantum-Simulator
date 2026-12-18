"""Standalone Wid clocks and programmable oracles. See Wid.quantum for circuits."""

from .clock import address, advance, coordinates, orbit, wid_jump
from .positions import Positions
from .oracle import JumpUnavailable, Record, Request, Wid, read_record

__all__ = [
    "Wid", "Positions", "Request", "Record", "JumpUnavailable", "read_record",
    "address", "advance", "coordinates", "orbit", "wid_jump", "jump", "rank_y", "vault",
]


def jump(circuit, **options):
    """Return circuit amplitudes, loading the optional quantum engine on demand."""
    from .quantum import jump as circuit_jump

    return circuit_jump(circuit, **options)


def rank_y(circuit, **options):
    """Rank y by magnitude with the work register fixed to one."""
    from .quantum import rank_y as circuit_rank_y

    return circuit_rank_y(circuit, **options)


def vault(circuit, **options):
    """Advance a circuit to its final Wid step or open a saved result."""
    from .quantum import vault as circuit_vault

    return circuit_vault(circuit, **options)
