"""Standalone Wid clocks and programmable oracles. See Wid.quantum for circuits."""

from .clock import address, advance, coordinates, orbit, wid_jump
from .positions import Positions
from .oracle import JumpUnavailable, Record, Request, Wid, read_record

__all__ = [
    "Wid", "Positions", "Request", "Record", "JumpUnavailable", "read_record",
    "address", "advance", "coordinates", "orbit", "wid_jump", "jump",
]


def jump(circuit, **options):
    """Return circuit amplitudes, loading the optional quantum engine on demand."""
    from .quantum import jump as circuit_jump

    return circuit_jump(circuit, **options)
