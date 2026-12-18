"""Program a Wid register with an ordinary Python function."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from operator import index
from struct import Struct
from typing import Any

from ._envelope import unwrap, wrap
from .clock import advance


_REQUEST = b"WID\x11"
_RECORD = b"WID\x12"
_HEADER = Struct(">QB")  # Clock length in bytes, shortcut flag


def _encode(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    # In particular, reject tuples or integer keys that would silently change
    # type when the register is read back.
    if json.loads(data) != value:
        raise TypeError("Use JSON values with lists and string dictionary keys")
    return data


def _request(register):
    fields = json.loads(unwrap(register, _REQUEST).tobytes())
    if (not isinstance(fields, list) or len(fields) != 2 or
            not isinstance(fields[0], str) or not fields[0].strip()):
        raise ValueError("Invalid Wid request")
    return fields


class JumpUnavailable(Exception):
    """The program has no shortcut for this input."""


@dataclass(frozen=True)
class Record:
    """A completed integer and its decoded request, endpoint and answer."""

    register: int
    request: int
    address: int
    name: str
    payload: Any
    result: Any
    used_shortcut: bool


def read_record(register: int) -> Record:
    """Recover a complete result without loading or calling its oracle."""
    register = index(register)
    data = unwrap(register, _RECORD)
    if len(data) < _HEADER.size:
        raise ValueError("Truncated Wid record")
    size, shortcut = _HEADER.unpack_from(data)
    if not 0 < size < len(data) - _HEADER.size or shortcut > 1:
        raise ValueError("Invalid Wid record header")
    address = int.from_bytes(data[-size:], "big")
    source = advance(size * 8, address, 1)
    if (source.bit_length() + 7) // 8 != size:
        raise ValueError("Invalid Wid clock width")
    name, payload = _request(source)
    result = json.loads(data[_HEADER.size:-size].tobytes())
    return Record(register, source, address, name, payload, result, bool(shortcut))


@dataclass(frozen=True)
class Wid:
    """Bind a versioned name to an oracle and an optional direct evaluator.

    Both functions receive a decoded copy of the JSON payload. A shortcut
    can return NotImplemented to delegate that input to the regular oracle.
    """

    oracle: Callable[[Any], Any]
    name: str = field(kw_only=True)
    shortcut: Callable[[Any], Any] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Choose a nonempty name for this oracle")
        if not callable(self.oracle) or (self.shortcut is not None and not callable(self.shortcut)):
            raise TypeError("The oracle and any shortcut must be callable")

    def submit(self, payload: Any) -> Request:
        """Freeze an input at tick zero without running user code."""
        return Request(self, wrap(_REQUEST, _encode([self.name, payload])))

    def run(self, payload: Any, *, on_address=None, jump_only=False) -> Record:
        """Submit and evaluate in one call."""
        return self.submit(payload).run(on_address=on_address, jump_only=jump_only)


@dataclass(frozen=True)
class Request:
    """A program paired with a submitted integer. Seeking never runs it."""

    program: Wid
    register: int

    @property
    def width(self) -> int:
        return (self.register.bit_length() + 7) & ~7

    def at_tick(self, tick: int) -> int:
        """Return the absolute coordinate at any signed tick."""
        return advance(self.width, self.register, tick)

    def jump(self) -> int:
        return self.at_tick(-1)

    def run(self, *, on_address: Callable[[int], None] | None = None,
            jump_only: bool = False) -> Record:
        """Publish the address synchronously, then evaluate and seal the answer."""
        name, payload = _request(self.register)
        if name != self.program.name:
            raise ValueError("Request belongs to another oracle")
        address = self.jump()
        if on_address is not None:
            on_address(address)
        result = NotImplemented
        if self.program.shortcut is not None:
            result = self.program.shortcut(payload)
        shortcut = result is not NotImplemented
        if not shortcut:
            if jump_only:
                raise JumpUnavailable(f"No direct readout for {name!r} on this input")
            # A declining shortcut may have mutated its private copy.
            if self.program.shortcut is not None:
                _, payload = _request(self.register)
            result = self.program.oracle(payload)
        size = self.width // 8
        body = _HEADER.pack(size, shortcut) + _encode(result) + address.to_bytes(size, "big")
        return read_record(wrap(_RECORD, body))
