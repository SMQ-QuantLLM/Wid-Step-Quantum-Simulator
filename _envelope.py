"""Shared integer framing for Wid requests and completed records."""

from operator import index
from struct import pack
from zlib import crc32


def wrap(tag: bytes, data: bytes) -> int:
    return int.from_bytes(tag + pack(">I", crc32(data)) + data, "big")


def unwrap(register: int, tag: bytes) -> memoryview:
    register = index(register)
    if register <= 0:
        raise ValueError("Expected a positive Wid register")
    raw = register.to_bytes((register.bit_length() + 7) // 8, "big")
    data = memoryview(raw)[8:]
    if raw[:4] != tag or not data or crc32(data) != int.from_bytes(raw[4:8], "big"):
        raise ValueError("Wrong Wid register type or corrupted data")
    return data
