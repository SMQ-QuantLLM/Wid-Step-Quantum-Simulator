"""Extended-range Wid readout arithmetic and fixed-size binary coefficients."""

import struct

from mpmath import mp
import numpy as np


# A private context keeps Wid independent of the application's mpmath settings.
wide = mp.clone()
wide.prec = 256
# Leave room for a second factor and a Born square before binary64 underflows.
SCALE_BITS = 480
PROMOTE = 2.0 ** -SCALE_BITS
_COMPONENT = struct.Struct(">bi32s")  # sign, binary exponent, unsigned significand
WIDE_BYTES = 2 * _COMPONENT.size
WIDE_FLAG = 1 << 63  # high bit of the existing ranked-row count


def ratio(real, imag, denominator):
    """Convert Gaussian integers before division loses either component."""
    if any(x and abs(x).bit_length() + SCALE_BITS <= denominator.bit_length() for x in (real, imag)):
        return wide.mpc(int(real), int(imag)) / int(denominator)
    return complex(real / denominator, imag / denominator)


def amplitudes(values):
    """Keep software-precision results in an object vector only when needed."""
    values = np.asarray(values)
    if values.dtype == object:
        return np.array([wide.mpc(z) for z in values], dtype=object)
    return values.astype(complex, copy=False)


def uniform_scale(bits):
    """2^(-bits/2), with only one potentially irrational factor."""
    return wide.ldexp(wide.sqrt(.5) if bits % 2 else wide.one, -(bits // 2))


class Product:
    """Multiply row factors in bounded blocks, moving small scales out of NumPy."""

    def __init__(self, count, n=0):
        self.block = np.ones(count, complex)
        self.scale = None
        self.extended = n >= 2 * SCALE_BITS
        self.uniform_bits = 0

    def _save(self):
        if self.scale is None:
            self.scale = np.array([wide.mpc(z) for z in self.block], dtype=object)
        else:
            self.scale *= self.block
        self.block.fill(1)

    def multiply(self, factors, group=None):
        if self.extended and group is not None and group.uniform_h:
            self.uniform_bits += 1
            return
        factors = np.asarray(factors)
        if factors.dtype == object or np.any((factors != 0) & (np.abs(factors) < PROMOTE)):
            self._save()
            self.scale *= factors
        else:
            self.block *= factors
            if np.any((self.block != 0) & (np.abs(self.block) < PROMOTE)):
                self._save()

    def result(self):
        result = self.block if self.scale is None else self.scale * self.block
        if self.uniform_bits:
            result = result * uniform_scale(self.uniform_bits)
        return result


def _component(x):
    if not wide.isfinite(x):
        raise FloatingPointError("Non-finite Wid amplitude")
    if not x:
        return bytes(_COMPONENT.size)
    fraction, exponent = wide.frexp(abs(x))
    mantissa = int(wide.ldexp(fraction, 256))
    return _COMPONENT.pack(-1 if x < 0 else 1, exponent, mantissa.to_bytes(32, "big"))


def encode_coefficients(values):
    """Return the tagged row count and the exact bits of each working value."""
    values = np.asarray(values)
    if values.dtype != object:
        return len(values), values.astype(">c16", copy=False).tobytes()
    payload = b"".join(_component(part) for z in values for part in (z.real, z.imag))
    return len(values) | WIDE_FLAG, payload


def coefficient_layout(field):
    if field & WIDE_FLAG:
        return field ^ WIDE_FLAG, WIDE_BYTES
    return field, 16


def decode_coefficients(data, count, limit):
    if len(data) == count * 16:
        return np.frombuffer(data, ">c16", count=limit).tolist()
    if len(data) != count * WIDE_BYTES:
        raise ValueError("Invalid Wid coefficient length")

    def parts():
        for sign, exponent, raw in _COMPONENT.iter_unpack(data[:limit * WIDE_BYTES]):
            sig = int.from_bytes(raw, "big")
            if sign == 0 and exponent == sig == 0:
                yield wide.zero
            elif sign in (-1, 1) and sig.bit_length() == 256:
                yield wide.ldexp(wide.mpf(sign * sig), exponent - 256)
            else:
                raise ValueError("Invalid Wid coefficient")

    components = parts()
    return [wide.mpc(next(components), next(components)) for _ in range(limit)]
