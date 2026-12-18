"""Fixed integer fields and signed Wid steps. No circuit dependencies."""

from dataclasses import dataclass
from operator import index

from .clock import advance


@dataclass(frozen=True)
class Positions:
    """A fixed-stride integer viewed from its least significant end."""

    integer: int
    stride: int
    offset: int = 0

    def __post_init__(self):
        if index(self.integer) < 0 or index(self.stride) < 1 or index(self.offset) < 0:
            raise ValueError("Invalid integer, stride or offset")

    def shift(self, slot):
        slot = index(slot)
        if slot < 0:
            raise ValueError("Negative slot")
        return self.offset + slot * self.stride

    def write(self, slot, value):
        """Replace one digit and preserve every other bit."""
        shift, value = self.shift(slot), index(value)
        if value < 0 or value.bit_length() > self.stride:
            raise ValueError("Value outside fixed slot")
        mask = ((1 << self.stride) - 1) << shift
        return Positions((self.integer & ~mask) | (value << shift), self.stride, self.offset)

    def at_tick(self, tick, *, through):
        """Seek directly from this updated integer through a given digit."""
        width = self.shift(through) + self.stride
        return advance(width, self.integer & ((1 << width) - 1), tick)

    def read(self, slot, *, tick=0):
        shift = self.shift(slot)
        if not tick:
            return (self.integer >> shift) & ((1 << self.stride) - 1)
        # Higher digits cannot affect this residue, including for negative steps.
        return self.at_tick(tick, through=slot) >> shift
