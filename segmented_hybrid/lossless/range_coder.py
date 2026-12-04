"""Binary range coder (LZMA-style) for the neural SAME-L residual model."""
from __future__ import annotations

TOP = 1 << 24
MASK32 = 0xFFFFFFFF


class RangeEncoder:
    def __init__(self):
        self.low = 0
        self.range = MASK32
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def _shift_low(self) -> None:
        low = self.low
        if low < 0xFF000000 or low > MASK32:
            carry = low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (low << 8) & MASK32

    def encode_bit(self, prob0: int, bit: int) -> None:
        """prob0 is P(bit=0) scaled to 0..65535."""
        bound = (self.range >> 16) * prob0
        if bit == 0:
            self.range = bound
        else:
            self.low += bound
            self.range -= bound
        while self.range < TOP:
            self.range = (self.range << 8) & MASK32
            self._shift_low()

    def finish(self) -> bytes:
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class RangeDecoder:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.code = 0
        self.range = MASK32
        for _ in range(5):
            self.code = ((self.code << 8) | self._read()) & MASK32

    def _read(self) -> int:
        if self.pos >= len(self.data):
            raise ValueError("range stream truncated")
        b = self.data[self.pos]
        self.pos += 1
        return b

    def decode_bit(self, prob0: int) -> int:
        bound = (self.range >> 16) * prob0
        if self.code < bound:
            bit = 0
            self.range = bound
        else:
            bit = 1
            self.code -= bound
            self.range -= bound
        while self.range < TOP:
            self.range = (self.range << 8) & MASK32
            self.code = ((self.code << 8) | self._read()) & MASK32
        return bit
