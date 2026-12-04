"""Mixed-table byte-wise rANS for hybrid latent transport.

The coder uses one 32-bit state and a per-symbol static table.  A table is a
(frequency, start, lookup) triple over a 12-bit probability scale.  Because the
table can change for every symbol, a whole latent can be coded in one stream
without per-channel length prefixes.
"""
from __future__ import annotations

import numpy as np

RANS_L = 1 << 23
SCALE_BITS = 12
TOT = 1 << SCALE_BITS
assert TOT == 4096


def normalize_counts(counts: np.ndarray, tot: int = TOT) -> tuple[np.ndarray, np.ndarray]:
    """Counts -> (freq, start); every used symbol gets frequency >= 1."""
    counts = np.asarray(counts, dtype=np.float64)
    used = np.nonzero(counts > 0)[0]
    if len(used) == 0:
        raise ValueError("empty histogram")
    if len(used) > tot:
        raise ValueError(f"{len(used)} used symbols > {tot} slots")
    f = np.ones(len(used), dtype=np.int64)
    remaining = tot - len(used)
    w = counts[used]
    raw = w / w.sum() * remaining
    add = np.floor(raw).astype(np.int64)
    f += add
    rem = tot - int(f.sum())
    if rem:
        frac = raw - add
        order = np.argsort(-frac, kind="stable")
        for j in range(rem):
            f[order[j % len(order)]] += 1
    freq = np.zeros_like(counts, dtype=np.int64)
    freq[used] = f
    start = np.zeros_like(freq)
    start[1:] = np.cumsum(freq[:-1])
    assert int(freq.sum()) == tot
    return freq, start


def lookup_table(freq: np.ndarray, start: np.ndarray, tot: int = TOT) -> np.ndarray:
    lut = np.zeros(tot, dtype=np.int32)
    for s in np.nonzero(freq > 0)[0]:
        lut[start[s]:start[s] + freq[s]] = s
    assert (lut >= 0).all()
    return lut


def encode_mixed(symbols, tables, scale_bits: int = SCALE_BITS) -> bytes:
    """Encode symbols with a table per symbol.

    symbols[i] is an index into tables[i]'s frequency array.
    """
    x = RANS_L
    renorm = bytearray()
    sym = np.asarray(symbols, dtype=np.int64)
    if len(sym) != len(tables):
        raise ValueError("symbol/table length mismatch")
    for i in range(len(sym) - 1, -1, -1):
        s = int(sym[i])
        freq, start = tables[i][0], tables[i][1]
        f = int(freq[s])
        if f <= 0:
            raise ValueError(f"symbol {s} has zero frequency")
        x_max = ((RANS_L >> scale_bits) << 8) * f
        while x >= x_max:
            renorm.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << scale_bits) + (x % f) + int(start[s])
    return int(x).to_bytes(4, "little") + bytes(reversed(renorm))


def decode_mixed(data: bytes, n: int, table_for, scale_bits: int = SCALE_BITS) -> np.ndarray:
    """Decode n symbols; table_for(i) returns (freq, start, lut)."""
    x = int.from_bytes(data[:4], "little")
    pos = 4
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        freq, start, lut = table_for(i)
        slot = x & (TOT - 1)
        s = int(lut[slot])
        out[i] = s
        x = int(freq[s]) * (x >> scale_bits) + slot - int(start[s])
        while x < RANS_L:
            if pos >= len(data):
                raise ValueError("rANS stream truncated")
            x = (x << 8) | data[pos]
            pos += 1
    return out


def pack_10bit(values: np.ndarray) -> bytes:
    out = bytearray()
    acc = 0
    nbits = 0
    for v in np.asarray(values).ravel():
        acc |= int(v) << nbits
        nbits += 10
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8
    if nbits:
        out.append(acc & 0xFF)
    return bytes(out)


def unpack_10bit(data: bytes, n: int) -> np.ndarray:
    out = np.empty(n, dtype=np.int64)
    pos = 0
    acc = 0
    nbits = 0
    for i in range(n):
        while nbits < 10:
            if pos >= len(data):
                raise ValueError("10-bit stream truncated")
            acc |= data[pos] << nbits
            pos += 1
            nbits += 8
        out[i] = acc & 0x3FF
        acc >>= 10
        nbits -= 10
    return out
