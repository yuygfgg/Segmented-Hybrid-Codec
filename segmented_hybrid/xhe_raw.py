"""Raw xHE-AAC access-unit transport.

FFmpeg's xHE-AAC encoder only outputs MP4 (AOT 42 cannot use ADTS/LATM), and
the MP4 sample table costs ~1.8 KB per 20 s file.  This module extracts the
ASC, sample sizes/durations and raw access units from the M4A, stores a compact
container, and rebuilds a minimal M4A at decode time for libfdk_aac.
"""
from __future__ import annotations

import struct

MAGIC = b"XH1"


# ---------------------------------------------------------------- MP4 boxes
def _boxes(data: bytes, start: int = 0, end: int | None = None):
    if end is None:
        end = len(data)
    pos = start
    while pos + 8 <= end:
        size = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
            hdr = 16
        if size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            break
        yield pos, size, typ, hdr
        pos += size


def _find(data: bytes, path: list[bytes]):
    def rec(start, end, i):
        for pos, size, typ, hdr in _boxes(data, start, end):
            if typ == path[i]:
                if i + 1 == len(path):
                    return pos, size, hdr
                r = rec(pos + hdr, pos + size, i + 1)
                if r is not None:
                    return r
        return None
    return rec(0, len(data), 0)


def _desc_len(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def _desc(tag: int, payload: bytes) -> bytes:
    return bytes([tag]) + _desc_len(len(payload)) + payload


def _parse_esds(payload: bytes) -> bytes:
    # version/flags then ES_Descriptor
    pos = 4

    def read_desc(pos):
        tag = payload[pos]
        pos += 1
        ln = 0
        while True:
            b = payload[pos]
            pos += 1
            ln = (ln << 7) | (b & 0x7F)
            if not (b & 0x80):
                break
        return tag, pos, ln

    tag, pos, ln = read_desc(pos)
    if tag != 0x03:
        raise ValueError("no ES descriptor")
    pos += 2  # ES_ID
    flags = payload[pos]
    pos += 1
    if flags & 0x80:
        pos += 2
    if flags & 0x40:
        pos += 1 + payload[pos]
    if flags & 0x20:
        pos += 2
    tag, pos, ln = read_desc(pos)
    if tag != 0x04:
        raise ValueError("no decoder config")
    pos += 13  # object type, stream type, buffer, max/avg bitrate
    tag, pos, ln = read_desc(pos)
    if tag != 0x05:
        raise ValueError("no decoder specific info")
    return payload[pos:pos + ln]


def extract_m4a(data: bytes) -> dict:
    stsz = _find(data, [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsz"])
    stts = _find(data, [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stts"])
    stco = _find(data, [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stco"])
    # ``esds`` is nested inside the AudioSampleEntry, whose 28-byte fixed
    # header is not a normal box header.  Search only inside stsd.
    stsd = _find(data, [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"])
    if stsd is None:
        raise ValueError("no stsd box")
    sp, ss, sh = stsd
    ei = data.find(b"esds", sp, sp + ss)
    if ei < 4:
        raise ValueError("no esds box")
    esds_size = struct.unpack(">I", data[ei - 4:ei])[0]
    esds = (ei - 4, esds_size, 8)
    mdat = _find(data, [b"mdat"])
    if not all((stsz, stts, stco, esds, mdat)):
        raise ValueError("unsupported M4A layout")
    p, _, h = stsz
    sample_count = struct.unpack(">I", data[p + h + 8:p + h + 12])[0]
    sizes = list(struct.unpack(">%dI" % sample_count,
                               data[p + h + 12:p + h + 12 + 4 * sample_count]))
    p, sz, h = stts
    n_entries = struct.unpack(">I", data[p + h + 4:p + h + 8])[0]
    entries = [struct.unpack(">II", data[p + h + 8 + 8 * i:p + h + 16 + 8 * i])
               for i in range(n_entries)]
    p, sz, h = stco
    chunk_count = struct.unpack(">I", data[p + h + 4:p + h + 8])[0]
    if chunk_count != 1:
        raise ValueError("multi-chunk M4A not supported")
    chunk_offset = struct.unpack(">I", data[p + h + 8:p + h + 12])[0]
    p, sz, h = esds
    asc = _parse_esds(data[p + h:p + sz])
    p, sz, h = mdat
    payload = data[p + h:p + sz]
    if chunk_offset < p + h:
        raise ValueError("bad chunk offset")
    start = chunk_offset - (p + h)
    aus = payload[start:start + sum(sizes)]
    if len(aus) != sum(sizes):
        raise ValueError("truncated mdat")
    return {"asc": asc, "sizes": sizes, "stts": entries, "aus": aus}


# ---------------------------------------------------------------- compact blob
def pack_blob(info: dict) -> bytes:
    asc = info["asc"]
    sizes = info["sizes"]
    stts = info["stts"]
    if max(sizes) > 65535:
        raise ValueError("sample too large")
    out = bytearray(MAGIC)
    out += struct.pack("<HIIH", len(asc), len(sizes), len(info["aus"]), len(stts))
    for count, delta in stts:
        out += struct.pack("<II", count, delta)
    for s in sizes:
        out += struct.pack("<H", s)
    out += asc
    out += info["aus"]
    return bytes(out)


def unpack_blob(blob: bytes) -> dict:
    if blob[:3] != MAGIC:
        raise ValueError("not a raw xHE-AAC blob")
    pos = 3
    asc_n, n, au_n, stts_n = struct.unpack("<HIIH", blob[pos:pos + 12])
    pos += 12
    stts = []
    for _ in range(stts_n):
        stts.append(struct.unpack("<II", blob[pos:pos + 8]))
        pos += 8
    sizes = list(struct.unpack("<%dH" % n, blob[pos:pos + 2 * n]))
    pos += 2 * n
    asc = blob[pos:pos + asc_n]
    pos += asc_n
    aus = blob[pos:pos + au_n]
    assert len(aus) == au_n
    return {"asc": asc, "sizes": sizes, "stts": stts, "aus": aus}


# ---------------------------------------------------------------- minimal M4A
def _box(typ: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload) + 8) + typ + payload


def _matrix() -> bytes:
    return struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0,
                       0x40000000)


def build_m4a(info: dict, duration_samples: int) -> bytes:
    asc, sizes, stts, aus = info["asc"], info["sizes"], info["stts"], info["aus"]
    n = len(sizes)
    total_dur = sum(c * d for c, d in stts)
    sr = 48000
    mvhd = _box(b"mvhd", struct.pack(
        ">IIIIII", 0, 0, 0, 1000, int(round(total_dur * 1000 / sr)), 0x00010000
    ) + struct.pack(">HH", 0x0100, 0) + b"\0" * 8 + _matrix() +
        struct.pack(">6I", 0, 0, 0, 0, 0, 0) + struct.pack(">I", 2))
    tkhd = _box(b"tkhd", struct.pack(
        ">IIIII", 0x00000003, 0, 0, 1, 0
    ) + struct.pack(">I", int(round(total_dur * 1000 / sr))) +
        b"\0\0\0\0" + struct.pack(">II", 0, 0) +
        struct.pack(">H", 0x0100) + b"\0\0" + _matrix() +
        struct.pack(">II", 0, 0))
    mdhd = _box(b"mdhd", struct.pack(">IIIIIHH", 0, 0, 0, sr, total_dur, 0x55c4, 0))
    hdlr = _box(b"hdlr", struct.pack(">I", 0) + b"\0\0\0\0" + b"soun" +
                b"\0" * 12 + b"SoundHandler\0")
    smhd = _box(b"smhd", struct.pack(">I", 0) + b"\0\0\0\0")
    url = _box(b"url ", struct.pack(">I", 1))
    dref = _box(b"dref", struct.pack(">II", 0, 1) + url)
    dinf = _box(b"dinf", dref)
    dsi = _desc(0x05, asc)
    dcd = _desc(0x04, b"\x40\x15" + struct.pack(">I", max(sizes))[1:] +
                struct.pack(">II", 0, 0) + dsi)
    es = _desc(0x03, struct.pack(">HB", 1, 0) + dcd + _desc(0x06, b"\x02"))
    esds = _box(b"esds", struct.pack(">I", 0) + es)
    mp4a = _box(b"mp4a", b"\0" * 6 + struct.pack(">H", 1) +
                struct.pack(">HH", 0, 0) + struct.pack(">I", 0) +
                struct.pack(">HHHH", 2, 16, 0, 0) +
                struct.pack(">I", sr << 16) + esds)
    stsd = _box(b"stsd", struct.pack(">II", 0, 1) + mp4a)
    stts_box = _box(b"stts", struct.pack(">II", 0, len(stts)) +
                    b"".join(struct.pack(">II", c, d) for c, d in stts))
    stsc = _box(b"stsc", struct.pack(">IIII", 0, 1, 1, n) + struct.pack(">I", 1))
    stsz = _box(b"stsz", struct.pack(">III", 0, 0, n) +
                b"".join(struct.pack(">I", s) for s in sizes))
    stco0 = _box(b"stco", struct.pack(">III", 0, 1, 0))
    stbl = _box(b"stbl", stsd + stts_box + stsc + stsz + stco0)
    minf = _box(b"minf", smhd + dinf + stbl)
    mdia = _box(b"mdia", mdhd + hdlr + minf)
    trak = _box(b"trak", tkhd + mdia)
    moov = _box(b"moov", mvhd + trak)
    ftyp = _box(b"ftyp", b"M4A " + struct.pack(">I", 0) + b"M4A isomiso2")
    mdat_payload = aus
    mdat = _box(b"mdat", mdat_payload)
    offset = len(ftyp) + len(moov) + 8
    stco = _box(b"stco", struct.pack(">III", 0, 1, offset))
    stbl = _box(b"stbl", stsd + stts_box + stsc + stsz + stco)
    minf = _box(b"minf", smhd + dinf + stbl)
    mdia = _box(b"mdia", mdhd + hdlr + minf)
    trak = _box(b"trak", tkhd + mdia)
    moov = _box(b"moov", mvhd + trak)
    return ftyp + moov + mdat
