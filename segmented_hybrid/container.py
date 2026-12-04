"""Small single-file container for the segmented hybrid bitstream."""
from __future__ import annotations

import json
import struct
from pathlib import Path

MAGIC = b"SHC1"


def write_container(path: Path, header: dict, chunks: list[bytes]) -> None:
    header = dict(header)
    header["chunk_lengths"] = [len(c) for c in chunks]
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(raw)))
        f.write(raw)
        for c in chunks:
            f.write(c)


def read_container(path: Path) -> tuple[dict, list[bytes]]:
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError("not a segmented-hybrid container")
    if len(data) < 8:
        raise ValueError("truncated SHC prefix")
    n = struct.unpack("<I", data[4:8])[0]
    if n > len(data) - 8:
        raise ValueError("truncated SHC header")
    header = json.loads(data[8:8 + n].decode("utf-8"))
    if not isinstance(header, dict) or not isinstance(header.get("chunk_lengths"), list):
        raise ValueError("missing SHC chunk lengths")
    pos = 8 + n
    chunks = []
    for length in header["chunk_lengths"]:
        if type(length) is not int or not 0 <= length <= len(data) - pos:
            raise ValueError("invalid SHC chunk length")
        chunks.append(data[pos:pos + length])
        pos += length
    if pos != len(data):
        raise ValueError("container has trailing bytes")
    return header, chunks
