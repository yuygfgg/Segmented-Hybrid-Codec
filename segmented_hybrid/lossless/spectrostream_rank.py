"""Lossless geometry-aware rank coding for the SpectroStream 64x10-bit grid."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from .rans import (decode_mixed, encode_mixed, lookup_table,
                   normalize_counts, pack_10bit, unpack_10bit)

ST_LAYERS = 64
ST_CODEBOOK = 1024
RANK_LAYERS = 16
MAGIC = b"STR1"


def load_embedding(model_dir: Path) -> np.ndarray:
    from safetensors.numpy import load_file
    return load_file(model_dir / "quantizer.safetensors")[
        "params/soundstream/quantizer/embedding"
    ].astype(np.float32)


def _distances(pred: np.ndarray, layer_emb: np.ndarray, norms: np.ndarray) -> np.ndarray:
    p2 = np.sum(pred * pred, axis=-1, keepdims=True)
    dot = pred @ layer_emb.T
    return p2 - 2.0 * dot + norms[None, :]


def _dist_single(pred: np.ndarray, layer_emb: np.ndarray) -> np.ndarray:
    """Canonical single-frame distance used by both encoder and decoder.

    The explicit (codevector - pred)^2 sum avoids BLAS batch-order differences
    that can reorder near-ties between a [T,D]@[D,C] matmul and a [1,D]@[D,C]
    matmul.  Rank coding needs a bit-exact order.
    """
    diff = layer_emb.astype(np.float64) - pred.astype(np.float64)[None, :]
    return np.sum(diff * diff, axis=1)


def compute_ranks(codes: np.ndarray, emb: np.ndarray, n_layers: int = RANK_LAYERS
                  ) -> np.ndarray:
    """Return [T,n_layers] ranks in decode order (frame-major)."""
    t_len = codes.shape[0]
    norms = np.sum(emb * emb, axis=2)  # [64,1024]
    total = np.zeros((t_len, emb.shape[2]), dtype=np.float32)
    for l in range(ST_LAYERS):
        total += emb[l][codes[:, l]]
    partial = np.zeros_like(total)
    ranks = np.empty((t_len, n_layers), dtype=np.int64)
    idx = np.arange(ST_CODEBOOK, dtype=np.int64)
    for l in range(n_layers):
        pred = np.zeros_like(total)
        pred[1:] = total[:-1] - partial[1:]
        dist = _distances(pred, emb[l], norms[l])
        true_d = dist[np.arange(t_len), codes[:, l]]
        rank = (dist < true_d[:, None]).sum(axis=1)
        rank += ((dist == true_d[:, None]) & (idx[None, :] < codes[:, l, None])).sum(axis=1)
        ranks[:, l] = rank
        partial += emb[l][codes[:, l]]
    return ranks


def compute_ranks_exact(codes: np.ndarray, emb: np.ndarray,
                        n_layers: int = RANK_LAYERS) -> np.ndarray:
    """Exact frame-major ranks using _dist_single; matches the decoder."""
    t_len = codes.shape[0]
    idx = np.arange(ST_CODEBOOK, dtype=np.int64)
    total = np.zeros((t_len, emb.shape[2]), dtype=np.float32)
    for l in range(ST_LAYERS):
        total += emb[l][codes[:, l]]
    ranks = np.empty((t_len, n_layers), dtype=np.int64)
    for t in range(t_len):
        partial = np.zeros((emb.shape[2],), dtype=np.float32)
        z_prev = np.zeros_like(partial) if t == 0 else total[t - 1]
        for l in range(n_layers):
            pred = z_prev - partial if t else np.zeros_like(partial)
            dist = _dist_single(pred, emb[l])
            true_d = dist[int(codes[t, l])]
            rank = int((dist < true_d).sum())
            rank += int(((dist == true_d) & (idx < int(codes[t, l]))).sum())
            ranks[t, l] = rank
            partial += emb[l][int(codes[t, l])]
    return ranks


def tables_from_ranks(ranks: np.ndarray, n_layers: int = RANK_LAYERS,
                      smooth: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Build per-layer rank tables. ranks shape [K,T,n_layers]."""
    freqs = np.empty((n_layers, ST_CODEBOOK), dtype=np.uint16)
    starts = np.empty((n_layers, ST_CODEBOOK), dtype=np.uint16)
    for l in range(n_layers):
        vals = ranks[..., l].ravel()
        counts = np.bincount(vals, minlength=ST_CODEBOOK).astype(np.float64) + smooth
        freq, start = normalize_counts(counts)
        freqs[l] = freq.astype(np.uint16)
        starts[l] = start.astype(np.uint16)
    return freqs, starts


class RankCodec:
    def __init__(self, freqs: np.ndarray, starts: np.ndarray | None = None):
        self.freqs = freqs.astype(np.uint16)
        if starts is None:
            starts = np.zeros_like(self.freqs)
            starts[:, 1:] = np.cumsum(self.freqs[:, :-1].astype(np.int64), axis=1)
        self.starts = starts.astype(np.uint16)
        self.n_layers = freqs.shape[0]
        self.luts = np.stack([
            lookup_table(freqs[l].astype(np.int64), starts[l].astype(np.int64))
            for l in range(self.n_layers)
        ])

    @classmethod
    def load(cls, path: Path) -> "RankCodec":
        d = np.load(path)
        return cls(d["freqs"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, freqs=self.freqs)

    def table(self, layer: int):
        return self.freqs[layer], self.starts[layer], self.luts[layer]

    def encode(self, codes: np.ndarray, emb: np.ndarray) -> bytes:
        t_len = codes.shape[0]
        ranks = compute_ranks_exact(codes, emb, self.n_layers)
        tables = [self.table(l) for l in range(self.n_layers)] * t_len
        rans = encode_mixed(ranks.reshape(-1), tables)
        raw = pack_10bit(codes[:, self.n_layers:].reshape(-1))
        return (MAGIC + struct.pack("<II", t_len, len(rans)) + rans + raw)

    def decode(self, blob: bytes, emb: np.ndarray, expected_t: int | None = None
               ) -> np.ndarray:
        if blob[:4] != MAGIC:
            raise ValueError("bad SpectroStream rank stream")
        t_len, rans_len = struct.unpack("<II", blob[4:12])
        if expected_t is not None and t_len != expected_t:
            raise ValueError(f"ST T mismatch: {t_len} != {expected_t}")
        rans = blob[12:12 + rans_len]
        raw_bytes = blob[12 + rans_len:]
        ranks = decode_mixed(
            rans, t_len * self.n_layers,
            lambda i: self.table(i % self.n_layers),
        ).reshape(t_len, self.n_layers)
        raw = unpack_10bit(raw_bytes, t_len * (ST_LAYERS - self.n_layers)
                           ).reshape(t_len, ST_LAYERS - self.n_layers)

        codes = np.empty((t_len, ST_LAYERS), dtype=np.int64)
        z_prev = np.zeros((emb.shape[2],), dtype=np.float32)
        for t in range(t_len):
            partial = np.zeros_like(z_prev)
            for l in range(self.n_layers):
                pred = np.zeros_like(z_prev) if t == 0 else z_prev - partial
                dist = _dist_single(pred, emb[l])
                order = np.argsort(dist, kind="stable")
                code = int(order[int(ranks[t, l])])
                codes[t, l] = code
                partial += emb[l][code]
            for j, l in enumerate(range(self.n_layers, ST_LAYERS)):
                code = int(raw[t, j])
                codes[t, l] = code
                partial += emb[l][code]
            z_prev = partial
        return codes


def build_assets(train_codes: np.ndarray, emb: np.ndarray, out_path: Path,
                 smooth: float = 0.5, rank_layers: int = RANK_LAYERS) -> dict:
    if not 1 <= rank_layers <= ST_LAYERS:
        raise ValueError("rank_layers must be between 1 and 64")
    ranks = np.stack([compute_ranks(c, emb, rank_layers) for c in train_codes])
    freqs, starts = tables_from_ranks(ranks, rank_layers, smooth)
    codec = RankCodec(freqs, starts)
    codec.save(out_path)
    raw_tab = freqs.tobytes()
    return {
        "train_clips": int(train_codes.shape[0]),
        "rank_layers": rank_layers,
        "codebook": ST_CODEBOOK,
        "table_raw_bytes": len(raw_tab),
        "table_zlib_bytes": len(zlib.compress(raw_tab, 9)),
        "smooth": smooth,
    }
