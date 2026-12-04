"""Official JAX SpectroStream 64x10-bit RVQ wrapper."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

# JAX otherwise reserves ~75% of the 16 GB card, leaving no room for SAME-L.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.30")

from .constants import ST_FRAME

import jax
import jax.numpy as jnp
import sequence_layers.jax as sl
from safetensors.numpy import load_file
from .vendor.spectrostream_jax import (
    SpectroStream as SpectroStreamModel,
    stft_spectrostream_40ms_generic_48khz_stereo_config)
from .audio import fit_length


def _nest(flat: dict, prefix: str) -> dict:
    out: dict = {}
    for key, value in flat.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].split("/")
        dst = out
        for part in parts[:-1]:
            dst = dst.setdefault(part, {})
        dst[parts[-1]] = jnp.asarray(value)
    return out


class SpectroStreamCodec:
    def __init__(self, model_dir: Path):
        params = {
            "encoder": _nest(load_file(model_dir / "encoder.safetensors"),
                             "params/encoder/"),
            "decoder": _nest(load_file(model_dir / "decoder.safetensors"),
                             "params/decoder/"),
            "quantizer": {"embedding": jnp.asarray(load_file(
                model_dir / "quantizer.safetensors")[
                "params/soundstream/quantizer/embedding"])},
        }
        self.variables = {"params": params}
        self.model = SpectroStreamModel(
            stft_spectrostream_40ms_generic_48khz_stereo_config())
        self.embedding = np.asarray(params["quantizer"]["embedding"])

    @staticmethod
    def n_frames(n_samples: int) -> int:
        # The decoder emits 1920 samples less than codes*1920.
        return int(math.ceil((n_samples + ST_FRAME) / ST_FRAME))

    def encode(self, x48: np.ndarray) -> np.ndarray:
        x48 = np.asarray(x48, dtype=np.float32)
        n = len(x48)
        t_len = self.n_frames(n)
        padded = np.pad(x48, ((0, t_len * ST_FRAME - n), (0, 0)))
        seq = sl.Sequence.from_values(jnp.asarray(padded[None], jnp.float32))
        codes = self.model.apply(self.variables, seq, training=False,
                                 method=self.model.waveform_to_codes)
        codes = np.asarray(jax.block_until_ready(codes).values)[0].astype(np.int64)
        assert codes.shape == (t_len, 64), codes.shape
        return codes

    def decode(self, codes: np.ndarray, n_samples: int) -> np.ndarray:
        codes = np.asarray(codes, dtype=np.int64)
        seq = sl.Sequence.from_values(jnp.asarray(codes[None], jnp.int32))
        y = self.model.apply(self.variables, seq, training=False,
                             method=self.model.codes_to_waveform)
        y = np.asarray(jax.block_until_ready(y).values)[0].astype(np.float32)
        return fit_length(y, n_samples)

    def latent(self, codes: np.ndarray) -> np.ndarray:
        return sum_codevectors(codes, self.embedding)


def sum_codevectors(codes: np.ndarray, embedding: np.ndarray) -> np.ndarray:
    """Sum RVQ layers in bitstream order for each frame."""
    codes = np.asarray(codes, dtype=np.int64)
    out = np.zeros((len(codes), embedding.shape[2]), dtype=np.float32)
    for layer in range(embedding.shape[0]):
        out += embedding[layer][codes[:, layer]]
    return out


def align_latent_to_same(latent: np.ndarray, t_same: int,
                         duration_s: float) -> np.ndarray:
    """Nearest 40 ms SpectroStream frame for each SAME-L frame center."""
    centers = (np.arange(t_same) + 0.5) * (duration_s / t_same)
    idx = np.clip(np.rint(centers / 0.04).astype(int), 0, len(latent) - 1)
    return latent[idx].astype(np.float32)
