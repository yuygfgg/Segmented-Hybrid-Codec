"""SAME-L 44.1 kHz autoencoder wrapper with the package INT8 quantizer."""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

# The SAME-L model unconditionally torch.compiles flex_attention at
# import time.  That triggers a multi-minute max-autotune on the first encode
# and can hit Triton resource limits.  Eager flex_attention is sufficient here.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
warnings.filterwarnings("ignore", message="flex_attention called without torch.compile.*")
warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*")

import numpy as np
import torch

# Some environments have a torchaudio binary that does not match torch.  The
# tiny shim only covers the surface used by stable-audio-3.
try:  # pragma: no cover - environment dependent
    import torchaudio  # noqa: F401
except (ImportError, OSError, RuntimeError):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "compat"))

from .audio import fit_length, resample
from stable_audio_3.loading_utils import load_autoencoder  # noqa: E402
from stable_audio_3.model import AutoencoderModel  # noqa: E402

SR = 44100
C = 256


class SameL:
    def __init__(self, config_path: Path, weights_path: Path,
                 device: str = "cuda"):
        self.device = device
        ae = load_autoencoder(str(config_path), str(weights_path),
                              device=device)
        ae.eval().requires_grad_(False)
        self.model = AutoencoderModel(ae, SR, device)

    def encode_native(self, x44: np.ndarray, seed: int = 1000
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode a 44.1 kHz array without resampling."""
        torch.manual_seed(seed)
        with torch.inference_mode():
            z = self.model.encode(torch.from_numpy(x44.T.copy()).to(self.device),
                                  SR)
        z = z[0].detach().cpu().numpy().T.astype(np.float32)
        lo = z.min(axis=0)
        hi = z.max(axis=0)
        step = (hi - lo).clip(min=1e-8) / 255.0
        q = np.rint((z - lo[None, :]) / step[None, :]).clip(0, 255).astype(np.uint8)
        return q, lo.astype(np.float32), step.astype(np.float32)

    def encode(self, x48: np.ndarray, seed: int = 1000
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.encode_native(resample(x48, 48000, SR), seed)

    def decode(self, q: np.ndarray, lo: np.ndarray, step: np.ndarray,
               n48: int, seed: int = 7000) -> np.ndarray:
        zq = q.astype(np.float32) * step[None, :] + lo[None, :]
        n44 = int(round(n48 * SR / 48000))
        torch.manual_seed(seed)
        with torch.inference_mode():
            y = self.model.decode(
                torch.from_numpy(zq.T.copy()).unsqueeze(0).to(self.device))
        y = y[0].detach().cpu().numpy().T.astype(np.float32)
        y = fit_length(y, n44)
        y48 = resample(y, SR, 48000)
        return fit_length(y48, n48)
