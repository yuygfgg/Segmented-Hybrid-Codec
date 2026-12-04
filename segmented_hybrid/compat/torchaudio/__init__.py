"""SoundFile-backed audio I/O for SAME-L when torchaudio cannot load."""
__version__ = "0.0.0-shim"
from . import transforms  # noqa: F401
from . import functional  # noqa: F401

import soundfile as _sf
import torch as _torch


def load(path, **kwargs):
    data, sr = _sf.read(path, always_2d=True, dtype="float32")
    return _torch.from_numpy(data.T.copy()), sr


def save(path, src, sample_rate, **kwargs):
    if isinstance(src, _torch.Tensor):
        src = src.detach().cpu().float().numpy()
    if src.ndim == 1:
        src = src[None, :]
    _sf.write(path, src.T, sample_rate, subtype="FLOAT")
