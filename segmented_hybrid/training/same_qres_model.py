"""SAME-L entropy model training helpers.

The network definition is shared with the codec (``lossless.neural_model``);
this module only contains the training likelihood and dataset loading.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

T = 216
C = 256
U_MIN, U_MAX = -2048, 2047


def nll_bits(u_int, u_mean, u_std, mu, log_sigma, logits, uniform_w=1e-4):
    """Negative log2 likelihood of integer u under the mixture model."""
    x = (u_int.to(mu.dtype) - u_mean) / u_std
    hw = 0.5 / u_std
    sigma = torch.exp(log_sigma).clamp(min=1e-4, max=64.0)
    hi = x.unsqueeze(-1) + hw.unsqueeze(-1)
    lo = x.unsqueeze(-1) - hw.unsqueeze(-1)
    p_k = (torch.sigmoid((hi - mu) / sigma) -
           torch.sigmoid((lo - mu) / sigma)).clamp(min=1e-8)
    w = torch.softmax(logits, dim=-1) * (1.0 - uniform_w)
    p = (w * p_k).sum(dim=-1)
    range_norm = (U_MAX - U_MIN + 1) / u_std
    p = p + uniform_w * (2.0 * hw) / range_norm
    return -torch.log2(p.clamp(min=1e-12))


def load_data(data_dir: Path, suffix: str = ""):
    data_dir = Path(data_dir)
    tr = np.load(data_dir / f"data_train{suffix}.npz")
    te = np.load(data_dir / f"data_test{suffix}.npz")
    norm = json.loads((data_dir / f"norm{suffix}.json").read_text(encoding="utf-8"))
    u_mean = torch.tensor(norm["u_mean"], dtype=torch.float32)
    u_std = torch.tensor(norm["u_std"], dtype=torch.float32)
    s_mean = torch.tensor(norm["s_mean"], dtype=torch.float32)
    s_std = torch.tensor(norm["s_std"], dtype=torch.float32)
    u_tr = torch.tensor(tr["u"], dtype=torch.int64)
    u_te = torch.tensor(te["u"], dtype=torch.int64)
    s_tr = torch.tensor(tr["s"].astype(np.float32))
    s_te = torch.tensor(te["s"].astype(np.float32))
    return (u_tr, u_te, (s_tr - s_mean) / s_std, (s_te - s_mean) / s_std,
            u_mean, u_std)

