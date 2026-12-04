"""Integer lifting transform and AR(1) helpers for SAME-L latents.

The transform is a sequence of pairwise Jacobi rotations, each decomposed into
three integer shear steps with Q10 coefficients.  It is exactly invertible on
integer vectors.
"""
from __future__ import annotations

import numpy as np


def fit_jacobi(cov: np.ndarray, sweeps: int, threshold: float):
    """Return pairwise rotations (i, j, k1, k2, k3) diagonalizing cov."""
    a = cov.astype(np.float64).copy()
    n = a.shape[0]
    rots = []
    for _ in range(sweeps):
        for i in range(n - 1):
            for j in range(i + 1, n):
                if abs(a[i, j]) < threshold:
                    continue
                tau = (a[j, j] - a[i, i]) / (2.0 * a[i, j])
                t = np.sign(tau) / (abs(tau) + np.sqrt(1.0 + tau * tau))
                if not np.isfinite(t):
                    t = 1.0
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = t * c
                k = (c - 1.0) / s if abs(s) > 1e-9 else 0.0
                k1 = int(np.round(k * 1024))
                k2 = int(np.round(s * 1024))
                k3 = k1
                rots.append((i, j, k1, k2, k3))

                aii, ajj, aij = a[i, i], a[j, j], a[i, j]
                a[i, i] = c * c * aii - 2 * c * s * aij + s * s * ajj
                a[j, j] = s * s * aii + 2 * c * s * aij + c * c * ajj
                a[i, j] = a[j, i] = 0.0
                for kk in range(n):
                    if kk == i or kk == j:
                        continue
                    aik, ajk = a[i, kk], a[j, kk]
                    a[i, kk] = a[kk, i] = c * aik - s * ajk
                    a[j, kk] = a[kk, j] = s * aik + c * ajk
    return rots


def forward(x: np.ndarray, rots) -> np.ndarray:
    y = x.astype(np.int64).copy()
    for i, j, k1, k2, k3 in rots:
        xi = y[:, i].copy()
        xj = y[:, j].copy()
        y[:, i] = xi + np.rint((k1 / 1024.0) * xj).astype(np.int64)
        y[:, j] = xj + np.rint((k2 / 1024.0) * y[:, i]).astype(np.int64)
        y[:, i] = y[:, i] + np.rint((k3 / 1024.0) * y[:, j]).astype(np.int64)
    return y


def inverse(y: np.ndarray, rots) -> np.ndarray:
    x = y.astype(np.int64).copy()
    for i, j, k1, k2, k3 in reversed(rots):
        x[:, i] = x[:, i] - np.rint((k3 / 1024.0) * x[:, j]).astype(np.int64)
        x[:, j] = x[:, j] - np.rint((k2 / 1024.0) * x[:, i]).astype(np.int64)
        x[:, i] = x[:, i] - np.rint((k1 / 1024.0) * x[:, j]).astype(np.int64)
    return x


def fit_ar1(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = y[:, :-1, :].astype(np.float64)
    yy = y[:, 1:, :].astype(np.float64)
    xm = x.mean(axis=(0, 1))
    ym = yy.mean(axis=(0, 1))
    cov = ((x - xm) * (yy - ym)).mean(axis=(0, 1))
    var = ((x - xm) ** 2).mean(axis=(0, 1))
    a = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 1.0)
    b = ym - a * xm
    return np.round(a * 65536) / 65536, np.round(b * 65536) / 65536


def residual_ar1(y: np.ndarray, a: np.ndarray,
                 b: np.ndarray) -> np.ndarray:
    """Residual after the per-channel AR(1) predictor."""
    pred = np.rint(a[None, None, :] * y[:, :-1, :] +
                   b[None, None, :]).astype(np.int64)
    return y[:, 1:, :] - pred


def cross_entropy_values(train_values: np.ndarray, test_values: np.ndarray,
                         alpha: float = 0.5) -> float:
    """Static per-channel cross-entropy with an escape bin for unseen symbols."""
    uniq, counts = np.unique(train_values, return_counts=True)
    norm = counts.sum() + alpha * (len(uniq) + 1)
    p = (counts + alpha) / norm
    escape = alpha / norm
    table = dict(zip(uniq.tolist(), p.tolist()))
    test_uniq, test_counts = np.unique(test_values, return_counts=True)
    q = test_counts.astype(np.float64) / test_counts.sum()
    bits = 0.0
    for value, prob in zip(test_uniq.tolist(), q.tolist()):
        bits -= prob * np.log2(table.get(int(value), escape))
    return float(bits)
