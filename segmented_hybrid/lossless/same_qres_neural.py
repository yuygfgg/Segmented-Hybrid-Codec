"""Losslessly code SAME-L indices using lifted residuals and a neural range coder."""
from __future__ import annotations

import json
import struct
from pathlib import Path, PosixPath, WindowsPath

import numpy as np
import torch

from .lifting import forward, inverse
from .neural_model import ConditionalModel
from .range_coder import RangeDecoder, RangeEncoder

C = 256
MAGIC = b"SQN2"
U_MIN = -8192
U_MAX = 8191
N_SUPPORT = U_MAX - U_MIN + 1
N_BITS = 14
assert N_SUPPORT == 1 << N_BITS
UNIFORM_W = 1e-4


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


class NeuralQresCodec:
    def __init__(self, predictor: Path, checkpoint: Path, norm_path: Path,
                 device: str = "cpu"):
        # Older training checkpoints stored pathlib objects in their arguments.
        with torch.serialization.safe_globals([PosixPath, WindowsPath]):
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        args = ckpt["args"]
        kwargs = {k: args[k] for k in
                  ("hidden_s", "hidden_t", "hidden_c", "k", "use_s",
                   "dropout", "s_in")}
        self.model = ConditionalModel(**kwargs).to(device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.device = device
        self.K = int(args["k"])
        self.hidden_t = int(args["hidden_t"])
        self.hidden_c = int(args["hidden_c"])
        self.a = ckpt["a"].float().cpu().numpy()
        self.b = ckpt["b"].float().cpu().numpy()
        norm = json.loads(Path(norm_path).read_text(encoding="utf-8"))
        self.u_mean = np.asarray(norm["u_mean"], dtype=np.float64)
        self.u_std = np.asarray(norm["u_std"], dtype=np.float64)
        self.s_mean = np.asarray(norm["s_mean"], dtype=np.float32)
        self.s_std = np.asarray(norm["s_std"], dtype=np.float32)
        with np.load(predictor) as params:
            weights = params["W"].astype(np.float64)
            self.w_q, self.w_pc, self.bias = weights[:C], weights[C:-1], weights[-1]
            self.projection = params["U"].astype(np.float64)
            self.q_mean = params["qm"].astype(np.float64)
            self.q_scale = params["qs"].astype(np.float64)
            self.st_mean = params["sm"].astype(np.float64)
            self.st_scale = params["ss"].astype(np.float64)
            rotation_keys = ("rot_i", "rot_j", "rot_k1", "rot_k2", "rot_k3")
            columns = [params[key].tolist() for key in rotation_keys]
            self.rotations = list(zip(*columns, strict=True))

    def _project(self, s_aligned: np.ndarray) -> np.ndarray:
        return ((s_aligned.astype(np.float64) - self.st_mean) / self.st_scale) @ self.projection

    def _predict(self, previous: np.ndarray, projected: np.ndarray) -> np.ndarray:
        q = (previous - self.q_mean) / self.q_scale
        pred = (q @ self.w_q + projected @ self.w_pc + self.bias) * self.q_scale + self.q_mean
        return np.rint(pred).astype(np.int64)

    def _s_norm(self, s_aligned: np.ndarray) -> np.ndarray:
        return ((s_aligned.astype(np.float32) - self.s_mean) /
                self.s_std).astype(np.float32)

    @torch.inference_mode()
    def _run(self, s_norm: np.ndarray, u_int: np.ndarray | None,
             coder) -> np.ndarray:
        """Encode u_int or decode; coder is RangeEncoder/Decoder."""
        t_len = s_norm.shape[0]
        decode = u_int is None
        out = np.empty((t_len, C), dtype=np.int64) if decode else None
        hs = self.model.s_gru(torch.from_numpy(s_norm)[None])[0][0]
        t_state = torch.zeros(2, 1, self.hidden_t)
        u_prev = torch.zeros(C)
        for t in range(t_len):
            x = torch.cat([u_prev, hs[t]], dim=0)[None, None, :]
            ht, t_state = self.model.t_gru(x, t_state)
            ht = ht[0, 0]
            m0 = np.zeros(C, dtype=np.float64) if t == 0 else \
                self.a * u_prev.numpy().astype(np.float64) + self.b
            c_state = torch.zeros(1, self.hidden_c)
            prev_t = torch.zeros(1)
            for c in range(C):
                inp = torch.cat([ht, prev_t], dim=0).unsqueeze(0)
                c_state = self.model.c_cell(inp, c_state)
                hc = c_state
                params = self.model.head(hc)[0].detach().cpu().numpy()
                mu = params[:self.K].astype(np.float64) + m0[c]
                log_sigma = params[self.K:2 * self.K].astype(np.float64)
                logits = params[2 * self.K:].astype(np.float64)
                sigma = np.exp(np.clip(log_sigma, -8.0, 4.0)).clip(1e-4, 64.0)
                e = np.exp(logits - logits.max())
                weights = (e / e.sum()) * (1.0 - UNIFORM_W)
                z = (U_MAX + 0.5 - self.u_mean[c]) / self.u_std[c]
                mix_top = float(np.sum(weights * _sigmoid((z - mu) / sigma)))
                Z = mix_top + UNIFORM_W

                def cdf_at(k: int) -> float:
                    thr = (k - 0.5 - self.u_mean[c]) / self.u_std[c]
                    mix = float(np.sum(weights * _sigmoid((thr - mu) / sigma)))
                    return (mix + UNIFORM_W * (k - U_MIN) / N_SUPPORT) / Z

                if not decode:
                    u = int(u_int[t, c])
                    if not U_MIN <= u <= U_MAX:
                        raise ValueError(f"u={u} outside neural support")
                lo, hi = U_MIN, U_MAX + 1
                cdf_lo, cdf_hi = 0.0, 1.0
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    cdf_mid = cdf_at(mid)
                    p = (cdf_mid - cdf_lo) / (cdf_hi - cdf_lo)
                    probability = max(1, min(65535, round(p * 65536.0)))
                    if decode:
                        bit = coder.decode_bit(probability)
                    else:
                        bit = int(u >= mid)
                        coder.encode_bit(probability, bit)
                    if bit == 0:
                        hi, cdf_hi = mid, cdf_mid
                    else:
                        lo, cdf_lo = mid, cdf_mid
                u = lo
                if decode:
                    out[t, c] = u
                prev_t[0] = float((u - self.u_mean[c]) / self.u_std[c])
            u_prev = torch.from_numpy(
                ((out[t] if decode else u_int[t]) - self.u_mean) /
                self.u_std).float()
        return out if decode else u_int

    # ------------------------------------------------------------- bitstream
    def encode_with_side(self, q: np.ndarray, s_aligned: np.ndarray,
                         lo: np.ndarray, step: np.ndarray) -> bytes:
        q = np.asarray(q, dtype=np.int64)
        t_len = q.shape[0]
        projected = self._project(s_aligned)
        qres = q.copy()
        for t in range(1, t_len):
            qres[t] -= self._predict(q[t - 1], projected[t - 1])
        mean = np.rint(qres.mean(axis=0)).astype(np.int64)
        use_int8 = bool(mean.min() >= -128 and mean.max() <= 127)
        mean_dtype = 0 if use_int8 else 1
        mean_bytes = mean.astype(np.int8 if use_int8 else np.int16).tobytes()
        x = (qres - mean[None, :]).astype(np.int64)
        u = forward(x.reshape(-1, C), self.rotations).reshape(t_len, C)
        s_norm = self._s_norm(s_aligned)
        enc = RangeEncoder()
        self._run(s_norm, u, enc)
        payload = enc.finish()
        head = MAGIC + struct.pack("<IBBI", t_len, mean_dtype, 0, len(payload))
        return (head + mean_bytes +
                np.asarray(lo, dtype=np.float16).tobytes() +
                np.asarray(step, dtype=np.float16).tobytes() + payload)

    def decode_with_side(self, blob: bytes, s_aligned: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if blob[:4] != MAGIC:
            raise ValueError(f"unsupported SAME-L chunk {blob[:4]!r} (expected SQN2)")
        t_len, mean_dtype, _pad, payload_len = struct.unpack("<IBBI", blob[4:14])
        pos = 14
        mean_n = C if mean_dtype == 0 else 2 * C
        mean = np.frombuffer(blob[pos:pos + mean_n],
                             dtype=np.int8 if mean_dtype == 0 else np.int16
                             ).astype(np.int64)
        pos += mean_n
        lo = np.frombuffer(blob[pos:pos + 2 * C], dtype=np.float16).copy()
        pos += 2 * C
        step = np.frombuffer(blob[pos:pos + 2 * C], dtype=np.float16).copy()
        pos += 2 * C
        payload = blob[pos:pos + payload_len]
        if len(payload) != payload_len:
            raise ValueError("truncated SQN2 range stream")
        dec = RangeDecoder(payload)
        s_norm = self._s_norm(s_aligned)
        u = self._run(s_norm, None, dec)
        x = inverse(u.reshape(-1, C), self.rotations).reshape(t_len, C)
        q = x + mean[None, :]
        projected = self._project(s_aligned)
        for t in range(1, t_len):
            q[t] += self._predict(q[t - 1], projected[t - 1])
        return q, lo, step
