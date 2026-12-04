"""Mixture-of-logistics entropy model for SAME-L lifted coefficients."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class ConditionalModel(nn.Module):
    def __init__(self, hidden_s=128, hidden_t=192, hidden_c=128, k=5,
                 use_s=True, dropout=0.1, s_in=256):
        super().__init__()
        self.use_s = use_s
        self.k = k
        self.hidden_s = hidden_s
        self.hidden_t = hidden_t
        self.hidden_c = hidden_c

        if use_s:
            self.s_gru = nn.GRU(s_in, hidden_s, num_layers=2,
                                batch_first=True, bidirectional=True,
                                dropout=dropout)
            s_dim = 2 * hidden_s
        else:
            s_dim = 0

        self.t_gru = nn.GRU(256 + s_dim, hidden_t, num_layers=2,
                            batch_first=True, dropout=dropout)
        self.c_cell = nn.GRUCell(hidden_t + 1, hidden_c)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_c, 3 * k)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[k:2 * k] = math.log(0.7)
            self.head.bias[2 * k:] = 0.0

    def forward(self, u_norm, s_norm=None):
        B, Tt, Cc = u_norm.shape
        if self.use_s:
            assert s_norm is not None
            hs, _ = self.s_gru(s_norm)
            hs = self.drop(hs)
        else:
            hs = None

        u_prev = torch.zeros(B, Tt, Cc, device=u_norm.device, dtype=u_norm.dtype)
        u_prev[:, 1:] = u_norm[:, :-1]
        if hs is not None:
            t_in = torch.cat([u_prev, hs], dim=2)
        else:
            t_in = u_prev
        ht, _ = self.t_gru(t_in)
        ht = self.drop(ht)

        ht_flat = ht.reshape(B * Tt, self.hidden_t)
        state = torch.zeros(B * Tt, self.hidden_c, device=u_norm.device,
                            dtype=u_norm.dtype)
        prev = torch.zeros(B * Tt, 1, device=u_norm.device, dtype=u_norm.dtype)
        outs = []
        u_flat = u_norm.reshape(B * Tt, Cc)
        for c in range(Cc):
            inp = torch.cat([ht_flat, prev], dim=1)
            state = self.c_cell(inp, state)
            outs.append(state)
            prev = u_flat[:, c:c + 1]
        hc = torch.stack(outs, dim=1).reshape(B, Tt, Cc, self.hidden_c)
        hc = self.drop(hc)
        out = self.head(hc)
        mu = out[..., :self.k]
        log_sigma = out[..., self.k:2 * self.k].clamp(-8.0, 4.0)
        logits = out[..., 2 * self.k:]
        return mu, log_sigma, logits
