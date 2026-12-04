#!/usr/bin/env python3
"""Train the SAME-L lifted-coefficient entropy model (AR(1) + neural correction).

Usage:
  python -m segmented_hybrid.training.train_same_qres \
    --data-dir /data/same_qres --out /models/same_qres --epochs 150

The dataset is produced by ``prepare_pairs.py`` and ``prepare_qres.py``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..lossless.neural_model import ConditionalModel
from .same_qres_model import C, T, load_data, nll_bits


def ar1_base(u_norm, idx):
    x = u_norm[idx, :-1, :]
    y = u_norm[idx, 1:, :]
    xm = x.mean(dim=(0, 1))
    ym = y.mean(dim=(0, 1))
    cov = ((x - xm) * (y - ym)).mean(dim=(0, 1))
    var = ((x - xm) ** 2).mean(dim=(0, 1))
    a = torch.where(var > 1e-12, cov / var.clamp(min=1e-12), torch.ones_like(var))
    b = ym - a * xm
    m0 = torch.zeros_like(u_norm)
    m0[:, 1:, :] = a[None, None, :] * u_norm[:, :-1, :] + b[None, None, :]
    r = u_norm - m0
    std = r[idx].std(dim=(0, 1)).clamp(min=1e-4)
    return a, b, m0, torch.log(std)


def batch_bits(model, u, s, m0, u_mean, u_std, base_ls):
    device = u_mean.device
    u = u.to(device)
    mu_r, ls_r, logits = model((u.float() - u_mean) / u_std, s.to(device))
    mu = m0.to(device).unsqueeze(-1) + mu_r
    log_sigma = base_ls[None, None, :, None] + ls_r
    return nll_bits(u, u_mean, u_std, mu, log_sigma, logits)


def evaluate(model, u, s, u_mean, u_std, m0, base_ls, batch=8):
    model.eval()
    total = 0.0
    n = 0
    with torch.inference_mode():
        for i in range(0, u.shape[0], batch):
            batch_slice = slice(i, i + batch)
            bits = batch_bits(model, u[batch_slice], s[batch_slice], m0[batch_slice],
                              u_mean, u_std, base_ls)
            total += float(bits.sum())
            n += bits.numel()
    return total / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--use-s", action="store_true", default=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--hidden-s", type=int, default=128)
    ap.add_argument("--hidden-t", type=int, default=192)
    ap.add_argument("--hidden-c", type=int, default=128)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--val-clips", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="res_qres_s")
    ap.add_argument("--all-train", action="store_true")
    ap.add_argument("--s-in", type=int, default=256)
    ap.add_argument("--data-suffix", type=str, default="_qres")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    u_tr, u_te, sn_tr, sn_te, u_mean, u_std = load_data(
        args.data_dir, args.data_suffix)
    K = u_tr.shape[0]
    val_n = args.val_clips if not args.all_train else 0
    if not 0 <= val_n < K:
        ap.error("--val-clips must leave at least one training clip")
    perm = torch.randperm(K, generator=torch.Generator().manual_seed(123))
    val_idx = perm[:val_n].tolist()
    tr_idx = perm[val_n:].tolist()
    print(f"train {len(tr_idx)} val {val_idx} test {u_te.shape[0]} "
          f"use_s={args.use_s}", flush=True)

    un_tr = (u_tr.float() - u_mean) / u_std
    un_te = (u_te.float() - u_mean) / u_std
    a, b, m0_tr, base_ls = ar1_base(un_tr, tr_idx)
    m0_te = torch.zeros_like(un_te)
    m0_te[:, 1:, :] = a[None, None, :] * un_te[:, :-1, :] + b[None, None, :]

    architecture = {key: getattr(args, key) for key in
                    ("hidden_s", "hidden_t", "hidden_c", "k", "use_s", "dropout", "s_in")}
    model = ConditionalModel(**architecture).to(args.device)
    u_mean = u_mean.to(args.device)
    u_std = u_std.to(args.device)
    base_ls = base_ls.to(args.device)
    with torch.no_grad():
        model.head.bias.zero_()
        model.head.bias[args.k:2 * args.k] = 0.0
        model.head.bias[2 * args.k:] = 0.0
        model.head.bias[2 * args.k] = 3.0
    nparam = sum(p.numel() for p in model.parameters())
    print(f"parameters {nparam/1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr * 0.02)
    best_val = float("inf")
    best_state = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tr_idx))
        total = 0.0
        n = 0
        for bi in range(0, len(order), 8):
            idx = [tr_idx[j] for j in order[bi:bi + 8]]
            bits = batch_bits(model, u_tr[idx], sn_tr[idx], m0_tr[idx], u_mean, u_std, base_ls)
            loss = bits.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(bits.detach().sum())
            n += bits.numel()
        sched.step()
        if val_n and (ep % 10 == 0 or ep == args.epochs):
            val = evaluate(model, u_tr[val_idx], sn_tr[val_idx],
                           u_mean, u_std, m0_tr[val_idx], base_ls)
            if val < best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            print(f"ep {ep:3d} train {total/n:.4f} val {val:.4f} "
                  f"best {best_val:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{time.time()-t0:.1f}s", flush=True)
        elif ep % 20 == 0:
            print(f"ep {ep:3d} train {total/n:.4f} "
                  f"{time.time()-t0:.1f}s", flush=True)

    if best_state is not None and not args.all_train:
        model.load_state_dict(best_state)
    test = evaluate(model, u_te, sn_te, u_mean, u_std, m0_te, base_ls)
    train_final = evaluate(model, u_tr[tr_idx], sn_tr[tr_idx], u_mean, u_std,
                           m0_tr[tr_idx], base_ls)
    print(f"FINAL train {train_final:.4f} test {test:.4f} bits/symbol "
          f"({test*C*T/20/1000:.3f} kbps payload)", flush=True)

    ckpt = args.out / f"model_{args.tag}.pt"
    torch.save({"state_dict": model.state_dict(), "args": architecture,
                "a": a, "b": b, "base_ls": base_ls,
                "test_bits": test, "val_bits": best_val if val_n else None}, ckpt)
    (args.out / f"result_{args.tag}.json").write_text(json.dumps({
        "args": {k: str(v) if isinstance(v, Path) else v
                 for k, v in vars(args).items()},
        "test_bits": test, "train_bits": train_final, "val_bits": best_val if val_n else None,
        "parameters": nparam,
        "test_kbps_payload": test * C * T / 20 / 1000,
    }, indent=2), encoding="utf-8")
    print("saved", ckpt, flush=True)


if __name__ == "__main__":
    main()
