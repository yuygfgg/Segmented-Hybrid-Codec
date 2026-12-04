#!/usr/bin/env python3
"""Fit the SAME-L qres predictor + integer lifting transform.

Input:  out of prepare_pairs.py (data_train.npz, data_test.npz)
Output: data_train_qres.npz, data_test_qres.npz, qres_predictor.npz,
        qres_transform.npz, norm_qres.json, qres_results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..lossless.lifting import (fit_ar1, fit_jacobi, forward, inverse,
                                residual_ar1, cross_entropy_values)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--npc", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=1000.0)
    ap.add_argument("--thresholds", nargs="+", type=float,
                    default=[50.0, 100.0, 200.0, 400.0])
    ap.add_argument("--sweeps", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out or args.data_dir)
    out.mkdir(parents=True, exist_ok=True)

    tr = np.load(args.data_dir / "data_train.npz")
    te = np.load(args.data_dir / "data_test.npz")
    q = tr["q"].astype(np.float64)
    qte = te["q"].astype(np.float64)
    s = tr["s"].astype(np.float64)
    ste = te["s"].astype(np.float64)
    K, Tt, Cc = q.shape
    Kte = qte.shape[0]

    qm = q.mean(axis=(0, 1))
    qs = q.std(axis=(0, 1)).clip(min=1e-6)
    sm = s.mean(axis=(0, 1))
    ss = s.std(axis=(0, 1)).clip(min=1e-6)
    qn = (q - qm) / qs
    qne = (qte - qm) / qs
    sn = (s - sm) / ss
    sne = (ste - sm) / ss

    X = sn.reshape(-1, Cc)
    Xc = X - X.mean(axis=0)
    cov = Xc.T @ Xc / len(Xc)
    ev, U = np.linalg.eigh(cov)
    U = U[:, ::-1][:, :args.npc]
    pc = sn @ U
    pce = sne @ U

    Ftr = np.concatenate([qn[:, :-1, :], pc[:, :-1, :],
                          np.ones((K, Tt - 1, 1))], axis=2).reshape(
        -1, Cc + args.npc + 1)
    Ytr = qn[:, 1:, :].reshape(-1, Cc)
    A = Ftr.T @ Ftr + args.alpha * np.eye(Ftr.shape[1])
    W = np.linalg.solve(A, Ftr.T @ Ytr)

    def predict(qseq, pcseq):
        F = np.concatenate([qseq[:, :-1, :], pcseq[:, :-1, :],
                            np.ones((qseq.shape[0], Tt - 1, 1))], axis=2)
        P = (F.reshape(-1, F.shape[2]) @ W).reshape(qseq.shape[0], Tt - 1, Cc)
        pred = np.zeros((qseq.shape[0], Tt, Cc))
        pred[:, 1:] = P * qs[None, None, :] + qm[None, None, :]
        return pred

    pred_tr = predict(qn, pc)
    pred_te = predict(qne, pce)
    qres_tr = np.rint(q - np.rint(pred_tr)).astype(np.int16)
    qres_te = np.rint(qte - np.rint(pred_te)).astype(np.int16)
    print(f"qres var ratio test {qres_te.var() / qte.var():.4f}", flush=True)

    results = []
    best = None
    for th in args.thresholds:
        mean = np.rint(qres_tr.astype(np.float64).mean(axis=1, keepdims=True)
                       ).astype(np.int16)
        x = (qres_tr - mean).reshape(-1, Cc)
        xc = x.astype(np.float64)
        xc = xc - xc.mean(axis=0)
        covq = xc.T @ xc / len(xc)
        rots = fit_jacobi(covq, sweeps=args.sweeps, threshold=th)
        u_tr = forward((qres_tr - mean).reshape(-1, Cc), rots).reshape(K, Tt, Cc)
        rec = inverse(u_tr.reshape(-1, Cc), rots).reshape(K, Tt, Cc) + mean
        assert np.array_equal(rec, qres_tr)
        mean_te = np.rint(qres_te.astype(np.float64).mean(axis=1,
                                                          keepdims=True)
                          ).astype(np.int16)
        u_te = forward((qres_te - mean_te).reshape(-1, Cc), rots).reshape(
            Kte, Tt, Cc)
        rec_te = inverse(u_te.reshape(-1, Cc), rots).reshape(Kte, Tt, Cc) + mean_te
        assert np.array_equal(rec_te, qres_te)

        Hd = np.array([cross_entropy_values(u_tr[:, :, c], u_te[:, :, c])
                       for c in range(Cc)])
        a, b = fit_ar1(u_tr)
        e_tr = residual_ar1(u_tr, a, b)
        e_te = residual_ar1(u_te, a, b)
        Hr = np.array([cross_entropy_values(e_tr[:, :, c], e_te[:, :, c])
                       for c in range(Cc)])
        rate = ((Tt - 1) * Hr + Hd) / Tt
        Hq = np.array([cross_entropy_values(q[:, :, c], qte[:, :, c])
                       for c in range(Cc)])
        total = rate + Hq / Tt
        results.append({"threshold": th, "rotations": len(rots),
                        "direct": float(Hd.mean()), "ar1": float(rate.mean()),
                        "rate_plus_mean": float(total.mean()),
                        "kbps": float(total.mean() * Cc * Tt / 20 / 1000)})
        print(f"th {th:5.0f} rots {len(rots):5d} direct {Hd.mean():.4f} "
              f"AR1 {rate.mean():.4f} +mean {total.mean():.4f} "
              f"-> {total.mean()*Cc*Tt/20/1000:.3f} kbps", flush=True)
        if best is None or total.mean() < best["total"]:
            best = {"total": float(total.mean()), "threshold": th,
                    "rots": rots, "u_tr": u_tr, "u_te": u_te,
                    "mean_tr": mean, "mean_te": mean_te}

    u_tr, u_te = best["u_tr"], best["u_te"]
    mean_tr, mean_te = best["mean_tr"], best["mean_te"]
    um = u_tr.astype(np.float64).mean(axis=(0, 1))
    us = u_tr.astype(np.float64).std(axis=(0, 1)).clip(min=1e-6)

    np.savez_compressed(out / "data_train_qres.npz",
                        s=tr["s"], u=u_tr.astype(np.int16),
                        mean=mean_tr, q=tr["q"], qres=qres_tr,
                        lo=tr["lo"], step=tr["step"])
    np.savez_compressed(out / "data_test_qres.npz",
                        s=te["s"], u=u_te.astype(np.int16),
                        mean=mean_te, q=te["q"], qres=qres_te,
                        lo=te["lo"], step=te["step"])
    np.savez_compressed(out / "qres_predictor.npz",
                        W=W, U=U, qm=qm, qs=qs, sm=sm, ss=ss)
    np.savez_compressed(out / "qres_transform.npz",
                        i=np.array([r[0] for r in best["rots"]], dtype=np.uint8),
                        j=np.array([r[1] for r in best["rots"]], dtype=np.uint8),
                        k1=np.array([r[2] for r in best["rots"]], dtype=np.int16),
                        k2=np.array([r[3] for r in best["rots"]], dtype=np.int16),
                        k3=np.array([r[4] for r in best["rots"]], dtype=np.int16))
    norm_path = args.data_dir / "norm.json"
    norm = json.loads(norm_path.read_text(encoding="utf-8")) if norm_path.exists() else {}
    norm["u_mean"] = um.tolist()
    norm["u_std"] = us.tolist()
    (out / "norm_qres.json").write_text(json.dumps(norm, indent=2),
                                         encoding="utf-8")
    (out / "qres_results.json").write_text(json.dumps({
        "args": vars(args), "results": results,
        "best_threshold": best["threshold"],
        "best_kbps": best["total"] * Cc * Tt / 20 / 1000,
    }, indent=2, default=str), encoding="utf-8")
    print("best", best["threshold"], "kbps",
          best["total"] * Cc * Tt / 20 / 1000, flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
