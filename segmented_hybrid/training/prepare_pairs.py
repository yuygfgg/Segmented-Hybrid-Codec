"""Pair SAME-L quantized latents with time-aligned SpectroStream embeddings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..audio import fit_length, read_audio
from ..lossless.spectrostream_rank import load_embedding
from ..same_l import SR, SameL
from ..spectrostream import align_latent_to_same, sum_codevectors

SECONDS = 20


def prepare_split(items, code_dir, model, embedding, seed, destination):
    qs, lows, steps, aligned = [], [], [], []
    for i, (name, source, start) in enumerate(items):
        x, _ = read_audio(source, SR, start_s=start, seconds=SECONDS)
        q, lo, step = model.encode_native(fit_length(x, SECONDS * SR), seed + i)
        codes = np.load(code_dir / f"{name}.npy")
        if codes.shape != (501, 64) or q.shape != (216, 256):
            raise ValueError(f"{name} needs 20 seconds of codes for both models")
        latent = sum_codevectors(codes, embedding)
        aligned.append(align_latent_to_same(latent, len(q), SECONDS))
        qs.append(q)
        lows.append(lo)
        steps.append(step)
        print(f"{name} q{q.shape}", flush=True)
    if not qs:
        raise ValueError(f"empty split for {destination}")
    s = np.stack(aligned)
    np.savez_compressed(destination, q=np.stack(qs), lo=np.stack(lows),
                        step=np.stack(steps), s=s.astype(np.float16))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--st-codes", type=Path, required=True)
    ap.add_argument("--clip-manifest", type=Path, required=True)
    ap.add_argument("--same-l-config", type=Path, required=True)
    ap.add_argument("--same-l-weights", type=Path, required=True)
    ap.add_argument("--st-model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-test", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train_dir = args.st_codes / "train"
    train = json.loads((train_dir / "index.json").read_text(encoding="utf-8"))["items"]
    clips = json.loads(args.clip_manifest.read_text(encoding="utf-8"))
    train_items = [(r["id"], r["source_path"], r.get("source_start", 0.0))
                   for r in train[:args.limit_train or None]]
    eval_items = [(r["id"], r["path"], 0.0) for r in clips[:args.limit_test or None]]
    model = SameL(args.same_l_config, args.same_l_weights, args.device)
    emb = load_embedding(args.st_model_dir)
    s = prepare_split(train_items, train_dir, model, emb, 1000, args.out / "data_train.npz")
    norm = {"s_mean": s.mean(axis=(0, 1), dtype=np.float64).tolist(),
            "s_std": s.std(axis=(0, 1), dtype=np.float64).clip(min=1e-6).tolist()}
    (args.out / "norm.json").write_text(json.dumps(norm), encoding="utf-8")
    prepare_split(eval_items, args.st_codes / "codes", model, emb, 2000, args.out / "data_test.npz")


if __name__ == "__main__":
    main()
