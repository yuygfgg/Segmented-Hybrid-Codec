#!/usr/bin/env python3
"""Extract SpectroStream 64x10-bit code grids for entropy-model training.

Modes:
  train: JSONL rows with source_path/source_start/album; writes
         OUT/train/train_XXX.npy + index.json
  eval:  JSON list of {"id", "path"}; writes OUT/codes/<id>.npy

Example:
  python -m segmented_hybrid.training.extract_spectrostream_codes \
    --mode train --manifest data/segments_train.jsonl \
    --out data/st_codes --model-dir /models/SpectroStream --n 2000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..audio import fit_length, read_audio
from ..spectrostream import SpectroStreamCodec

SR = 48000


def load_48k(path: Path, start_s: float = 0.0, seconds: float = 20.0) -> np.ndarray:
    x, _ = read_audio(path, SR, start_s=start_s, seconds=seconds)
    return fit_length(x, round(seconds * SR))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-manifest", type=Path, default=None,
                    help="clip manifest whose albums should be excluded")
    args = ap.parse_args()

    model = SpectroStreamCodec(args.model_dir)
    exclude = set()
    if args.exclude_manifest:
        for c in json.loads(args.exclude_manifest.read_text(encoding="utf-8")):
            if "album" in c:
                exclude.add(str(c["album"]))

    if args.mode == "train":
        rows = [json.loads(line) for line in
                args.manifest.read_text(encoding="utf-8").splitlines() if line]
        rng = np.random.default_rng(args.seed)
        rng.shuffle(rows)
        seen = set()
        picked = []
        for r in rows:
            if r.get("album") in exclude:
                continue
            key = r.get("track_id") or r.get("source_path")
            if key in seen:
                continue
            seen.add(key)
            picked.append(r)
            if len(picked) >= args.n:
                break
        out = args.out / "train"
        out.mkdir(parents=True, exist_ok=True)
        meta = []
        for i, r in enumerate(picked):
            x = load_48k(Path(r["source_path"]),
                         float(r.get("source_start", 0.0)), args.seconds)
            codes = model.encode(x)
            arr = codes.astype(np.uint16)
            name = f"train_{i:03d}"
            np.save(out / f"{name}.npy", arr)
            meta.append({"id": name, "source_path": r["source_path"],
                         "source_start": r.get("source_start", 0.0),
                         "shape": list(arr.shape)})
            print(f"{name} {arr.shape}", flush=True)
        (out / "index.json").write_text(json.dumps({"items": meta}, indent=2),
                                        encoding="utf-8")
    else:
        clips = json.loads(args.manifest.read_text(encoding="utf-8"))
        out = args.out / "codes"
        out.mkdir(parents=True, exist_ok=True)
        meta = []
        for c in clips:
            x = load_48k(Path(c["path"]), 0.0,
                         float(c.get("seconds", args.seconds)))
            codes = model.encode(x)
            arr = codes.astype(np.uint16)
            np.save(out / f"{c['id']}.npy", arr)
            meta.append({"clip": c["id"], "shape": list(arr.shape),
                         "frames": int(arr.shape[0])})
            print(f"{c['id']} {arr.shape}", flush=True)
        (args.out / "index.json").write_text(
            json.dumps({"codec": "SpectroStream", "bit_width": 10,
                        "items": meta}, indent=2), encoding="utf-8")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
