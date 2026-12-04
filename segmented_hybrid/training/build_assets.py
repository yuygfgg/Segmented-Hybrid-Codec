"""Collect SAME-L predictor parameters and fit the SpectroStream rank tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..lossless.spectrostream_rank import (build_assets as build_st,
                                           load_embedding)


def write_same_predictor(data_dir: Path, output: Path) -> dict:
    with np.load(data_dir / "qres_predictor.npz") as predictor:
        params = {key: predictor[key].astype(np.float32)
                  for key in ("W", "U", "qm", "qs", "sm", "ss")}
    with np.load(data_dir / "qres_transform.npz") as transform:
        for key in ("i", "j", "k1", "k2", "k3"):
            params[f"rot_{key}"] = transform[key]
    np.savez_compressed(output, **params)
    return {"pca_components": params["U"].shape[1], "rotations": len(params["rot_i"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--st-train-codes", type=Path, required=True,
                    help="directory containing train_XXX.npy")
    ap.add_argument("--st-model-dir", type=Path, required=True)
    ap.add_argument("--same-qres-data", type=Path, required=True,
                    help="directory containing qres_predictor.npz and qres_transform.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--st-train-n", type=int, default=30)
    ap.add_argument("--rank-layers", type=int, default=16)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = np.stack([
        np.load(args.st_train_codes / f"train_{i:03d}.npy").astype(np.int64)
        for i in range(args.st_train_n)
    ])
    st_meta = build_st(train, load_embedding(args.st_model_dir),
                       args.out / f"st_rank{args.rank_layers}.npz", rank_layers=args.rank_layers)
    same_meta = write_same_predictor(args.same_qres_data, args.out / "same_qres.npz")
    meta = {"st_rank": st_meta, "same_qres": same_meta}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2),
                                        encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
