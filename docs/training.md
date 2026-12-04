# Entropy training

The package includes a working set of entropy assets. Follow this procedure to build a new set for your own material. Use the source audio models from the installation guide and the inference dependencies. SAME-L feature extraction and neural entropy training default to CUDA and accept `--device cpu`.

## Extract paired features

Create a JSONL file with one candidate training excerpt per line. Each row needs a `source_path` and can specify `source_start` in seconds, `track_id` and `album`. Create a separate JSON array of evaluation clips, each with an `id` and `path`. Use 20-second excerpts. Audio paths are resolved from the working directory. Supply disjoint tracks for the two splits.

```json
{"source_path": "/audio/train/song.wav", "source_start": 30.0}
```

```json
[{"id": "eval01", "path": "/audio/evaluation/track.wav"}]
```

Extract the code grids for both splits. The training index records the source and start time needed to match each grid with SAME-L.

```bash
python -m segmented_hybrid.training.extract_spectrostream_codes --mode train \
  --manifest train.jsonl --out data/codes --model-dir models/SpectroStream --n 800
python -m segmented_hybrid.training.extract_spectrostream_codes --mode eval \
  --manifest eval.json --out data/codes --model-dir models/SpectroStream
python -m segmented_hybrid.training.prepare_pairs --st-codes data/codes \
  --clip-manifest eval.json --same-l-config models/SAME-L/model_config.json \
  --same-l-weights models/SAME-L/model.safetensors --st-model-dir models/SpectroStream \
  --out data/pairs
```

## Fit predictors and tables

The preparation step fits a ridge predictor for the SAME-L indices, selects an integer lifting transform and writes the lifted coefficients and normalization statistics. It uses the evaluation split to score candidate lifting thresholds. The asset builder collects the fitted SAME-L predictor and lifting coefficients into `same_qres.npz`. It estimates the SpectroStream rank frequencies from 30 training grids by default. Set `--st-train-n` to a smaller count if needed.

```bash
python -m segmented_hybrid.training.prepare_qres --data-dir data/pairs --out data/residuals
python -m segmented_hybrid.training.build_assets --st-train-codes data/codes/train \
  --st-model-dir models/SpectroStream --same-qres-data data/residuals --out models/entropy
python -m segmented_hybrid.training.train_same_qres --data-dir data/residuals \
  --out models/entropy --epochs 150 --val-clips 80 --tag music
```

The training command reserves 80 clips for validation in this example. Choose a smaller `--val-clips` for a smaller split. To use your fitted assets, set these overrides in the JSON config on both encoder and decoder.

| Config field | File |
| --- | --- |
| `st_rank_asset` | `models/entropy/st_rank16.npz` |
| `same_qres_asset` | `models/entropy/same_qres.npz` |
| `same_neural_norm` | `data/residuals/norm_qres.json` |
| `same_neural_ckpt` | `models/entropy/model_music.pt` |
