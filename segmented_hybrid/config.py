"""Model locations used by the encoder and decoder."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class ModelPaths:
    same_l_config: Path
    same_l_weights: Path
    st_model_dir: Path
    st_rank_asset: Path = ASSETS / "st_rank16.npz"
    same_qres_asset: Path = ASSETS / "same_qres.npz"
    same_neural_ckpt: Path = ASSETS / "same_entropy.pt"
    same_neural_norm: Path = ASSETS / "same_entropy_norm.json"
    ffmpeg: Path = Path("ffmpeg")
    bs_roformer: str = "bs-roformer-infer"

    @classmethod
    def from_json(cls, path: Path | str) -> "ModelPaths":
        """Resolve relative model and executable paths beside the JSON file."""
        path = Path(path).resolve()
        options = json.loads(path.read_text(encoding="utf-8"))
        for key, value in options.items():
            if key in ("ffmpeg", "bs_roformer") and os.sep not in value:
                # Allow both a sibling executable and a command on PATH.
                if not (path.parent / value).is_file():
                    if key == "ffmpeg":
                        options[key] = Path(value)
                    continue
            resolved = path.parent / Path(value).expanduser()
            options[key] = str(resolved) if key == "bs_roformer" else resolved
        return cls(**options)
