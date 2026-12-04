"""Leap Xe stem separation for the singing encoder."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import read_audio

VOC_MODEL = "roformer-model-bs-roformer-leap-xe-vocals-by-pcunwa"
INST_MODEL = "roformer-model-bs-roformer-leap-xe-instrumental-by-pcunwa"


def _run(model: str, inputs: Path, outputs: Path, command: str,
         cache_dir: Path | None, device: str) -> None:
    try:
        from bs_roformer.download import ensure_model_assets
    except ModuleNotFoundError as exc:
        if exc.name not in ("bs_roformer", "bs_roformer.download"):
            raise
        # The configured CLI may live in a separate Python environment.
        args = ["--model", model]
    else:
        weights, config = ensure_model_assets(model, models_dir=cache_dir)
        # Leap Xe's analysis chunk must be a multiple of its 512-sample hop.
        local_config = outputs.parent / f"{model}.yaml"
        yaml = config.read_text(encoding="utf-8")
        local_config.write_text(yaml.replace("chunk_size: 881559", "chunk_size: 881152"),
                                encoding="utf-8")
        args = ["--model_path", str(weights), "--config_path", str(local_config)]
    proc = subprocess.run([command, *args, "--input_folder", str(inputs),
                           "--store_dir", str(outputs), "--device", device,
                           "--output_format", "wav_float32"], text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"{model} separation failed\n{proc.stdout[-3000:]}{proc.stderr[-3000:]}")


def _read_stems(vocals: Path, instrumental: Path) -> tuple[np.ndarray, np.ndarray]:
    v, vsr = sf.read(vocals, always_2d=True, dtype="float32")
    i, isr = sf.read(instrumental, always_2d=True, dtype="float32")
    if vsr != 44100 or isr != 44100 or v.shape[1] != 2 or i.shape[1] != 2:
        raise ValueError("stems must be 44.1 kHz stereo")
    n = min(len(v), len(i))
    return v[:n], i[:n]


def separate(input_wav: Path, out_dir: Path,
             vocals_path: Path | None = None,
             instrumental_path: Path | None = None,
             dedicated_instrumental: bool = False,
             command: str = "bs-roformer-infer",
             cache_dir: Path | None = None, device: str = "cuda"
             ) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned 44.1 kHz vocals and accompaniment for a recording."""
    if vocals_path is not None and instrumental_path is not None:
        return _read_stems(vocals_path, instrumental_path)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        inputs = Path(tmp) / "inputs"
        inputs.mkdir()
        mix, sr = read_audio(input_wav, 44100)
        sf.write(inputs / "track.wav", mix, sr, subtype="PCM_24")
        vocals = Path(tmp) / "vocals"
        _run(VOC_MODEL, inputs, vocals, command, cache_dir, device)
        accompaniment = vocals / "track_instrumental.wav"
        if dedicated_instrumental:
            inst = Path(tmp) / "instrumental"
            _run(INST_MODEL, inputs, inst, command, cache_dir, device)
            accompaniment = inst / "track_other.wav"
        return _read_stems(vocals / "track_vocals.wav", accompaniment)
