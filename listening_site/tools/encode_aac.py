"""Encode stereo AAC comparisons against each clip's complete SHC file size."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import soundfile as sf

from segmented_hybrid.config import ModelPaths

SITE = Path(__file__).resolve().parents[1]
CODECS = {"xhe": "xHE-AAC · FDK", "hev2": "HE-AAC v2 · FDK"}


def encode_at_rate(ffmpeg, codec, reference, bitrate, output):
    common = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", reference,
              "-map", "0:a:0", "-map_metadata", "-1", "-b:a", str(bitrate)]
    if codec == "xhe":
        common += ["-c:a", "libfdk_xhe_aac"]
        subprocess.run([*common, "-pass", "1", "-f", "null", "-"], cwd=output.parent, check=True)
        options = ["-pass", "2"]
    else:
        options = ["-c:a", "libfdk_aac", "-profile:a", "aac_he_v2"]
    subprocess.run([*common, *options, output], cwd=output.parent, check=True)


def match_size(ffmpeg, codec, reference, target, duration, staging):
    # Search encoder inputs around the container rate. xHE has discrete rate
    # steps, so the closest file can lie on either side of the target.
    target_bps = 8 * target / duration
    low, high = round(.75 * target_bps), round(1.25 * target_bps)
    trial = staging / "trial.m4a"
    best = staging / f"{codec}.m4a"
    best_error = float("inf")
    best_bps = None
    while low <= high:
        bps = (low + high) // 2
        encode_at_rate(ffmpeg, codec, reference, bps, trial)
        delta = trial.stat().st_size - target
        if abs(delta) < best_error:
            trial.replace(best)
            best_error, best_bps = abs(delta), bps
        if delta == 0:
            break
        if delta > 0:
            high = bps - 1
        else:
            low = bps + 1
    return best, best_bps


def encode_clip(ffmpeg, folder):
    reference = folder / "ref.flac"
    info = sf.info(reference)
    target = (folder / "hybrid.shc").stat().st_size
    variants = []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp)
        for codec, label in CODECS.items():
            stream, bps = match_size(ffmpeg, codec, reference, target, info.duration, staging)
            preview = staging / f"{codec}.flac"
            # FFmpeg's native HE decoder matches the edit list produced by its
            # FDK HE encoder. FDK decoding of that M4A can start ~20 ms early.
            decoder = (["-c:a", "libfdk_aac", "-drc_level", "-2"] if codec == "xhe"
                       else ["-c:a", "aac", "-drc_scale", "0"])
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", *decoder,
                            "-i", stream, "-map", "0:a:0", "-map_metadata", "-1",
                            "-c:a", "flac", "-sample_fmt", "s32", preview], check=True)
            decoded = sf.info(preview)
            if (decoded.frames, decoded.samplerate, decoded.channels) != (info.frames, info.samplerate, info.channels):
                raise ValueError(f"{folder.name}/{codec}: AAC decode differs from the reference timeline")
            size = stream.stat().st_size
            variants.append({"id": codec, "label": label, "encoderBps": bps, "encodedBytes": size})
            print(f"{folder.name} {label}: {size} bytes, {size - target:+d} vs SHC", flush=True)
        report = staging / "aac.json"
        report.write_text(json.dumps({"hybridBytes": target, "variants": variants},
                                     indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for codec in CODECS:
            for suffix in ("m4a", "flac"):
                file = staging / f"{codec}.{suffix}"
                file.replace(folder / file.name)
        report.replace(folder / report.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SITE.parent / "codec.json")
    parser.add_argument("--ffmpeg", help="Override the FFmpeg executable in the codec config")
    parser.add_argument("clips", nargs="*", help="Clip IDs, defaults to all prepared excerpts")
    args = parser.parse_args()
    command = args.ffmpeg or str(ModelPaths.from_json(args.config).ffmpeg)
    binary = shutil.which(command)
    if not binary:
        parser.error(f"FFmpeg not found: {command}")
    media = SITE / "media"
    clips = args.clips or [c["id"] for c in json.loads((media / "baselines.json").read_text())["clips"]]
    for clip in clips:
        encode_clip(Path(binary).resolve(), media / clip)


if __name__ == "__main__":
    main()
