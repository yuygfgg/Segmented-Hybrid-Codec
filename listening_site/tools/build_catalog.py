"""Measure the decoded audio and write the offline listening page's catalog."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf

SITE = Path(__file__).resolve().parents[1]
MEDIA = SITE / "media"


def si_sdr(reference, decoded):
    r = reference - reference.mean(axis=0)
    y = decoded - decoded.mean(axis=0)
    target = r * ((y * r).sum(axis=0) / (r ** 2).sum(axis=0))
    error_energy = np.maximum(((y - target) ** 2).sum(axis=0), 1e-24)
    return float((10 * np.log10((target ** 2).sum(axis=0) / error_energy)).mean())


def add_hybrid(clip):
    cid = clip["id"]
    folder = MEDIA / cid
    info = json.loads((folder / "hybrid.json").read_text())
    size = (folder / "hybrid.shc").stat().st_size
    if (size != info["total_bytes"] or info["sample_rate"] != clip["sampleRate"]
            or info["total_samples"] != round(clip["duration"] * clip["sampleRate"])):
        raise ValueError(f"{cid}: SHC size or timeline differs from the encode report")
    clip["variants"].insert(1, {
        "id": "hybrid", "label": "Ours", "src": f"media/{cid}/hybrid.flac",
        "kbps": size * 8 / clip["duration"] / 1000, "rateSource": "container",
        "encodedBytes": size,
    })
    segments = info["segments"]
    boundaries = [0]
    boundaries.extend((a["audio_end"] + b["audio_start"]) / 2
                      for a, b in zip(segments, segments[1:]))
    boundaries.append(info["total_samples"])
    clip["route"] = [
        {"start": start / info["sample_rate"], "end": end / info["sample_rate"], "mode": segment["mode"]}
        for start, end, segment in zip(boundaries, boundaries[1:], segments)
    ]


def add_aac(clip):
    folder = MEDIA / clip["id"]
    report = json.loads((folder / "aac.json").read_text())
    if report["hybridBytes"] != (folder / "hybrid.shc").stat().st_size:
        raise ValueError(f"{folder.name}: SHC size changed, rerun encode_aac")
    variants = []
    for record in report["variants"]:
        stream = folder / (record["id"] + ".m4a")
        size = stream.stat().st_size
        if size != record["encodedBytes"]:
            raise ValueError(f"{stream}: size differs from the AAC encode report")
        variants.append({
            **record, "src": stream.with_suffix(".flac").relative_to(SITE).as_posix(),
            "bitstream": stream.relative_to(SITE).as_posix(), "rateSource": "container",
            "kbps": 8 * size / clip["duration"] / 1000,
            "deltaKbps": 8 * (size - report["hybridBytes"]) / clip["duration"] / 1000,
        })
    # Older baseline manifests also list the archived 22 kb/s AAC previews.
    local_ids = {v["id"] for v in variants}
    clip["variants"] = [v for v in clip["variants"] if v["id"] not in local_ids]
    clip["variants"][2:2] = variants


def measure(clip):
    ref, sample_rate = sf.read(MEDIA / clip["id"] / "ref.flac", always_2d=True)
    meter = pyloudnorm.Meter(sample_rate)
    clip.pop("spectrumColor", None)  # Older manifests include a thumbnail color.
    for variant in clip["variants"]:
        path = SITE / variant["src"]
        x, rate = sf.read(path, always_2d=True)
        if rate != sample_rate or x.shape != ref.shape or not np.isfinite(x).all():
            raise ValueError(f"Incompatible listening file {path}")
        variant["lufs"] = round(float(meter.integrated_loudness(x)), 2)
        variant["siSdr"] = None if variant["id"] == "ref" else round(si_sdr(ref, x), 2)
    clip["matchLufs"] = min(v["lufs"] for v in clip["variants"])


def main():
    catalog = json.loads((MEDIA / "baselines.json").read_text())
    for clip in catalog["clips"]:
        if clip["title"] == "恋愛サーキュレーション":
            clip["title"] = "Renai Circulation"
        for variant in clip["variants"]:
            if variant["id"] == "ref":
                variant["label"] = "Reference"
            elif variant["id"] == "encodec":
                variant["label"] = "EnCodec (dual mono)"
        add_hybrid(clip)
        add_aac(clip)
        measure(clip)
    data = json.dumps(catalog, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=MEDIA, delete=False) as output:
        staging = Path(output.name)
        output.write(f"window.LISTENING_CATALOG = {data};\n")
    staging.chmod(0o644)
    staging.replace(MEDIA / "catalog.js")
    print("Wrote listening catalog", flush=True)


if __name__ == "__main__":
    main()
