"""Encode a track with the segmented singing / non-singing hybrid."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from contextlib import nullcontext
from functools import cached_property
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import (apply_codec_guard, fit_length, peak_normalize, read_audio,
                    resample, mix_bands)
from .backends import CodecBackends
from .config import ModelPaths
from .container import write_container
from .constants import (CODEC_GUARD_S, CROSSFADE_S, CROSSOVER_HZ,
                    CROSSOVER_WIDTH_HZ, SAMPLE_RATE, XHE_BITRATE)
from .separation import separate


def plan_timeline(segments: list[dict], n: int, crossfade_s: float) -> list[dict]:
    """Extend adjacent segments by half a crossfade so they overlap by xfade."""
    xf = int(round(crossfade_s * SAMPLE_RATE))
    out = []
    for i, s in enumerate(segments):
        start = int(s["start"])
        end = int(s["end"])
        first = i == 0
        last = i == len(segments) - 1
        audio_start = 0 if first else max(0, start - xf // 2)
        audio_end = n if last else min(n, end + xf // 2)
        out.append({
            **s,
            "audio_start": int(audio_start),
            "audio_end": int(audio_end),
            "fade_in": 0 if first else xf,
            "fade_out": 0 if last else xf,
        })
    return out


class SegmentedHybridEncoder(CodecBackends):
    def __init__(self, models: ModelPaths, device: str = "cuda",
                 use_efficientat: bool = True):
        super().__init__(models, device)
        self.use_efficientat = use_efficientat

    @cached_property
    def segmenter(self):
        from .segmenter import EfficientATSegmenter
        return EfficientATSegmenter(device=self.device)

    def encode_file(self, input_path: Path, output_path: Path,
                    mode: str = "auto", stems_vocals: Path | None = None,
                    stems_instrumental: Path | None = None,
                    crossfade_s: float = CROSSFADE_S,
                    workdir: Path | None = None,
                    normalize_output: bool = True,
                    dedicated_instrumental: bool = False,
                    verify_lossless: bool = True,
                    codec_guard_s: float = CODEC_GUARD_S) -> dict:
        if mode not in ("auto", "singing", "non_singing"):
            raise ValueError(f"unknown encoding mode {mode!r}")
        if (stems_vocals is None) != (stems_instrumental is None):
            raise ValueError("supply both vocals and instrumental stems")
        if crossfade_s < 0 or codec_guard_s < 0:
            raise ValueError("crossfade and codec guard must be nonnegative")
        t0 = time.time()
        x48, _ = read_audio(input_path)
        n = len(x48)
        if n == 0:
            raise ValueError("empty input audio")
        x48, input_gain = peak_normalize(x48)

        if mode == "auto" and self.use_efficientat:
            segments = self.segmenter.segment(x48)
        else:
            segments = [{"mode": "singing" if mode == "auto" else mode, "start": 0, "end": n,
                         "duration_s": n / SAMPLE_RATE, "score": 0.0}]
        timeline = plan_timeline(segments, n, crossfade_s)
        need_singing = any(s["mode"] == "singing" for s in timeline)

        voc48 = inst48 = None
        if need_singing:
            workspace = (tempfile.TemporaryDirectory(prefix="hybrid_sep_") if workdir is None
                         else nullcontext(Path(workdir) / "separation"))
            with workspace as tmp:
                Path(tmp).mkdir(parents=True, exist_ok=True)
                src = Path(tmp) / "input48.wav"
                sf.write(src, x48, SAMPLE_RATE, subtype="PCM_24")
                v44, i44 = separate(src, Path(tmp), stems_vocals, stems_instrumental,
                                    dedicated_instrumental, command=self.models.bs_roformer,
                                    device=self.device)
            if stems_vocals is not None:
                v44 *= input_gain
                i44 *= input_gain
            voc48 = resample(fit_length(v44, int(round(n * 44100 / 48000))),
                             44100, 48000)
            inst48 = resample(fit_length(i44, int(round(n * 44100 / 48000))),
                              44100, 48000)
            voc48 = fit_length(voc48, n)
            inst48 = fit_length(inst48, n)

        guard = int(round(codec_guard_s * SAMPLE_RATE))
        chunks: list[bytes] = []
        seg_headers = []
        preview_peak = 0.0
        for s in timeline:
            a, b = s["audio_start"], s["audio_end"]
            seg = x48[a:b]
            nseg = len(seg)
            singing = s["mode"] == "singing"
            codes = self.st.encode(inst48[a:b] if singing else seg)
            info = {"mode": s["mode"], "audio_start": a, "audio_end": b,
                    "fade_in": s["fade_in"], "fade_out": s["fade_out"],
                    "st_frames": len(codes)}
            if singing:
                kind = "xhe"
                payload = self.xhe.encode(voc48[a:b])
            else:
                from .spectrostream import align_latent_to_same
                kind = "same"
                q, lo, step = self.same.encode(seg)
                info["same_frames"] = len(q)
                aligned = align_latent_to_same(self.st.latent(codes), len(q), nseg / SAMPLE_RATE)
                payload = self.qres.encode_with_side(q, aligned, lo, step)
                if verify_lossless:
                    restored, _, _ = self.qres.decode_with_side(payload, aligned)
                    if not np.array_equal(q, restored):
                        raise RuntimeError("SAME-L indices failed lossless verification")

            grid = self.rank.encode(codes, self.st.embedding)
            if verify_lossless:
                restored = self.rank.decode(grid, self.st.embedding, expected_t=len(codes))
                if not np.array_equal(codes, restored):
                    raise RuntimeError("SpectroStream indices failed lossless verification")
            info["chunks"] = {kind: len(chunks), "st": len(chunks) + 1}
            chunks.extend((payload, grid))
            if normalize_output:
                st_audio = self.st.decode(codes, nseg)
                if singing:
                    preview = self.xhe.decode(payload, nseg) + st_audio
                else:
                    preview = mix_bands(self.same.decode(q, lo, step, nseg), st_audio)
                guarded = apply_codec_guard(preview, guard)
                preview_peak = max(preview_peak, float(np.abs(guarded).max()))
            seg_headers.append(info)

        output_gain = 1.0
        if normalize_output and preview_peak > 0:
            output_gain = min(1.0, 0.98 * float(input_gain) / (preview_peak * 1.05))
        header = {
            "format": "segmented-hybrid",
            "version": 1,
            "sample_rate": SAMPLE_RATE,
            "total_samples": int(n),
            "input_gain": float(input_gain),
            "output_gain": float(output_gain),
            "crossover_hz": CROSSOVER_HZ,
            "crossover_width_hz": CROSSOVER_WIDTH_HZ,
            "crossfade_s": float(crossfade_s),
            "xhe_bitrate": XHE_BITRATE,
            "st_rank_layers": int(self.rank.n_layers),
            "same_entropy": "neural",
            "codec_guard_s": float(codec_guard_s),
            "segments": seg_headers,
            "assets_version": 1,
        }
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_container(output_path, header, chunks)
        total_bytes = output_path.stat().st_size
        header["encode_seconds"] = time.time() - t0
        header["total_bytes"] = total_bytes
        header["kbps"] = total_bytes * 8 / (n / SAMPLE_RATE) / 1000
        header["modes"] = [s["mode"] for s in seg_headers]
        header["preview_peak"] = float(preview_peak)
        return header


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--config", type=Path, required=True,
                    help="JSON file with explicit model paths")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mode", choices=["auto", "singing", "non_singing"],
                    default="auto")
    ap.add_argument("--no-efficientat", action="store_true")
    ap.add_argument("--stems-vocals", type=Path, default=None)
    ap.add_argument("--stems-instrumental", type=Path, default=None)
    ap.add_argument("--crossfade", type=float, default=CROSSFADE_S)
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--no-output-normalize", action="store_true")
    ap.add_argument("--dedicated-instrumental", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--codec-guard", type=float, default=CODEC_GUARD_S)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    models = ModelPaths.from_json(args.config)
    enc = SegmentedHybridEncoder(models, device=args.device,
                                 use_efficientat=not args.no_efficientat)
    info = enc.encode_file(Path(args.input), Path(args.output), mode=args.mode,
                           stems_vocals=args.stems_vocals,
                           stems_instrumental=args.stems_instrumental,
                           crossfade_s=args.crossfade, workdir=args.workdir,
                           normalize_output=not args.no_output_normalize,
                           dedicated_instrumental=args.dedicated_instrumental,
                           verify_lossless=not args.skip_verify,
                           codec_guard_s=args.codec_guard)
    keys = ("modes", "total_bytes", "kbps", "encode_seconds",
            "output_gain", "preview_peak")
    out = {k: info[k] for k in keys}
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
