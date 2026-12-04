"""Decode a segmented-hybrid container back to 48 kHz stereo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .audio import (apply_codec_guard, corr, fade_weights, mix_bands,
                    read_audio, si_sdr_db, snr_db, write_audio)
from .backends import CodecBackends
from .config import ModelPaths
from .container import read_container
from .constants import SAMPLE_RATE


class SegmentedHybridDecoder(CodecBackends):
    def decode_file(self, input_path: Path, output_path: Path,
                    reference: Path | None = None,
                    listen_gain: float | None = None) -> dict:
        header, chunks = read_container(input_path)
        if header.get("version") != 1 or header.get("sample_rate") != SAMPLE_RATE:
            raise ValueError("unsupported SHC version or sample rate")
        n = int(header["total_samples"])
        guard = int(round(float(header.get("codec_guard_s", 0.1)) * SAMPLE_RATE))
        out = np.zeros((n, 2), dtype=np.float32)
        seg_info = []
        for s in header["segments"]:
            a, b = int(s["audio_start"]), int(s["audio_end"])
            nseg = b - a
            ch = s["chunks"]
            codes = self.rank.decode(chunks[ch["st"]], self.st.embedding,
                                     expected_t=s.get("st_frames"))
            st_audio = self.st.decode(codes, nseg)
            if s["mode"] == "singing":
                seg_audio = self.xhe.decode(chunks[ch["xhe"]], nseg) + st_audio
            elif s["mode"] == "non_singing":
                latent = self.st.latent(codes)
                from .spectrostream import align_latent_to_same
                s_aligned = align_latent_to_same(
                    latent, int(s["same_frames"]), nseg / SAMPLE_RATE)
                same_blob = chunks[ch["same"]]
                q, lo, step = self.qres.decode_with_side(same_blob, s_aligned)
                same_audio = self.same.decode(q, lo, step, nseg)
                seg_audio = mix_bands(same_audio, st_audio)
            else:
                raise ValueError(f"unknown segment mode {s['mode']!r}")
            seg_audio = apply_codec_guard(seg_audio, guard)
            w = fade_weights(nseg, int(s["fade_in"]), int(s["fade_out"]))
            out[a:b] += seg_audio * w[:, None]
            seg_info.append({
                "mode": s["mode"], "start": a, "end": b,
                "duration_s": nseg / SAMPLE_RATE,
                "fade_in": s["fade_in"], "fade_out": s["fade_out"],
            })

        out *= float(header.get("output_gain", 1.0)) / float(header["input_gain"])
        if listen_gain is not None:
            out *= float(listen_gain)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".flac":
            peak = float(np.abs(out).max())
            if peak > 0.999:
                out = out * (0.999 / peak)
            write_audio(output_path, out, SAMPLE_RATE, subtype="PCM_24")
        else:
            write_audio(output_path, out, SAMPLE_RATE, subtype="FLOAT")
        info = {
            "input": str(input_path), "output": str(output_path),
            "segments": seg_info,
            "output_peak": float(np.abs(out).max()),
            "output_rms": float(np.sqrt(np.mean(out.astype(np.float64) ** 2))),
        }
        if reference is not None:
            ref, _ = read_audio(reference)
            m = min(len(ref), len(out))
            info.update({
                "si_sdr_db": si_sdr_db(ref[:m], out[:m]),
                "snr_db": snr_db(ref[:m], out[:m]),
                "corr": corr(ref[:m], out[:m]),
            })
        return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--config", type=Path, required=True,
                    help="JSON file with explicit model paths")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--listen-gain", type=float, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    dec = SegmentedHybridDecoder(ModelPaths.from_json(args.config),
                                 device=args.device)
    info = dec.decode_file(Path(args.input), Path(args.output),
                           args.reference, args.listen_gain)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
