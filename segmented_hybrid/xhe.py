"""xHE-AAC 16 kbps vocal codec via FFmpeg and libfdk-xhe-aac.

FFmpeg produces M4A; the public chunk format is raw access units + ASC
(``xhe_raw.py``) to avoid the MP4 sample table.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .constants import SAMPLE_RATE, XHE_BITRATE
from .xhe_raw import build_m4a, extract_m4a, pack_blob, unpack_blob

# Two-pass xHE-AAC with DRC disabled decodes about 0.19 dB above the input.
# This is a codec-side calibration, not transmitted side information.
XHE_DECODE_GAIN = 0.979


class XheAac:
    def __init__(self, ffmpeg: Path, bitrate: int = XHE_BITRATE):
        binary = shutil.which(str(ffmpeg))
        self.bitrate = int(bitrate)
        if binary is None:
            raise FileNotFoundError(
                f"FFmpeg executable {ffmpeg!s} missing (requires libfdk-xhe-aac)")
        self.ffmpeg = Path(binary).resolve()

    def _run(self, cmd: list[str], cwd: Path) -> None:
        p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
        if p.returncode != 0:
            raise RuntimeError("ffmpeg failed:\n" + " ".join(cmd) +
                               "\n" + p.stdout[-4000:] + p.stderr[-4000:])

    def encode(self, x: np.ndarray, workdir: Path | None = None) -> bytes:
        x = np.asarray(x, dtype=np.float32)
        own = workdir is None
        wd = Path(tempfile.mkdtemp(prefix="xhe_enc_")) if own else Path(workdir).resolve()
        wd.mkdir(parents=True, exist_ok=True)
        try:
            wav = wd / "in.wav"
            m4a = wd / "out.m4a"
            sf.write(wav, x, SAMPLE_RATE, subtype="PCM_16")
            for f in (m4a, wd / "ffmpeg2pass-0.log"):
                if f.exists():
                    f.unlink()
            base = [str(self.ffmpeg), "-hide_banner", "-loglevel", "error",
                    "-y", "-i", str(wav), "-c:a", "libfdk_xhe_aac",
                    "-b:a", str(self.bitrate), "-ar", "48000", "-ac", "2"]
            self._run(base + ["-pass", "1", "-f", "null", "-"], wd)
            self._run(base + ["-pass", "2", str(m4a)], wd)
            data = m4a.read_bytes()
            try:
                return pack_blob(extract_m4a(data))
            except Exception as exc:  # pragma: no cover - layout fallback
                import warnings
                warnings.warn(f"xHE raw extraction failed, storing M4A: {exc}")
                return data
        finally:
            if own:
                shutil.rmtree(wd, ignore_errors=True)

    def decode(self, data: bytes, n_samples: int,
               workdir: Path | None = None) -> np.ndarray:
        own = workdir is None
        wd = Path(tempfile.mkdtemp(prefix="xhe_dec_")) if own else Path(workdir).resolve()
        wd.mkdir(parents=True, exist_ok=True)
        try:
            m4a = wd / "in.m4a"
            wav = wd / "out.wav"
            if data[:3] == b"XH1":
                info = unpack_blob(data)
                m4a.write_bytes(build_m4a(info, n_samples))
            else:
                m4a.write_bytes(data)
            self._run([str(self.ffmpeg), "-hide_banner", "-loglevel", "error",
                       "-y", "-c:a", "libfdk_aac", "-drc_level", "-2",
                       "-i", str(m4a), "-ar", "48000", "-ac", "2",
                       "-c:a", "pcm_s16le", str(wav)], wd)
            y, sr = sf.read(wav, always_2d=True, dtype="float32")
            assert sr == SAMPLE_RATE
            if len(y) < n_samples:
                y = np.pad(y, ((0, n_samples - len(y)), (0, 0)))
            y = y[:n_samples] * XHE_DECODE_GAIN
            return np.ascontiguousarray(y, dtype=np.float32)
        finally:
            if own:
                shutil.rmtree(wd, ignore_errors=True)
