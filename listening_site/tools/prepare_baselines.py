"""Prepare the reference and listening baselines from testdata.7z."""

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf


SITE = Path(__file__).resolve().parents[1]
TRACKS = {
    "clip04": ("Truths, Ironies, The Secret Lyrics", "Merami · Foreground Eclipse", "摇滚人声"),
    "clip00": ("Horizon", "Nhato Remix · Amateras Records", "电子器乐"),
    "clip01": ("AURORA", "IRON ATTACK!", "摇滚"),
    "clip05": ("恋愛サーキュレーション", "Melodic Taste", "管弦改编"),
    "clip07": ("Who feat. IA", "Spacelectro", "Electronic vocals"),
}
ARCHIVE_FILES = ("ref.flac", "spectrostream_16kbps.flac", "same_int8.flac",
                 "encodec_2x12kbps.flac")


def make_opus(reference, opus, preview):
    common = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    subprocess.run([*common, "-i", str(reference), "-map_metadata", "-1",
                    "-c:a", "libopus", "-application", "audio", "-b:a", "36k",
                    "-vbr", "off", str(opus)], check=True)
    subprocess.run([*common, "-i", str(opus), "-map_metadata", "-1",
                    "-c:a", "flac", "-sample_fmt", "s32", str(preview)], check=True)


def prepare(archive, site):
    media = site / "media"
    clips = []
    members = ["testdata/manifest.csv", *(
        f"testdata/{clip}/{file}" for clip in TRACKS for file in ARCHIVE_FILES
    )]
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        subprocess.run(["7z", "x", "-y", f"-o{staging}", str(archive), *members],
                       check=True, stdout=subprocess.DEVNULL)
        source = staging / "testdata"
        with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = {row["clip"]: row for row in csv.DictReader(f)}

        for clip, (title, artist, genre) in TRACKS.items():
            root = source / clip
            info = sf.info(root / "ref.flac")
            duration = info.frames / info.samplerate
            opus = root / "36k.opus"
            make_opus(root / "ref.flac", opus, root / "opus.flac")
            entries = [
                ("ref", "参考原声", "ref.flac", None, "reference", None),
                ("spectrostream", "SpectroStream", "spectrostream_16kbps.flac",
                 16, "nominal", None),
                ("same", "SAME-L INT8", "same_int8.flac",
                 float(rows[clip]["same_l_kbps"]), "manifest", None),
                ("encodec", "EnCodec · 2 × 12 kb/s", "encodec_2x12kbps.flac",
                 24, "nominal", None),
                ("opus", "Opus", "opus.flac", None, "container", opus.stat().st_size),
            ]

            out = media / clip
            out.mkdir(parents=True, exist_ok=True)
            variants = []
            for key, label, file, kbps, rate_source, encoded_bytes in entries:
                content = root / file
                variant_info = sf.info(content)
                if (info.frames, info.samplerate, info.channels) != (
                        variant_info.frames, variant_info.samplerate, variant_info.channels):
                    raise ValueError(f"{clip}/{file} has a different audio timeline")
                dest = out / f"{key}.flac"
                # Replace atomically so clients can continue reading the previous file.
                with tempfile.NamedTemporaryFile(dir=out, delete=False) as new_file:
                    with content.open("rb") as old_file:
                        shutil.copyfileobj(old_file, new_file)
                new_path = Path(new_file.name)
                new_path.chmod(0o644)
                new_path.replace(dest)
                if encoded_bytes is not None:
                    kbps = encoded_bytes * 8 / (duration * 1000)
                variants.append({
                    "id": key, "label": label, "src": dest.relative_to(site).as_posix(),
                    "kbps": kbps, "rateSource": rate_source, "encodedBytes": encoded_bytes,
                })
            clips.append({"id": clip, "title": title, "artist": artist, "genre": genre,
                          "duration": duration, "sampleRate": info.samplerate,
                          "channels": info.channels, "variants": variants})
    (media / "baselines.json").write_text(
        json.dumps({"clips": clips}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=SITE.parent / "testdata.7z")
    ap.add_argument("--site", type=Path, default=SITE)
    args = ap.parse_args()
    prepare(args.archive.resolve(), args.site.resolve())


if __name__ == "__main__":
    main()
