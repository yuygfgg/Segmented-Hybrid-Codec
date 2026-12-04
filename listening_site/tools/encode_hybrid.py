"""Encode the archived reference for each listening excerpt using automatic routing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "listening_site" / "media"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "codec.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    env = os.environ.copy()
    if args.device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    options = ["--device", args.device, "--config", str(args.config.resolve())]
    clips = args.clips or [c["id"] for c in json.loads((MEDIA / "baselines.json").read_text())["clips"]]
    for clip in clips:
        folder = MEDIA / clip
        print(f"Encoding {clip}", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            tmp = Path(tmp)
            stream = tmp / "hybrid.shc"
            report = tmp / "encode.json"
            audio = tmp / "hybrid.flac"
            subprocess.run([sys.executable, "-m", "segmented_hybrid.encode", folder / "ref.flac",
                            stream, "--mode", "auto", *options, "--json-out", report],
                           cwd=ROOT, env=env, check=True)
            subprocess.run([sys.executable, "-m", "segmented_hybrid.decode", stream, audio,
                            *options], cwd=ROOT, env=env, check=True)
            info = json.loads(report.read_text())
            result = {key: info[key] for key in
                      ("sample_rate", "total_samples", "segments", "kbps", "total_bytes")}
            result["mode"] = "auto"
            report.write_text(json.dumps(result, indent=2) + "\n")
            for file in (stream, audio, report):
                file.replace(folder / ("hybrid.json" if file == report else file.name))
            print(f"Ready {clip}: {info['modes']} {info['kbps']:.2f} kb/s", flush=True)


if __name__ == "__main__":
    main()
