# Segmented Hybrid Codec

A file-based, lossy stereo music codec. It switches coding paths at singing boundaries and decodes both paths to 48 kHz stereo. Files use the `.shc` extension.

| Segment | Encoder | Decoder |
| --- | --- | --- |
| Singing | Leap Xe separates vocals and accompaniment. Two-pass xHE-AAC encodes the vocals at 16 kb/s. SpectroStream encodes the accompaniment. | Add the two decoded stems. |
| Non-singing | SAME-L and SpectroStream each encode the full mix. | Combine the SAME-L low band and SpectroStream high band at 4 kHz. |

EfficientAT selects the path automatically. The encoder verifies that the entropy streams reproduce the SAME-L quantizer indices and SpectroStream code grid exactly. Adjacent segments overlap for one second by default. A 100 ms edge guard on each codec run produces silence at the outer ends of the file.

## Run from source

From the checkout, use a Python 3.11 or 3.12 environment with Git and install the inference dependencies. The example commands run from the checkout.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[inference]'
```

The default device for PyTorch inference is CUDA. For GPU acceleration in SpectroStream, install the JAX build for the CUDA version on your machine. For CPU inference, pass `--device cpu` and set `JAX_PLATFORMS=cpu`. [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)

Singing segments also need an FFmpeg executable with the `libfdk_xhe_aac` encoder and `libfdk_aac` decoder. Check an existing binary or follow the [FFmpeg build instructions](docs/ffmpeg.md).

```bash
ffmpeg -hide_banner -encoders | grep -w libfdk_xhe_aac
ffmpeg -hide_banner -decoders | grep -w libfdk_aac
```

## Get the models

Copy the example config to the checkout root. Its model paths are relative to the config file. The following layout matches the example.

```bash
cp examples/codec_config.example.json codec.json
hf download stabilityai/SAME-L model_config.json model.safetensors --local-dir models/SAME-L
hf download google/magenta-realtime-2 --include 'resources/spectrostream/*.safetensors' --local-dir models/magenta
mkdir -p models/SpectroStream
mv models/magenta/resources/spectrostream/*.safetensors models/SpectroStream/
```

The SpectroStream directory must contain `encoder.safetensors`, `decoder.safetensors` and `quantizer.safetensors`. Set `ffmpeg` in the JSON to your executable path if it is installed outside `PATH`. EfficientAT and the Leap Xe separator fetch their own weights on first use. The checkout includes the trained SAME-L entropy model, its predictor and normalization values, and the SpectroStream rank table. [SAME-L weights](https://huggingface.co/stabilityai/SAME-L) · [Magenta RealTime 2 weights](https://huggingface.co/google/magenta-realtime-2) · [SpectroStream file layout](https://github.com/magenta/magenta-realtime/blob/main/docs/models.md)

## Encode and decode

```bash
python -m segmented_hybrid.encode input.wav output.shc --config codec.json
python -m segmented_hybrid.decode output.shc decoded.wav --config codec.json
```

The decoder reads segment routing from the file. SAME-L uses neural range coding and SpectroStream uses rank coding. Both sides must use the same model weights and entropy assets.

| Option | Purpose |
| --- | --- |
| `--mode singing` or `--mode non_singing` | Encode the entire track on one path and skip classification. |
| `--stems-vocals vox.wav --stems-instrumental inst.wav` | Use aligned 44.1 kHz stereo stems at the original mix level in place of separation. |
| `--reference input.wav` | Report correlation, SNR and SI-SDR after decoding. |
| `--json-out report.json` | Write machine-readable encode or decode statistics. |

### Python

```python
from segmented_hybrid.codec import SegmentedHybridCodec
from segmented_hybrid.config import ModelPaths

codec = SegmentedHybridCodec(ModelPaths.from_json("codec.json"))
encoded = codec.encode_file("input.wav", "output.shc")
decoded = codec.decode_file("output.shc", "decoded.wav")
print(f'{encoded["kbps"]:.2f} kb/s')
```

## Implementation

- [Bitstream and signal path](docs/format.md)
- [Build the entropy assets and train a compatible model](docs/training.md)
- [SpectroStream JAX implementation from Magenta RealTime](https://github.com/magenta/magenta-realtime/blob/main/magenta_rt/jax/spectrostream.py) and its [Apache 2.0 license](segmented_hybrid/vendor/LICENSE-Apache-2.0)

Run the transport and model-asset tests from the checkout with `python -m unittest discover -s tests`. They generate their inputs and use the included entropy assets. Installing PyTorch also enables the neural entropy round-trip test.

## Listening comparison

Open the [listening page](listening_site/index.html) and choose the included `listening_site/media` folder, or run `python listening_site/serve.py` and open the address it prints. Select a song and press 1–8 to switch versions at the same playback position.
