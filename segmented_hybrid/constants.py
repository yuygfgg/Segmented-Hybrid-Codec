"""Codec constants.  Model locations are supplied by the caller."""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SAMPLE_RATE = 48000
CROSSOVER_HZ = 4000
CROSSOVER_WIDTH_HZ = 500
CROSSFADE_S = 1.0
XHE_BITRATE = 16000
ST_FRAME = 1920
CODEC_GUARD_S = 0.1
