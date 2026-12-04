"""Load each model on first use and reuse it across segments."""
from __future__ import annotations

from functools import cached_property

from .config import ModelPaths
from .lossless.spectrostream_rank import RankCodec
from .xhe import XheAac


class CodecBackends:
    def __init__(self, models: ModelPaths, device: str = "cuda"):
        self.models = models
        self.device = device

    @cached_property
    def same(self):
        from .same_l import SameL
        return SameL(self.models.same_l_config, self.models.same_l_weights, self.device)

    @cached_property
    def st(self):
        from .spectrostream import SpectroStreamCodec
        return SpectroStreamCodec(self.models.st_model_dir)

    @cached_property
    def rank(self):
        return RankCodec.load(self.models.st_rank_asset)

    @cached_property
    def qres(self):
        from .lossless.same_qres_neural import NeuralQresCodec
        return NeuralQresCodec(self.models.same_qres_asset, self.models.same_neural_ckpt,
                               self.models.same_neural_norm)

    @cached_property
    def xhe(self):
        return XheAac(self.models.ffmpeg)
