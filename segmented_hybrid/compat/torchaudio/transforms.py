import torch
from . import functional


class Resample(torch.nn.Module):
    def __init__(self, orig_freq=16000, new_freq=16000, resampling_method="sinc_interp_hann",
                 lowpass_filter_width=64, rolloff=0.99, beta=None, dtype=None):
        super().__init__()
        self.orig_freq = int(orig_freq)
        self.new_freq = int(new_freq)

    def forward(self, waveform):
        return functional.resample(waveform, self.orig_freq, self.new_freq)
