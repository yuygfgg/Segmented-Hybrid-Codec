import math
import torch


def resample(waveform, orig_freq, new_freq, lowpass_filter_width=64, rolloff=0.99,
             resampling_method="sinc_interp_hann", beta=None, dtype=None):
    if orig_freq == new_freq:
        return waveform
    import numpy as np
    from scipy.signal import resample_poly
    g = math.gcd(int(orig_freq), int(new_freq))
    up, down = int(new_freq) // g, int(orig_freq) // g
    x = waveform.detach().cpu().float().numpy()
    y = resample_poly(x, up, down, axis=-1)
    return torch.from_numpy(y.astype(np.float32)).to(waveform.device)
