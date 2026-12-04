# SHC version 1

An SHC file contains a UTF-8 JSON header and binary chunks. Integers in the outer container are little-endian. Chunks appear consecutively in the order given by `chunk_lengths`.

| Field | Encoding |
| --- | --- |
| Magic | Four ASCII bytes `SHC1` |
| Header length | Unsigned 32-bit byte count |
| Header | JSON object of that length |
| Payload | Concatenated chunks |

The header records the sample rate, total stereo sample frames, input and output gain, and an ordered list of segments. Each segment specifies its mode, half-open sample interval `[audio_start, audio_end)`, fades in sample frames, latent frame counts, and zero-based chunk indices. Each mode uses a SpectroStream chunk plus one other chunk.

| Chunk prefix | Contents |
| --- | --- |
| `STR1` | SpectroStream grid with 64 codebooks at 25 Hz. The first 16 layers use geometry-ranked rANS. The remaining indices use 10 bits each. |
| `XH1` | xHE-AAC AudioSpecificConfig, sample sizes, timing entries and raw access units. The decoder rebuilds an M4A for FFmpeg. The decoder also accepts an M4A directly. |
| `SQN2` | SAME-L indices predicted from the preceding frame and aligned SpectroStream latent. Integer lifting decorrelates the residuals. A conditional mixture-of-logistics model drives a binary range coder over integers from −8192 to 8191. |

The SAME-L chunk carries per-channel integer residual means and binary16 quantizer offsets and steps. Rank coding orders each codebook by squared Euclidean distance, breaking ties by code index. Probability tables, model weights and normalization values are external to the bitstream. Changing any of them requires matching decoder configuration.

This decoder accepts `SQN2` for SAME-L. To read a legacy `SQ01` file, use a decoder from before the static coder was removed.

## Signal path

The encoder reads stereo audio at 48 kHz, duplicating mono and selecting the first two channels of multichannel input. It attenuates peaks above 0.98 before analysis. EfficientAT scores singing on two-second windows at half-second intervals. Hysteresis and minimum segment lengths select the coding mode.

The singing decoder sums the xHE-AAC vocals and SpectroStream accompaniment. The non-singing decoder resamples SAME-L from 44.1 kHz and sums its low-pass signal with the complementary high-pass SpectroStream signal. Both filters use the same 1025-tap FIR.

Each segment has a silent guard on both ends. Adjacent segments overlap and are mixed with complementary squared-sine and squared-cosine weights. After overlap-add, the decoder scales the file by `output_gain / input_gain`. The default encoder selects the output gain from a preview decode with peak headroom.
