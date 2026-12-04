"""EfficientAT-based singing / non-singing segmentation."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .constants import SAMPLE_RATE

SINGING_LABELS = (
    "Singing", "Male singing", "Female singing", "Child singing",
    "Synthetic singing", "Choir", "Vocal music", "Rapping", "Song",
)


class EfficientATSegmenter:
    def __init__(self, model_id: str = "mn10", device: str = "auto",
                 window_s: float = 2.0, hop_s: float = 0.5,
                 high: float = 0.015, low: float = 0.008,
                 min_on_s: float = 0.5, min_off_s: float = 0.5,
                 min_segment_s: float = 2.0,
                 singing_onset_guard_s: float = 1.0):
        self.model_id = model_id
        self.device = device
        self.window_s = window_s
        self.hop_s = hop_s
        self.high = high
        self.low = low
        self.min_on_s = min_on_s
        self.min_off_s = min_off_s
        self.min_segment_s = min_segment_s
        self.singing_onset_guard_s = singing_onset_guard_s
        self._session = None
        self._label_idx = None

    def _load(self):
        if self._session is None:
            from efficientat_infer import EfficientATSession
            self._session = EfficientATSession(self.model_id, device=self.device)
            self._session.load()
            labels = list(self._session._labels) if hasattr(self._session, "_labels") \
                else None
            # EfficientATSession exposes labels on results; fetch once with a
            # silent probe if the private field is absent.
            if labels is None:
                probe = self._session.infer(
                    np.zeros(int(self.window_s * 32000), dtype=np.float32),
                    sample_rate=32000, pad_to_seconds=self.window_s)
                labels = list(probe.labels)
            self._label_idx = [labels.index(x) for x in SINGING_LABELS
                               if x in labels]

    def window_scores(self, x48: np.ndarray) -> list[tuple[float, float]]:
        self._load()
        mono = np.asarray(x48, dtype=np.float32).mean(axis=1)
        n = len(mono)
        win = int(round(self.window_s * SAMPLE_RATE))
        hop = max(1, int(round(self.hop_s * SAMPLE_RATE)))
        starts = list(range(0, max(1, n - win + 1), hop))
        if not starts or starts[0] != 0:
            starts.insert(0, 0)
        out = []
        for st in starts:
            seg = mono[st:st + win]
            # EfficientAT was trained on 10 s clips; always right-pad shorter
            # analysis windows to 10 s.
            result = self._session.infer(
                seg, sample_rate=SAMPLE_RATE, pad_to_seconds=10.0)
            score = float(result.scores[self._label_idx].max())
            center = st + len(seg) / 2.0
            out.append((center / SAMPLE_RATE, score))
        return out

    def _hysteresis(self, scores: np.ndarray, step_s: float) -> np.ndarray:
        on_steps = max(1, int(round(self.min_on_s / step_s)))
        off_steps = max(1, int(round(self.min_off_s / step_s)))
        labels = np.zeros(len(scores), dtype=np.int8)
        state = False
        run_on = 0
        run_off = 0
        for i, s in enumerate(scores):
            if not state:
                if s > self.high:
                    run_on += 1
                else:
                    run_on = 0
                if run_on >= on_steps:
                    state = True
                    labels[max(0, i - on_steps + 1):i + 1] = 1
                    run_off = 0
            else:
                if s < self.low:
                    run_off += 1
                else:
                    run_off = 0
                if run_off >= off_steps:
                    state = False
                    labels[max(0, i - off_steps + 1):i + 1] = 0
                    run_on = 0
            labels[i] = 1 if state else 0
        return labels

    def segment(self, x48: np.ndarray, mode: str = "auto") -> list[dict]:
        n = len(x48)
        if mode in ("singing", "non_singing"):
            return [{"mode": mode, "start": 0, "end": n,
                     "duration_s": n / SAMPLE_RATE, "score": 0.0}]

        windows = self.window_scores(x48)
        centers = np.array([w[0] for w in windows], dtype=np.float64)
        vals = np.array([w[1] for w in windows], dtype=np.float64)
        t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
        scores = np.interp(t, centers, vals, left=vals[0], right=vals[-1])
        step_s = 0.01
        grid_n = int(np.ceil(n / (SAMPLE_RATE * step_s)))
        grid_scores = np.interp(np.arange(grid_n) * step_s, t, scores)
        grid_scores = median_filter(grid_scores, size=max(1, int(round(0.5 / step_s))),
                                    mode="nearest")
        labels = self._hysteresis(grid_scores, step_s)

        segments = []
        start = 0
        cur = int(labels[0])
        for i in range(1, grid_n):
            v = int(labels[i])
            if v != cur:
                segments.append((start, i, cur))
                start = i
                cur = v
        segments.append((start, grid_n, cur))

        min_frames = max(1, int(round(self.min_segment_s / step_s)))
        # Merge too-short segments into the longest / previous neighbour.
        changed = True
        while changed and len(segments) > 1:
            changed = False
            for j, (s, e, lab) in enumerate(segments):
                if e - s >= min_frames:
                    continue
                if j > 0:
                    ps, _pe, plab = segments[j - 1]
                    segments[j - 1] = (ps, e, plab)
                else:
                    _ns, ne, nlab = segments[j + 1]
                    segments[j + 1] = (s, ne, nlab)
                del segments[j]
                changed = True
                break

        # Make singing onsets earlier by ~1 s: a late onset would cut the first
        # vocal notes, while a late offset merely over-uses the (cheaper)
        # singing path for a moment.  Moving non-singing -> singing boundaries
        # earlier is the safe direction.
        guard = int(round(self.singing_onset_guard_s / step_s))
        if guard > 0:
            for j in range(1, len(segments)):
                ps, pe, plab = segments[j - 1]
                s, e, lab = segments[j]
                if lab == 1 and plab == 0:
                    ns = max(ps + max(1, min_frames // 2), s - guard)
                    segments[j - 1] = (ps, ns, 0)
                    segments[j] = (ns, e, 1)

        out = []
        for s, e, lab in segments:
            a = int(round(s * step_s * SAMPLE_RATE))
            b = int(round(e * step_s * SAMPLE_RATE))
            a = max(0, min(n, a))
            b = max(a + 1, min(n, b))
            gs = max(0, min(grid_n - 1, s))
            ge = max(gs + 1, min(grid_n, e))
            out.append({
                "mode": "singing" if lab else "non_singing",
                "start": a, "end": b,
                "duration_s": (b - a) / SAMPLE_RATE,
                "score": float(grid_scores[gs:ge].mean()),
            })
        return out
