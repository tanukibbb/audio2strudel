"""Drum detection: find kick / snare / hat hits and snap them to the 16-step grid.

How it works (in plain words): the percussive part of the song is split into frequency
bands. A *kick* is a sudden jump of low-frequency energy that dies away quickly. A *snare*
is a jump in both the mid "body" and the noisy upper-mid band. A *hat* is a jump in the
very high band. Each jump is placed on the nearest 16th-note step.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from .analysis import HOP, SR, STEPS_PER_BAR, Grid, log_stft

# (low Hz, high Hz) bands
KICK_BAND = (30, 100)
SNARE_BODY = (150, 450)
SNARE_NOISE = (1800, 6000)
HAT_BAND = (7000, 11000)


def _band_level(S: np.ndarray, freqs: np.ndarray, band) -> np.ndarray:
    return S[(freqs >= band[0]) & (freqs < band[1])].sum(axis=0)


def _rise(level: np.ndarray, sr: int = SR) -> np.ndarray:
    """How much the band level jumps up just after each frame (peak of next ~45 ms minus the
    average of the previous ~35 ms)."""
    n_after = int(0.045 * sr / HOP)
    n_before = int(0.035 * sr / HOP)
    # forward-looking max
    fwd = maximum_filter1d(level, size=n_after, origin=-(n_after // 2))
    # mean of the n_before frames before each frame (shifted right by one frame)
    mean_b = uniform_filter1d(level, size=n_before, origin=(n_before - 1) // 2)
    mean_b = np.concatenate([mean_b[:1], mean_b[:-1]])
    return np.maximum(fwd - mean_b, 0)


def _refine(level: np.ndarray, p: int, sr: int = SR) -> int:
    """Move a detected peak to the frame where the band level climbs the fastest nearby
    (that is where the hit really starts)."""
    n = int(0.045 * sr / HOP)
    lo, hi = max(p - n, 2), min(p + n + 1, len(level))
    if hi <= lo:
        return p
    d = level[lo:hi] - level[lo - 2:hi - 2]
    return lo + int(np.argmax(d))


def _norm(env: np.ndarray) -> np.ndarray:
    ref = np.percentile(env, 99.0)
    return env / ref if ref > 1e-9 else np.zeros_like(env)


def detect_drums(y_perc: np.ndarray, seg_start: float, grid: Grid, sr: int = SR,
                 sensitivity: float = 1.0) -> dict[str, list[int]]:
    """Return {'kick': [global step, ...], 'snare': [...], 'hat': [...]}.

    `y_perc` is percussive audio whose first sample is at time `seg_start` (same time base
    as grid.t0). Steps count from the start of bar 1 (step 0).
    """
    S, freqs = log_stft(y_perc, sr)
    low = _band_level(S, freqs, KICK_BAND)
    body = _band_level(S, freqs, SNARE_BODY)
    noise = _band_level(S, freqs, SNARE_NOISE)
    hat = _band_level(S, freqs, HAT_BAND)
    r_low, r_body, r_noise, r_hat = (_rise(x, sr) for x in (low, body, noise, hat))
    n_low, n_body, n_noise, n_hat = (_norm(x) for x in (r_low, r_body, r_noise, r_hat))

    wait = max(2, int(0.07 * sr / HOP))
    s = max(sensitivity, 0.05)

    def peaks(env, thr):
        p, _ = find_peaks(env, height=thr / s, distance=wait)
        return p

    # --- kick: strong low-band jump that decays (a sustained bass note does not)
    kick_frames = []
    for p in peaks(n_low, 0.30):
        a = low[p:p + int(0.05 * sr / HOP) + 1].max()
        i0, i1 = p + int(0.12 * sr / HOP), p + int(0.20 * sr / HOP)
        late = low[i0:i1].mean() if i1 < len(low) else 0.0
        if late < 0.6 * a:
            kick_frames.append(_refine(low + body, p, sr))
    # --- snare: body AND noise band both jump (noise much more than a kick/hat would give)
    snare_score = np.minimum(n_noise / 0.6, 1.0) * np.minimum(n_body / 0.12, 1.0)
    snare_frames = [_refine(noise, int(p), sr) for p in peaks(snare_score, 0.9)]
    # --- hat: top band jump
    hat_frames = [_refine(hat, int(p), sr) for p in peaks(n_hat, 0.22)]

    total_steps = grid.nbars * STEPS_PER_BAR
    out: dict[str, list[int]] = {}
    for name, frames in (("kick", kick_frames), ("snare", snare_frames), ("hat", hat_frames)):
        steps = set()
        for f in frames:
            st = grid.step_of(seg_start + f * HOP / sr)
            if 0 <= st < total_steps:
                steps.add(st)
        out[name] = sorted(steps)
    return out
