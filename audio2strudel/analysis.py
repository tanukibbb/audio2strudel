"""Tempo, beat grid, downbeat and key estimation."""
from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

SR = 22050          # analysis sample rate
HOP = 128           # hop for onset envelopes (about 5.8 ms)
N_FFT = 1024
STEPS_PER_BAR = 16  # one Strudel cycle = one bar = 16 sixteenth-note steps

NOTE_NAMES_SHARP = ["c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b"]
NOTE_NAMES_FLAT = ["c", "db", "d", "eb", "e", "f", "gb", "g", "ab", "a", "bb", "b"]
PRETTY_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PRETTY_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# keys whose usual spelling uses flats (pitch class, mode)
FLAT_MAJOR = {5, 10, 3, 8, 1, 6}      # F Bb Eb Ab Db Gb
FLAT_MINOR = {2, 7, 0, 5, 10, 3}      # Dm Gm Cm Fm Bbm Ebm


@dataclass
class Key:
    tonic: int
    mode: str            # "major" or "minor"
    score: float
    alt_tonic: int
    alt_mode: str
    alt_score: float

    @property
    def use_flats(self) -> bool:
        return self.tonic in (FLAT_MAJOR if self.mode == "major" else FLAT_MINOR)

    def name(self) -> str:
        names = PRETTY_FLAT if self.use_flats else PRETTY_SHARP
        return f"{names[self.tonic]} {self.mode}"

    def alt_name(self) -> str:
        use_flats = self.alt_tonic in (FLAT_MAJOR if self.alt_mode == "major" else FLAT_MINOR)
        names = PRETTY_FLAT if use_flats else PRETTY_SHARP
        return f"{names[self.alt_tonic]} {self.alt_mode}"


@dataclass
class Grid:
    bpm: float
    t0: float            # time (s, relative to the loaded audio) of step 0 of bar 1
    step: float          # seconds per 16th step
    nbars: int
    downbeat_phase: int

    @property
    def bar_len(self) -> float:
        return self.step * STEPS_PER_BAR

    def step_of(self, t: float) -> int:
        return int(round((t - self.t0) / self.step))

    @property
    def t_end(self) -> float:
        return self.t0 + self.nbars * self.bar_len


# ---------------------------------------------------------------- spectral helpers

def log_stft(y: np.ndarray, sr: int = SR):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    return S, freqs


def band_flux(S: np.ndarray, freqs: np.ndarray, lo: float, hi: float, comp: float = 20.0) -> np.ndarray:
    """Positive spectral flux (log magnitude) summed over a frequency band."""
    idx = np.where((freqs >= lo) & (freqs < hi))[0]
    if len(idx) == 0:
        return np.zeros(S.shape[1])
    L = np.log1p(comp * S[idx])
    d = np.diff(L, axis=1, prepend=L[:, :1])
    return np.maximum(d, 0).sum(axis=0)


# ---------------------------------------------------------------- tempo

def _grid_score(env: np.ndarray, bpm: float, sr: int):
    """Best phase (in frames) and score of a beat comb at `bpm` over env."""
    pf = 60.0 / bpm * sr / HOP
    n = len(env)
    xs = np.arange(n)
    best = (-1.0, 0.0)
    for ph in np.arange(0.0, pf, 1.0):
        pts = ph + np.arange(0.0, n - 1, pf)
        off = pts + pf / 2
        off = off[off < n - 1]
        score = np.interp(pts, xs, env).mean() + 0.3 * (np.interp(off, xs, env).mean() if len(off) else 0)
        if score > best[0]:
            best = (score, ph)
    return best[0], best[1], pf


def estimate_tempo(y_perc: np.ndarray, sr: int = SR, bpm_override: float | None = None):
    """Returns (bpm, beat_times_seconds, onset_env, coarse_bpm)."""
    env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=HOP, n_fft=N_FFT)
    env = env / (np.percentile(env, 99) + 1e-9)
    if bpm_override:
        coarse = float(bpm_override)
        cands = [coarse]
    else:
        tempo = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, start_bpm=120)[0]
        coarse = float(np.atleast_1d(tempo)[0])
        while coarse < 70:
            coarse *= 2
        while coarse > 175:
            coarse /= 2
        cands = list(np.arange(coarse * 0.94, coarse * 1.06, 0.1))
    best = None
    for b in cands:
        score, ph, pf = _grid_score(env, b, sr)
        if best is None or score > best[0]:
            best = (score, b, ph, pf)
    _, bpm, ph, pf = best
    beats = (ph + np.arange(0.0, len(env) - 1, pf)) * HOP / sr
    return float(bpm), beats, env, coarse


def pick_downbeat(y_perc: np.ndarray, y_harm: np.ndarray, beats: np.ndarray, period: float,
                  sr: int = SR, shift: int = 0) -> int:
    """Which of the 4 beat positions is most likely beat 1 of the bar.
    Cue 1: kick-band (low) onsets. Cue 2: chords/harmony change."""
    S, freqs = log_stft(y_perc, sr)
    low = band_flux(S, freqs, 30, 130)
    low = low / (np.percentile(low, 99) + 1e-9)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=512)
    ctimes = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512)
    kick_s, nov_s = [], []
    for t in beats:
        fi = int(round(t * sr / HOP))
        lo, hi = max(fi - 3, 0), min(fi + 4, len(low))
        kick_s.append(low[lo:hi].max() if hi > lo else 0.0)
        a = chroma[:, (ctimes >= t - period) & (ctimes < t - 0.03)]
        b = chroma[:, (ctimes >= t + 0.03) & (ctimes < t + period)]
        if a.shape[1] and b.shape[1]:
            ca, cb = a.mean(axis=1), b.mean(axis=1)
            nov_s.append(1 - float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-9)))
        else:
            nov_s.append(0.0)

    def z(v):
        v = np.asarray(v, float)
        return (v - v.mean()) / (v.std() + 1e-9)

    score = z(kick_s) + 1.5 * z(nov_s)
    phase_scores = [score[p::4].mean() if len(score[p::4]) else -9 for p in range(4)]
    phase = int(np.argmax(phase_scores))
    return (phase + shift) % 4


def build_grid(y: np.ndarray, y_perc: np.ndarray, y_harm: np.ndarray, start_rel: float, nbars: int,
               bpm_override: float | None = None, downbeat_shift: int = 0, sr: int = SR) -> Grid:
    bpm, beats, env, coarse = estimate_tempo(y_perc, sr, bpm_override)
    period = 60.0 / bpm
    phase = pick_downbeat(y_perc, y_harm, beats, period, sr, downbeat_shift)
    # first bar start: a beat with index % 4 == phase, at or after `start_rel` (small tolerance)
    t0 = None
    for i, t in enumerate(beats):
        if i % 4 == phase and t >= start_rel - 0.25 * period:
            t0 = float(t)
            break
    if t0 is None:
        t0 = float(start_rel)
    return Grid(bpm=bpm, t0=t0, step=period / 4.0, nbars=nbars, downbeat_phase=phase)


# ---------------------------------------------------------------- key

def estimate_key(y_harm: np.ndarray, sr: int = SR) -> Key:
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=512)
    prof = chroma.mean(axis=1)
    scores = []
    for tonic in range(12):
        for mode, ks in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            r = np.corrcoef(prof, np.roll(ks, tonic))[0, 1]
            scores.append((float(r), tonic, mode))
    scores.sort(reverse=True)
    a, b = scores[0], scores[1]
    return Key(a[1], a[2], a[0], b[1], b[2], b[0])


def parse_key(text: str) -> Key:
    """Parse e.g. 'A minor', 'F# major', 'Bb'."""
    t = text.strip().replace("♯", "#").replace("♭", "b")
    parts = t.split()
    root = parts[0]
    mode = parts[1].lower() if len(parts) > 1 else "major"
    if mode in ("m", "min"):
        mode = "minor"
    if mode in ("maj",):
        mode = "major"
    if root.endswith("m") and len(parts) == 1 and len(root) > 1:
        root, mode = root[:-1], "minor"
    name = root[0].upper() + root[1:]
    for names in (PRETTY_SHARP, PRETTY_FLAT):
        if name in names:
            tonic = names.index(name)
            return Key(tonic, mode, 1.0, tonic, mode, 1.0)
    raise ValueError(f"could not understand key {text!r} (try e.g. 'A minor')")
