"""Pitched transcription (bass / chords / lead).

Backends
--------
* basic-pitch (Spotify) via ONNX runtime: polyphonic note transcription (best).
* pyin fallback: monophonic bass + lead with librosa pyin, chords from chroma templates.
"""
from __future__ import annotations

import contextlib
import io
import logging
import os
import tempfile
from dataclasses import dataclass, field

import librosa
import numpy as np
import soundfile as sf

from .analysis import HOP, SR, STEPS_PER_BAR, Grid

log = logging.getLogger("audio2strudel")


@dataclass
class Note:
    start: float   # seconds, same time base as Grid.t0
    end: float
    midi: int
    amp: float = 0.5


@dataclass
class Ev:
    """An event on the 16-step grid. `step` counts from the start of bar 1."""
    step: int
    dur: int
    pitches: list[int] = field(default_factory=list)


@dataclass
class Parts:
    bass: list[Ev] = field(default_factory=list)
    chords: list[Ev] = field(default_factory=list)
    lead: list[Ev] = field(default_factory=list)


# ---------------------------------------------------------------- backends

_BP_MODEL = None


def basic_pitch_available() -> bool:
    try:
        logging.getLogger().setLevel(logging.ERROR)
        from basic_pitch.inference import Model  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except Exception as e:  # pragma: no cover
        log.debug("basic-pitch not available: %r", e)
        return False


def transcribe_basic_pitch(y: np.ndarray, seg_start: float, sr: int = SR,
                           onset_threshold: float = 0.5, frame_threshold: float = 0.3,
                           min_note_ms: float = 90.0, max_freq: float | None = 2500.0) -> list[Note]:
    global _BP_MODEL
    from basic_pitch.inference import ICASSP_2022_MODEL_PATH, Model, predict
    if _BP_MODEL is None:
        _BP_MODEL = Model(ICASSP_2022_MODEL_PATH)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "seg.wav")
        sf.write(path, y, sr)
        with contextlib.redirect_stdout(io.StringIO()):      # silence basic-pitch's chatter
            _, _, events = predict(path, _BP_MODEL, onset_threshold=onset_threshold,
                                   frame_threshold=frame_threshold, minimum_note_length=min_note_ms,
                                   maximum_frequency=max_freq, melodia_trick=True)
    return [Note(seg_start + float(s), seg_start + float(e), int(p), float(a)) for s, e, p, a, _ in events]


def _f0_to_notes(f0, voiced, times, min_frames=3) -> list[Note]:
    notes: list[Note] = []
    midi = np.where(voiced & ~np.isnan(f0), np.round(librosa.hz_to_midi(np.where(np.isnan(f0), 440, f0))), -1)
    i, n = 0, len(midi)
    while i < n:
        if midi[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and midi[j + 1] == midi[i]:
            j += 1
        if j - i + 1 >= min_frames:
            hop_t = times[1] - times[0] if len(times) > 1 else 0.02
            notes.append(Note(float(times[i]), float(times[j] + hop_t), int(midi[i]), 0.5))
        i = j + 1
    return notes


def transcribe_pyin_mono(y: np.ndarray, seg_start: float, fmin: float, fmax: float,
                         sr: int = SR) -> list[Note]:
    f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=512)
    times = librosa.times_like(f0, sr=sr, hop_length=512) + seg_start
    return _f0_to_notes(f0, voiced, times)


CHORD_TEMPLATES = {
    "maj": [0, 4, 7], "min": [0, 3, 7],
    "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10], "dom7": [0, 4, 7, 10],
}
CHORD_BIAS = {"maj": 0.04, "min": 0.04, "maj7": 0.0, "min7": 0.0, "dom7": -0.01}


def chroma_labels(y_harm: np.ndarray, seg_start: float, grid: Grid, window: int,
                  sr: int = SR) -> list[tuple[int, str] | None]:
    """Best-matching chord (root pitch class, quality) for every `window` steps, from chroma."""
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=512)
    times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512) + seg_start
    energy_ref = np.percentile(chroma.sum(axis=0), 90) + 1e-9
    temps = []
    for root in range(12):
        for q, iv in CHORD_TEMPLATES.items():
            t = np.zeros(12)
            for k in iv:
                t[(root + k) % 12] = 1.0
            temps.append((root, q, t / np.linalg.norm(t)))
    labels: list[tuple[int, str] | None] = []
    for wi in range(grid.nbars * STEPS_PER_BAR // window):
        a = grid.t0 + wi * window * grid.step
        b = a + window * grid.step
        m = (times >= a + 0.1 * (b - a)) & (times < b)
        if not m.any():
            labels.append(None)
            continue
        c = chroma[:, m].mean(axis=1)
        if c.sum() < 0.15 * energy_ref:
            labels.append(None)
            continue
        cn = c / (np.linalg.norm(c) + 1e-9)
        best = max(((float(cn @ t) + CHORD_BIAS[q], root, q) for root, q, t in temps))
        labels.append((best[1], best[2]))
    return labels


def voice_chord(label: tuple[int, str], observed: dict[int, int] | None = None) -> list[int]:
    """Pick actual pitches for a chord. Prefer pitches that were really heard in that window."""
    root, q = label
    pcs = [(root + k) % 12 for k in CHORD_TEMPLATES[q]]
    picked: dict[int, int] = {}
    if observed:
        for pc in pcs:
            cands = [(wt, p) for p, wt in observed.items() if p % 12 == pc and 48 <= p <= 69]
            if cands:
                picked[pc] = max(cands)[1]
    ref = int(np.median(list(picked.values()))) if picked else 55
    for pc in pcs:
        if pc not in picked:
            picked[pc] = min((p for p in range(ref - 7, ref + 8) if p % 12 == pc), key=lambda p: abs(p - ref))
    return sorted(picked.values())


# ---------------------------------------------------------------- quantize + split

def _quantize(notes: list[Note], grid: Grid) -> list[tuple[int, int, int, float]]:
    total = grid.nbars * STEPS_PER_BAR
    out = []
    for n in notes:
        on = grid.step_of(n.start)
        off = grid.step_of(n.end)
        if on < 0 or on >= total:
            continue
        out.append((on, max(1, off - on), n.midi, n.amp))
    out.sort()
    return out


def _mono(events: list[tuple[int, int, int, float]], pick_lowest: bool) -> list[Ev]:
    """One note at a time. At each onset step keep the loudest note for the bass
    (ties -> lowest) or the highest note for the lead."""
    by_step: dict[int, tuple[int, int, int, float]] = {}
    for on, dur, midi, amp in events:
        cur = by_step.get(on)
        if pick_lowest:
            better = cur is None or amp > cur[3] + 0.05 or (abs(amp - cur[3]) <= 0.05 and midi < cur[2])
        else:
            better = cur is None or midi > cur[2]
        if better:
            by_step[on] = (on, dur, midi, amp)
    evs = [Ev(on, dur, [midi]) for on, dur, midi, _ in sorted(by_step.values())]
    return _trim(evs)


def _trim(evs: list[Ev]) -> list[Ev]:
    """Cut each event at the next onset and at the end of its bar."""
    evs = sorted(evs, key=lambda e: e.step)
    for i, e in enumerate(evs):
        bar_end = (e.step // STEPS_PER_BAR + 1) * STEPS_PER_BAR
        limit = bar_end
        if i + 1 < len(evs):
            limit = min(limit, evs[i + 1].step)
        e.dur = max(1, min(e.dur, limit - e.step))
    return evs


def _window_weights(evs: list[Ev], nwin: int, window: int) -> list[dict[int, int]]:
    wins: list[dict[int, int]] = [dict() for _ in range(nwin)]
    for e in evs:
        lo, hi = e.step, e.step + max(e.dur, 1)
        for wi in range(max(lo // window, 0), min((hi - 1) // window + 1, nwin)):
            ov = min(hi, (wi + 1) * window) - max(lo, wi * window)
            if ov > 0:
                for p in e.pitches:
                    wins[wi][p] = wins[wi].get(p, 0) + ov
    return wins


def smooth_chords(held_evs: list[Ev], chord_evs: list[Ev], nbars: int, window: int,
                  max_notes: int = 4, labels: list | None = None) -> list[Ev]:
    """Basic-pitch often chops one held chord into many little pieces. Look at each window
    (`window` steps long: 16 = a bar, 8 = half bar, 4 = a beat) and keep the notes that sound
    for most of it, so the chord layer reads like real chords.
    `held_evs` = long-sounding notes (preferred); `chord_evs` = groups of notes that started
    together (used for short chord stabs when no long notes are found).
    window=0 keeps the raw groups."""
    if window <= 0:
        return chord_evs
    nwin = nbars * STEPS_PER_BAR // window
    held = _window_weights(held_evs, nwin, window)
    stabs = _window_weights(chord_evs, nwin, window)
    out: list[Ev] = []
    for wi in range(nwin):
        w = held[wi]
        if len({p % 12 for p in w}) < 2:
            w = stabs[wi]
        if labels is not None and labels[wi] is not None:
            # chord name from chroma (reliable), notes from what was actually played
            pitches = voice_chord(labels[wi], w)[:max_notes]
            step = wi * window
            bar_start = step - step % STEPS_PER_BAR
            if out and out[-1].pitches == pitches and out[-1].step + out[-1].dur == step and bar_start < step:
                out[-1].dur += window
            else:
                out.append(Ev(step, window, pitches))
            continue
        if not w:
            continue
        mx = max(w.values())
        best: dict[int, tuple[int, int]] = {}
        for p, wt in w.items():
            if wt < 0.4 * mx:
                continue
            pc = p % 12
            if pc not in best or wt > best[pc][1]:
                best[pc] = (p, wt)
        top = sorted(best.values(), key=lambda x: -x[1])[:max_notes]
        pitches = sorted(p for p, _ in top)
        if len(pitches) < 2:
            continue
        step = wi * window
        bar_start = step - step % STEPS_PER_BAR
        if out and out[-1].pitches == pitches and out[-1].step + out[-1].dur == step and bar_start < step:
            out[-1].dur += window
        else:
            out.append(Ev(step, window, pitches))
    return out


def split_notes(notes: list[Note], grid: Grid, bass_max: int = 48, max_chord_notes: int = 4,
                chord_window: int = 8, lead_min: int = 55, chord_labels: list | None = None) -> Parts:
    """Without source separation, split notes by pitch range and by how many sound together."""
    q = _quantize(notes, grid)
    bass_q = [e for e in q if e[2] < bass_max]
    mid_q = [e for e in q if e[2] >= bass_max]

    # cluster mid notes whose onsets are within 1 step of each other
    clusters: list[list[tuple[int, int, int, float]]] = []
    for e in mid_q:
        if clusters and e[0] - clusters[-1][0][0] <= 1:
            clusters[-1].append(e)
        else:
            clusters.append([e])

    chord_evs: list[Ev] = []
    lead_q: list[tuple[int, int, int, float]] = []
    for cl in clusters:
        if len({e[2] for e in cl}) >= 3:
            cl = sorted(cl, key=lambda e: -e[2])
            top, rest = cl[0], cl[1:]
            rest_durs = sorted(e[1] for e in rest)
            rest_med = rest_durs[len(rest_durs) // 2]
            # a note well above the rest, or much shorter than the rest, is a melody note on top
            if len({e[2] % 12 for e in rest}) >= 3 and (top[2] - rest[0][2] >= 7 or top[1] <= 0.6 * rest_med):
                lead_q.append(top)
                cl = rest
            # keep one note per pitch class (loudest), at most `max_chord_notes`
            best: dict[int, tuple] = {}
            for e in cl:
                pc = e[2] % 12
                if pc not in best or e[3] > best[pc][3]:
                    best[pc] = e
            chosen = sorted(best.values(), key=lambda e: -e[3])[:max_chord_notes]
            chosen.sort(key=lambda e: e[2])
            step = min(e[0] for e in chosen)
            durs = sorted(e[1] for e in chosen)
            chord_evs.append(Ev(step, durs[len(durs) // 2], [e[2] for e in chosen]))
        else:
            lead_q.extend(cl)

    sust_min = max(4, int(0.6 * chord_window))
    held_evs = [Ev(e[0], e[1], [e[2]]) for e in mid_q if e[1] >= sust_min]
    chords = smooth_chords(held_evs, chord_evs, grid.nbars, chord_window, max_chord_notes, chord_labels)

    # melody notes that just re-attack a note of the chord playing at that moment are not melody
    def in_chord(step: int, midi: int) -> bool:
        for c in chords:
            if c.step <= step < c.step + c.dur:
                return midi % 12 in {p % 12 for p in c.pitches} and midi <= max(c.pitches)
        return False

    lead_q = [e for e in lead_q if e[2] >= lead_min and not in_chord(e[0], e[2])]
    bass_q = [e for e in bass_q if not (e[1] <= 1 and e[3] < 0.5)]     # weak 1-step blips are usually drum leakage
    return Parts(bass=_mono(bass_q, True), chords=_trim(chords), lead=_mono(lead_q, False))


def parts_from_stems(bass_notes: list[Note], other_notes: list[Note], grid: Grid,
                     max_chord_notes: int = 4, chord_window: int = 8,
                     chord_labels: list | None = None) -> Parts:
    bass = _mono(_quantize(bass_notes, grid), True)
    parts = split_notes(other_notes, grid, bass_max=0, max_chord_notes=max_chord_notes, lead_min=0,
                        chord_window=chord_window, chord_labels=chord_labels)
    parts.bass = bass
    return parts


def transcribe_pyin_parts(y_seg: np.ndarray, y_harm_seg: np.ndarray, seg_start: float, grid: Grid,
                          sr: int = SR) -> Parts:
    import scipy.signal as ss
    sos = ss.butter(4, 400, btype="low", fs=sr, output="sos")
    bass_notes = transcribe_pyin_mono(ss.sosfilt(sos, y_harm_seg), seg_start, librosa.note_to_hz("C2"),
                                      librosa.note_to_hz("D3"), sr)
    lead_notes = transcribe_pyin_mono(y_harm_seg, seg_start, librosa.note_to_hz("C4"),
                                      librosa.note_to_hz("C6"), sr)
    labels = chroma_labels(y_harm_seg, seg_start, grid, 8, sr)
    chords = smooth_chords([], [], grid.nbars, 8, 4, labels)
    return Parts(bass=_mono(_quantize(bass_notes, grid), True), chords=chords,
                 lead=_mono(_quantize(lead_notes, grid), False))
