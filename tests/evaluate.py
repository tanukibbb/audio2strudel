"""Compare an audio2strudel run with the known truth of tests/test_song.wav.

    python tests/evaluate.py [--bars 8]

Prints detected vs true tempo/key and step-level precision/recall for drums and notes.
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def prf(found, true):
    found, true = set(found), set(true)
    tp = len(found & true)
    p = tp / len(found) if found else 0.0
    r = tp / len(true) if true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", type=int, default=8)
    ap.add_argument("--backend", default="auto")
    a = ap.parse_args()
    import librosa
    from audio2strudel import analysis, drums as dm, pitched
    from audio2strudel.analysis import SR

    truth = json.load(open(os.path.join(HERE, "test_song.truth.json")))
    y, _ = librosa.load(os.path.join(HERE, "test_song.wav"), sr=SR, mono=True)
    yh, yp = librosa.effects.hpss(y, margin=2.0)
    grid = analysis.build_grid(y, yp, yh, 0.0, a.bars)
    key = analysis.estimate_key(yh)
    print(f"tempo: detected {grid.bpm:.2f}  true {truth['bpm']}")
    print(f"key:   detected {key.name()}  true {truth['key']}   (bar-1 offset {grid.t0*1000:.0f} ms)")
    total = a.bars * 16
    d = dm.detect_drums(yp, 0.0, grid, SR)
    for k in ("kick", "snare", "hat"):
        p, r, f = prf(d[k], [s for s in truth[k] if s < total])
        print(f"{k:6s} precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}")
    back = a.backend
    if back == "auto":
        back = "basic-pitch" if pitched.basic_pitch_available() else "pyin"
    if back == "basic-pitch":
        notes = pitched.transcribe_basic_pitch(yh, 0.0)
        parts = pitched.split_notes(notes, grid, chord_labels=pitched.chroma_labels(yh, 0.0, grid, 8))
    else:
        parts = pitched.transcribe_pyin_parts(y, yh, 0.0, grid)
    print("backend:", back)
    tb = [(s, m) for s, m in truth["bass"] if s < total]
    fb = [(e.step, e.pitches[0]) for e in parts.bass]
    p, r, f = prf(fb, tb)
    print(f"bass   (onset+pitch)  precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}")
    # pitch-class-correct bass per bar (which root was played)
    tl = [(s, m) for s, m in truth["lead"] if s < total]
    fl = [(e.step, e.pitches[0]) for e in parts.lead]
    p, r, f = prf(fl, tl)
    print(f"lead   (onset+pitch)  precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}")
    ok = 0
    for bar, (s, ch) in enumerate([c for c in truth["chords"] if c[0] < total]):
        got = {p % 12 for e in parts.chords if s <= e.step < s + 16 for p in e.pitches}
        want = {m % 12 for m in ch}
        ok += len(got & want) >= 3 and len(got - want) <= 1
    print(f"chords: {ok}/{total // 16} bars have the right 3 notes (pitch classes)")


if __name__ == "__main__":
    main()
