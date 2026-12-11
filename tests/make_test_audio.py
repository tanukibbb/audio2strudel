"""Make a small test song with a KNOWN tempo, key, drums, bass, chords and lead.

    python tests/make_test_audio.py tests/test_song.wav

Truth: 112 BPM, A minor, chords Am | F | Dm | E (one per bar), 16 bars.
Writes tests/test_song.truth.json next to it.
"""
import json
import sys

import numpy as np
import soundfile as sf

SR = 44100
BPM = 112.0
BARS = 16
rng = np.random.default_rng(1)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env(n, a=0.005, r=0.1, sus=1.0):
    e = np.ones(n) * sus
    na, nr = int(a * SR), int(r * SR)
    e[:na] = np.linspace(0, sus, na)
    e[-nr:] *= np.linspace(1, 0, nr)
    return e


def tone(m, dur, shape="saw", amp=0.2):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = hz(m)
    if shape == "saw":
        w = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 8)) * 0.5
    elif shape == "tri":
        w = sum(((-1) ** k) * np.sin(2 * np.pi * f * (2 * k + 1) * t) / (2 * k + 1) ** 2 for k in range(6))
    else:
        w = np.sin(2 * np.pi * f * t)
    return amp * w * env(n, 0.01, min(0.12, dur / 2))


def kick(dur=0.3):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 50 + 120 * np.exp(-t * 35)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return 0.9 * np.sin(ph) * np.exp(-t * 11)


def snare(dur=0.25):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    noise = np.convolve(noise, [1, -0.9], mode="same")           # brighten
    return 0.5 * (0.7 * noise * np.exp(-t * 22) + 0.6 * np.sin(2 * np.pi * 200 * t) * np.exp(-t * 28))


def hat(dur=0.08):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    noise = np.convolve(noise, [1, -1.0, 0.0], mode="same")
    noise = np.convolve(noise, [1, -1.0, 0.0], mode="same")
    return 0.18 * noise * np.exp(-t * 60)


def main(out):
    spb = 60 / BPM
    step = spb / 4
    total = int((BARS * 16 * step + 1.0) * SR)
    mix = np.zeros(total)
    truth = {"bpm": BPM, "key": "A minor", "bars": BARS, "kick": [], "snare": [], "hat": [],
             "bass": [], "chords": [], "lead": []}

    def put(sig, t):
        i = int(t * SR)
        mix[i:i + len(sig)] += sig[: total - i]

    chords = [[57, 60, 64], [53, 57, 60], [50, 53, 57], [52, 56, 59]]      # Am F Dm E (A3 voicings)
    roots = [33, 29, 26, 28]                                             # A1 F1 D1 E1 (+12 below)
    lead_pat = {  # step -> (midi, dur steps) for each bar of a 4-bar phrase
        0: [(0, 69, 4), (4, 72, 4), (8, 71, 4), (12, 69, 2)],
        1: [(0, 72, 4), (4, 69, 4), (8, 65, 4), (12, 69, 4)],
        2: [(0, 74, 4), (4, 72, 2), (6, 69, 2), (8, 65, 8)],
        3: [(0, 71, 4), (4, 68, 4), (8, 71, 4), (12, 76, 4)],
    }
    for bar in range(BARS):
        b0 = bar * 16
        ci = bar % 4
        # drums
        for st in (0, 8, 10):
            put(kick(), (b0 + st) * step)
            truth["kick"].append(b0 + st)
        for st in (4, 12):
            put(snare(), (b0 + st) * step)
            truth["snare"].append(b0 + st)
        for st in range(0, 16, 2):
            put(hat(), (b0 + st) * step)
            truth["hat"].append(b0 + st)
        # bass: root on 0, 6, 8, 14 (syncopated)
        for st, d in ((0, 5), (6, 2), (8, 5), (14, 2)):
            put(tone(roots[ci] + 12, d * step * 0.95, "saw", 0.45), (b0 + st) * step)
            truth["bass"].append((b0 + st, roots[ci] + 12))
        # chords held for the bar
        for m in chords[ci]:
            put(tone(m, 16 * step * 0.98, "tri", 0.12), b0 * step)
        truth["chords"].append((b0, chords[ci]))
        # lead
        for st, m, d in lead_pat[ci]:
            put(tone(m + 12 if m < 66 else m, d * step * 0.9, "tri", 0.25), (b0 + st) * step)
            truth["lead"].append((b0 + st, m + 12 if m < 66 else m))
    mix = mix / (np.abs(mix).max() * 1.1)
    sf.write(out, mix, SR)
    with open(out.rsplit(".", 1)[0] + ".truth.json", "w") as f:
        json.dump(truth, f)
    print(f"wrote {out}: {len(mix) / SR:.1f}s, {BPM} BPM, A minor")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/test_song.wav")
