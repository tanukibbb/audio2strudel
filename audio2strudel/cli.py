"""Command-line interface for audio2strudel."""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

from . import __version__

MAX_BARS = 32


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audio2strudel",
        description="Turn an audio file (wav/mp3/flac/...) into a rough Strudel sketch you can paste into strudel.cc.",
        epilog="Example: audio2strudel song.mp3 --start 30 --bars 8 -o sketch.js",
    )
    p.add_argument("audio", help="path to the audio file (wav, mp3, flac, ogg, m4a)")
    p.add_argument("-o", "--output", help="output .js file (default: <audio name>.strudel.js)")
    p.add_argument("--start", type=float, default=0.0, help="where to start analysing, in seconds (default 0)")
    p.add_argument("--bars", type=int, default=8, help=f"how many bars to write (default 8, max {MAX_BARS})")
    p.add_argument("--bpm", type=float, help="force the tempo instead of detecting it")
    p.add_argument("--key", help='force the key, e.g. "A minor" (only changes note spelling and the comment)')
    p.add_argument("--downbeat", type=int, default=0, choices=[0, 1, 2, 3],
                   help="if the bars start in the wrong place, try 1, 2 or 3 to shift the bar line by that many beats")
    p.add_argument("--layers", default="drums,bass,chords,lead",
                   help="comma list of layers to write (default: drums,bass,chords,lead)")
    p.add_argument("--backend", choices=["auto", "basic-pitch", "pyin"], default="auto",
                   help="pitched transcription: basic-pitch (best), pyin (simple fallback), or auto")
    p.add_argument("--separate", action="store_true",
                   help="split the song into drums/bass/other with demucs first (slower, needs demucs installed)")
    p.add_argument("--bass-max", type=int, default=48,
                   help="notes below this MIDI note are 'bass' (default 48 = C3; 52 = E3)")
    p.add_argument("--chord-detail", choices=["bar", "half", "beat", "raw"], default="half",
                   help="how finely chords are written: one per bar, half-bar (default), beat, or raw (every detected note group)")
    p.add_argument("--bass-sound", choices=["finger", "saw"], default="finger", help="bass instrument")
    p.add_argument("--onset-threshold", type=float, default=0.5,
                   help="basic-pitch: lower = more notes (default 0.5)")
    p.add_argument("--frame-threshold", type=float, default=0.3,
                   help="basic-pitch: lower = longer, more notes (default 0.3)")
    p.add_argument("--drum-sensitivity", type=float, default=1.0,
                   help="higher = more drum hits detected (default 1.0, try 0.7 to 1.5)")
    p.add_argument("--no-check", action="store_true", help="skip the JavaScript syntax check (needs node)")
    p.add_argument("-q", "--quiet", action="store_true", help="print less")
    p.add_argument("--version", action="version", version=f"audio2strudel {__version__}")
    return p


def _say(args, msg: str):
    if not args.quiet:
        print(msg, flush=True)


def _check_js(path: str, args) -> None:
    node = shutil.which("node")
    if not node or args.no_check:
        return
    r = subprocess.run([node, "--check", path], capture_output=True, text=True)
    if r.returncode != 0:
        print("WARNING: the generated file did not pass a JavaScript syntax check:\n" + r.stderr, file=sys.stderr)
    else:
        _say(args, "syntax check (node --check): OK")


def _separate(y_seg, sr, args):
    """Run demucs on the segment; returns dict of stem name -> numpy array (same length/time base)."""
    import librosa
    import soundfile as sf
    try:
        import demucs  # noqa: F401
    except ImportError:
        raise SystemExit("--separate needs demucs. Install it with:  pip install -r requirements-demucs.txt")
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "seg.wav")
        sf.write(src, y_seg, sr)
        _say(args, "separating stems with demucs (this can take a few minutes the first time)...")
        cmd = [sys.executable, "-m", "demucs", "-n", "htdemucs", "-o", os.path.join(td, "out"), src]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("demucs failed:\n" + r.stderr[-1500:])
        d = os.path.join(td, "out", "htdemucs", "seg")
        stems = {}
        for name in ("drums", "bass", "other"):
            arr, _ = librosa.load(os.path.join(d, name + ".wav"), sr=sr, mono=True)
            stems[name] = arr
        return stems


def run(args) -> str:
    import librosa
    import numpy as np

    from . import analysis, drums as drums_mod, pitched, render
    from .analysis import SR, STEPS_PER_BAR

    if not os.path.isfile(args.audio):
        raise SystemExit(f"file not found: {args.audio}")
    nbars = max(1, min(args.bars, MAX_BARS))
    if args.bars > MAX_BARS:
        print(f"note: --bars limited to {MAX_BARS} to keep the output readable", file=sys.stderr)
    layers = {x.strip() for x in args.layers.split(",") if x.strip()}

    # ---- load: from a little before --start, enough for tempo detection (about 60 s)
    off = max(0.0, args.start - 2.0)
    start_rel = args.start - off
    _say(args, f"loading {os.path.basename(args.audio)} ...")
    y, _ = librosa.load(args.audio, sr=SR, mono=True, offset=off, duration=64.0)
    if len(y) < SR * 4:
        raise SystemExit("not enough audio after --start (need at least a few seconds)")

    _say(args, "separating drums from melody ...")
    y_harm, y_perc = librosa.effects.hpss(y, margin=2.0)

    _say(args, "finding tempo and bar lines ...")
    grid = analysis.build_grid(y, y_perc, y_harm, start_rel, nbars, args.bpm, args.downbeat)
    # make sure we have the whole requested span loaded
    need = grid.t_end + 1.0
    if need > len(y) / SR:
        y, _ = librosa.load(args.audio, sr=SR, mono=True, offset=off, duration=need + 1.0)
        y_harm, y_perc = librosa.effects.hpss(y, margin=2.0)
    avail = int(((len(y) / SR) - grid.t0) // grid.bar_len)
    if avail < nbars:
        if avail < 1:
            raise SystemExit("the audio ends before one full bar; try a smaller --start")
        print(f"note: audio only has {avail} full bars from there; writing {avail}", file=sys.stderr)
        grid.nbars = nbars = avail

    if args.key:
        key = analysis.parse_key(args.key)
        key_forced = True
    else:
        key = analysis.estimate_key(y_harm)
        key_forced = False
    _say(args, f"tempo {grid.bpm:.1f} BPM, key {key.name()}")

    # ---- the segment we transcribe
    s0 = max(0.0, grid.t0 - 0.05)
    s1 = min(len(y) / SR, grid.t_end + 0.3)
    i0, i1 = int(s0 * SR), int(s1 * SR)
    y_seg, yp_seg, yh_seg = y[i0:i1], y_perc[i0:i1], y_harm[i0:i1]

    stems = None
    if args.separate:
        stems = _separate(y_seg, SR, args)
        yp_seg = stems["drums"]

    # ---- drums
    drums = None
    if "drums" in layers:
        _say(args, "listening for drums ...")
        drums = drums_mod.detect_drums(yp_seg, s0, grid, SR, args.drum_sensitivity)

    # ---- pitched
    backend = args.backend
    if backend == "auto":
        backend = "basic-pitch" if pitched.basic_pitch_available() else "pyin"
    elif backend == "basic-pitch" and not pitched.basic_pitch_available():
        print("basic-pitch is not installed; falling back to pyin", file=sys.stderr)
        backend = "pyin"
    parts = pitched.Parts()
    if layers & {"bass", "chords", "lead"}:
        _say(args, f"transcribing notes with {backend} ...")
        cw = {"bar": 16, "half": 8, "beat": 4, "raw": 0}[args.chord_detail]
        labels = pitched.chroma_labels(yh_seg, s0, grid, cw) if cw else None
        if backend == "basic-pitch":
            kw = dict(onset_threshold=args.onset_threshold, frame_threshold=args.frame_threshold)
            if stems is not None:
                bass_n = pitched.transcribe_basic_pitch(stems["bass"], s0, **kw)
                other_n = pitched.transcribe_basic_pitch(stems["other"], s0, **kw)
                parts = pitched.parts_from_stems(bass_n, other_n, grid, chord_window=cw, chord_labels=labels)
            else:
                notes = pitched.transcribe_basic_pitch(yh_seg, s0, **kw)
                parts = pitched.split_notes(notes, grid, bass_max=args.bass_max, chord_window=cw, chord_labels=labels)
        else:
            parts = pitched.transcribe_pyin_parts(y_seg, yh_seg, s0, grid)
    label = backend + (" + demucs" if stems is not None else "")

    code = render.render_js(source=os.path.basename(args.audio), start=args.start, nbars=nbars,
                            bpm=grid.bpm, key=key, key_forced=key_forced, backend=label, parts=parts,
                            drums=drums, bass_sound=args.bass_sound, layers=layers)
    out = args.output or (os.path.splitext(os.path.basename(args.audio))[0] + ".strudel.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write(code)
    counts = {"bass notes": len(parts.bass), "chords": len(parts.chords), "lead notes": len(parts.lead)}
    if drums:
        counts.update({f"{k} hits": len(v) for k, v in drums.items()})
    _say(args, "found: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    _say(args, f"wrote {out}")
    _check_js(out, args)
    return out


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.ERROR)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    return 0
