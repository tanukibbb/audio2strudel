# audio2strudel

Turn a song (wav, mp3, flac) into a **rough Strudel sketch** that you can paste into
[strudel.cc](https://strudel.cc) and learn from.

It listens to a few bars of your audio and writes a `.js` file with:

- the **tempo** (BPM) and **key**, as a comment at the top,
- a **drums** layer (kick, snare, hi-hat),
- a **bass** layer, a **chords** layer and a **lead** (melody) layer,
- a colour for each layer, a `// .gain(0)` line under each layer so you can mute it,
- and a final `stack(...).pianoroll({ labels: 1 })` so you can watch the notes scroll by.

> **Important:** this is a *sketch*, not a perfect copy. Getting exact notes out of a finished,
> mixed song is a very hard problem, even for professional software. Expect some wrong
> notes and missing hits. That is fine: the goal is to give you a starting point to study,
> fix by ear, and play with. See [Limitations](#limitations).

---

## 1. Install on a Mac (step by step)

You only do this once. Open the **Terminal** app (press `Cmd + Space`, type `Terminal`, press Enter).

1. **Unzip** the folder. Double-click `audio2strudel.zip` in Finder (it makes a folder called `audio2strudel`).
   If you put it in your Downloads folder, the next step is:

   ```bash
   cd ~/Downloads/audio2strudel
   ```

2. **Run the setup script:**

   ```bash
   ./setup.sh
   ```

   (If you see `permission denied`, run `chmod +x setup.sh bin/audio2strudel` and try again.)

   The script will:
   - check for **Homebrew** (a program installer for Mac). If you don't have it, it offers to install it for you
     (it asks for your Mac password; nothing shows while you type it, that is normal),
   - install **Python 3.11** and **ffmpeg** with Homebrew if they are missing (ffmpeg is what lets us read mp3 files),
   - create a private `venv/` folder with all the libraries,
   - install **basic-pitch** (Spotify's note detector). If that fails for any reason, the tool still works with a
     simpler built-in method,
   - offer to create a shortcut so you can type `audio2strudel` from anywhere.

   The first run takes a few minutes. When it ends with **All set!**, you are done.

3. **Try it** on any song you have:

   ```bash
   ./bin/audio2strudel ~/Music/my_song.mp3 --start 30 --bars 8
   ```

   (If you said yes to the shortcut, you can just type `audio2strudel ~/Music/my_song.mp3 --start 30 --bars 8`.
   If the shortcut says "command not found", open a new Terminal window first.)

   Tip: you can drag a file from Finder into the Terminal window to type its path for you.

4. **Open the result** `my_song.strudel.js` (it appears in the folder you ran the command from),
   copy everything in it, paste it into [strudel.cc](https://strudel.cc), and press **Ctrl + Enter** to play.

### On Linux or Windows (WSL)

`./setup.sh` also works: it uses the Python 3.10-3.12 already on your computer. Install `ffmpeg` with your
package manager if you want mp3 support.

### Manual install (if you don't want to use setup.sh)

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-basic-pitch.txt     # optional, better notes
python -m audio2strudel song.wav
```

`--no-deps` matters: basic-pitch's own list of requirements pulls in TensorFlow, which is huge and fragile on
Macs. We use its ONNX model instead, which is small and works well on Apple Silicon.

---

## 2. Using it

```bash
audio2strudel SONG [options]
```

Examples:

```bash
# first 8 bars of a song
audio2strudel song.mp3

# 8 bars starting 45 seconds in (pick a part where the song is playing everything)
audio2strudel song.mp3 --start 45 --bars 8 -o chorus.js

# only drums and bass
audio2strudel song.flac --layers drums,bass

# you know the tempo already (helps a lot on tricky songs)
audio2strudel song.wav --bpm 90 --key "F# minor"

# the bar lines feel shifted by a beat? try --downbeat 1, 2 or 3
audio2strudel song.mp3 --downbeat 2

# split drums/bass/other first (slower, but cleaner)
audio2strudel song.mp3 --separate
```

### What each option does

| Option | What it does |
| --- | --- |
| `SONG` | The audio file: wav, mp3, flac (ogg and m4a usually work too). |
| `-o FILE` | Name of the file to write. Default: `<song name>.strudel.js` in the current folder. |
| `--start SECONDS` | Where in the song to begin. Default `0`. The tool needs about a minute of audio after this point to work out the tempo, but only writes `--bars` bars. |
| `--bars N` | How many bars to write. Default `8`, maximum `32` (keeps the code readable). |
| `--bpm N` | Use this tempo instead of detecting it. Useful if the detected one is double or half the real one. |
| `--key "A minor"` | Use this key instead of detecting it. Only changes the comment and whether notes use sharps or flats. |
| `--downbeat 0-3` | Shifts where each bar starts, by that many beats. Try it if your pattern sounds "rotated". |
| `--layers a,b,c` | Which layers to write: any of `drums,bass,chords,lead`. Default: all four. |
| `--backend` | `auto` (default: basic-pitch if installed, else pyin), `basic-pitch`, or `pyin` (simple, single-note method). |
| `--separate` | Split the song into drums / bass / other with **demucs** before listening. Cleaner, but slow and needs a big extra install (see below). |
| `--chord-detail` | How finely chords are written: `bar`, `half` (default, 2 per bar), `beat`, or `raw` (every detected group of notes, messy). |
| `--bass-max N` | Notes below this MIDI number count as bass. Default `48` (C3). Try `52` (E3) if your bass sits high. |
| `--bass-sound` | `finger` (default, `gm_electric_bass_finger`) or `saw` (sawtooth + low-pass filter). |
| `--onset-threshold`, `--frame-threshold` | basic-pitch sensitivity. Lower numbers = more notes (and more mistakes). Defaults `0.5` and `0.3`. |
| `--drum-sensitivity N` | Higher = more drum hits found. Default `1.0`; try `0.7` to `1.5`. |
| `--no-check` | Skip the automatic JavaScript syntax check. |
| `-q` | Quiet mode. |

### What the output looks like

```javascript
// detected tempo: 112.0 BPM   key: A minor (confidence 0.78; could also be D minor)
setcps(112.0/60/4)

const bass = note(`<
    [a2@6 a2@2 a2@6 a2@2]
    [f2@6 f2@2 f2@6 f2@2]
>`)
  .s("gm_electric_bass_finger")
  .lpf(900)
  .gain(.9)
  .color("red")
  // .gain(0)

stack(drums, bass, chords, lead).pianoroll({ labels: 1 })
```

How to read a pattern:

- Each **bar** is one `[ ... ]` group of **16 steps** (sixteenth notes). The `< ... >` plays one bar after another.
- `~` is a rest (silence). `~@4` is four steps of silence.
- `a2@6` means "play A2 and hold it for 6 steps". No `@` means 1 step.
- `[a3,c4,e4]` is a chord (notes at the same time).
- `[...]!2` means "repeat this bar twice".
- To **mute** a layer: remove the `//` in front of its `.gain(0)` line (Cmd + `/` toggles it), then Ctrl + Enter.
- Notes are written like `c4` (middle C), `eb3`, `f#2`.

### Ideas for learning

1. Press play, then mute layers one at a time to hear what each one does.
2. Open the original song next to it and fix what sounds wrong by ear: change a note, add a rest, move a drum hit.
3. Change the sounds: try `.s("sawtooth")`, `.s("gm_harpsichord")`, `.bank("RolandTR808")`.
4. Add effects: `.room(.8)`, `.delay(.4)`, `.lpf(sine.range(300,2000).slow(8))`.

---

## 3. How it works (short version)

1. **Tempo and bar lines**: librosa's beat tracker finds the rough BPM, then a small search around it polishes it
   (so you get `112.0` instead of `110`). The bar line is placed where kick drums and chord changes are strongest.
2. **Key**: the average of the notes' pitch classes is compared with the Krumhansl key profiles (24 keys).
3. **Drums**: the song is split into "harmonic" (notes) and "percussive" (hits) parts. In the percussive part, a quick
   jump of low energy that fades fast is a *kick*; a jump in the body and noisy mid band is a *snare*; a jump in the very
   high band is a *hat*. Each hit is snapped to the nearest 16th-note step.
4. **Notes**: basic-pitch (or pyin as a fallback) finds notes. Everything is snapped to 16 steps per bar and sorted:
   below `--bass-max` = bass; several notes sounding together = chords; the top single-note line = lead.
   Chord names come from a separate chroma analysis, which is more reliable than guessing from notes.
5. **Writing**: the layers are written as Strudel code and checked with `node --check` if Node.js is installed.

### Optional: `--separate` (demucs)

Demucs is an AI model that splits a song into drums, bass and "other". It makes the bass and drum parts cleaner.
It needs a large download (PyTorch, about 2 GB), the first run also downloads a model, and it is slow on a laptop.

```bash
./setup.sh --demucs            # or: source venv/bin/activate && pip install -r requirements-demucs.txt
audio2strudel song.mp3 --separate
```

---

## 4. Limitations

Please read this so you know what to expect:

- **It is approximate.** Transcribing notes from a full mix is imperfect. You will see wrong notes, missing notes, extra
  notes, and wrong octaves. Drums are better than notes on clear electronic or drum-machine music, and worse on
  busy live recordings.
- **Best on simple, clear material**: electronic music, drum machines, simple bass, piano or synth parts.
  Worst on dense mixes, distorted guitars, orchestras and heavily reverbed tracks.
- **It assumes the song is in 4/4 at a steady tempo.** Swing, triplets, and tempo changes get squeezed onto a 16-step grid.
- **Vocals are not special-cased.** A singer may show up as a lead line or as wrong chord notes. If you want an
  instrumental sketch, use `--separate`, or pick a section without vocals.
- **Chords** are simplified to major, minor, major7, minor7 and dominant7 shapes, one or two per bar by default.
- **The key** can come out as the "relative" key (e.g. C major vs A minor). The comment shows the runner-up.
- **Drum sounds** are always the simple RolandTR909 kit with three lanes (kick, snare, hat); open hats, toms, claps and
  percussion are not separated.
- The tempo detector may lock onto double or half the real tempo. If the result feels twice as fast or slow, use `--bpm`.
- It only reads files on your own computer. Please only use music you have the right to use, and remember that a sketch
  of a copyrighted song is for learning, not for releasing.

---

## 5. Testing

`tests/run_tests.sh` makes a small synthetic song with a **known** answer (112 BPM, A minor, a drum beat, bass line,
chords Am-F-Dm-E and a melody), runs the tool on it, and prints how close it got. It also loads the result into the real
Strudel pattern engine (needs Node.js) to prove the code is valid.

```bash
./tests/run_tests.sh
```

A saved example is in `examples/`:

- `examples/test_song.strudel.js`: the generated Strudel code,
- `examples/test_run_output.txt`: the test results.

## Project layout

```
audio2strudel/     the Python package (analysis.py, drums.py, pitched.py, render.py, cli.py)
bin/audio2strudel  launcher script (used by setup.sh and the shortcut)
setup.sh           one-time installer (Homebrew, Python 3.11, ffmpeg, venv, libraries)
requirements*.txt  library lists (core / basic-pitch / optional demucs)
tests/             synthetic test song, evaluation script, Strudel engine check
examples/          example output
```
