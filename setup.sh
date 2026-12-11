#!/usr/bin/env bash
# One-time setup for audio2strudel. Safe to run again.
#   ./setup.sh          normal install
#   ./setup.sh --yes    answer "yes" to every question
#   ./setup.sh --demucs also install the optional demucs stem splitter (big download)
set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"
YES=0; DEMUCS=0
for a in "$@"; do
  case "$a" in
    -y|--yes) YES=1 ;;
    --demucs) DEMUCS=1 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
  esac
done

say()  { printf "\n\033[1m==> %s\033[0m\n" "$*"; }
warn() { printf "\033[33m%s\033[0m\n" "$*"; }
ask()  { # ask "question" -> returns 0 for yes
  [ "$YES" = 1 ] && return 0
  read -r -p "$1 [y/N] " reply
  [[ "$reply" =~ ^[Yy] ]]
}

OS="$(uname -s)"
PY=""

if [ "$OS" = "Darwin" ]; then
  # ---- Homebrew -------------------------------------------------------------
  if ! command -v brew >/dev/null 2>&1; then
    for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
      [ -x "$b" ] && eval "$("$b" shellenv)" && break
    done
  fi
  if ! command -v brew >/dev/null 2>&1; then
    say "Homebrew (the Mac package installer) was not found"
    echo "audio2strudel needs it to install Python 3.11 and ffmpeg."
    if ask "Install Homebrew now? (it will ask for your Mac password)"; then
      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
      for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
        [ -x "$b" ] && eval "$("$b" shellenv)" && break
      done
    else
      echo "OK. Install Homebrew from https://brew.sh, then run ./setup.sh again."
      exit 1
    fi
  fi
  say "Homebrew found: $(brew --prefix)"

  # ---- Python 3.11 and ffmpeg ----------------------------------------------
  if ! brew list python@3.11 >/dev/null 2>&1; then
    say "Installing Python 3.11 with Homebrew"
    brew install python@3.11
  fi
  if ! brew list ffmpeg >/dev/null 2>&1; then
    say "Installing ffmpeg with Homebrew (needed to read mp3 files)"
    brew install ffmpeg
  fi
  PY="$(brew --prefix python@3.11)/bin/python3.11"
else
  # ---- Linux / other: use what is installed --------------------------------
  for c in python3.11 python3.10 python3.12 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
  done
  command -v ffmpeg >/dev/null 2>&1 || warn "ffmpeg not found: wav/flac will work, mp3 may not. Install it with your package manager."
fi

[ -x "$PY" ] || { echo "Could not find a suitable Python (3.10 or 3.11 needed)."; exit 1; }
say "Using $($PY --version) at $PY"

# ---- virtual environment (a private folder for this project's Python packages)
if [ ! -x venv/bin/python ]; then
  say "Creating the virtual environment (venv/)"
  "$PY" -m venv venv
fi
. venv/bin/activate
python -m pip install --quiet --upgrade pip wheel

say "Installing the audio libraries (a few minutes the first time)"
python -m pip install -r requirements.txt

say "Installing basic-pitch (better note detection)"
if python -m pip install --no-deps -r requirements-basic-pitch.txt; then
  echo "basic-pitch installed."
else
  warn "basic-pitch could not be installed. That is OK: audio2strudel will use its simpler built-in method (pyin)."
fi

if [ "$DEMUCS" = 1 ]; then
  say "Installing demucs (optional stem splitter, big download)"
  python -m pip install -r requirements-demucs.txt || warn "demucs install failed; --separate will not work, everything else will."
fi

# ---- quick self-test
say "Checking the install"
python - <<'PY'
import warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import numpy, librosa, scipy, soundfile
from audio2strudel import pitched
print("librosa", librosa.__version__, "| numpy", numpy.__version__)
print("note backend:", "basic-pitch (best)" if pitched.basic_pitch_available() else "pyin (simple fallback)")
PY

# ---- optional: audio2strudel command available from anywhere
chmod +x bin/audio2strudel
LINKDIR="$HOME/.local/bin"
say "Making the 'audio2strudel' command available everywhere"
if ask "Create a shortcut in $LINKDIR ?"; then
  mkdir -p "$LINKDIR"
  ln -sf "$ROOT/bin/audio2strudel" "$LINKDIR/audio2strudel"
  case ":$PATH:" in
    *":$LINKDIR:"*) echo "Done. You can now type  audio2strudel  in any Terminal window." ;;
    *)
      echo "Shortcut created, but $LINKDIR is not in your PATH yet."
      if ask "Add it to ~/.zshrc now?"; then
        echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.zshrc"
        echo "Added. Close this Terminal window and open a new one."
      else
        echo "To add it yourself, put this line in ~/.zshrc:  export PATH=\"\$HOME/.local/bin:\$PATH\""
      fi ;;
  esac
fi

say "All set!"
echo "Try it:   $ROOT/bin/audio2strudel path/to/song.mp3 --bars 8"
echo "(or just  audio2strudel path/to/song.mp3  if you made the shortcut)"
