#!/usr/bin/env bash
# End-to-end test: make a synthetic song with a known answer, run the tool, check the answer.
#   ./tests/run_tests.sh
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-venv/bin/python}"
"$PY" tests/make_test_audio.py tests/test_song.wav
echo; echo "--- running audio2strudel on it"
"$PY" -m audio2strudel tests/test_song.wav --bars 8 -o examples/test_song.strudel.js
echo; echo "--- detected vs truth"
"$PY" tests/evaluate.py 2>&1 | grep -v -E "WARNING|Predicting"
if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
  echo; echo "--- checking the output with the real Strudel pattern engine"
  (cd tests/js && [ -d node_modules ] || npm install --silent)
  (cd tests/js && node validate.mjs ../../examples/test_song.strudel.js 2>&1 | grep -v -E "loaded|window")
else
  echo "(node/npm not found: skipped the Strudel engine check)"
fi
