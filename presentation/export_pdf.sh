#!/usr/bin/env bash
# AI-assisted (Claude): exports the deck to PDF (hero animations as a still frame, all fragments shown).
# Run from anywhere while present.cmd (or `python -m http.server 8766`) is serving this folder.
# A separate Chrome profile avoids clashing with an open Chrome. index.html shims requestAnimationFrame
# in print mode: without it this headless export printed a blank page (reveal.js waits for frames).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
chrome="/c/Program Files/Google/Chrome/Application/chrome.exe"
timeout 180 "$chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --user-data-dir="$(cygpath -wa "$TEMP")\deck-export-chrome" --virtual-time-budget=10000 \
  --print-to-pdf="$(cygpath -wa "$here")\deck.pdf" "http://127.0.0.1:8766/index.html?print-pdf"
echo "wrote $here/deck.pdf"
