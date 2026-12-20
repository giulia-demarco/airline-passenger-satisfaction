#!/bin/bash
# deck.html → PDF 16:9 con Chrome headless (nome file richiesto dal brief)
set -e
cd "$(dirname "$0")"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --print-to-pdf="Progetto Finale Data Science di Giulia De Marco.pdf" \
  "file://$PWD/deck.html" 2>/dev/null
echo "PDF: $PWD/Progetto Finale Data Science di Giulia De Marco.pdf"
