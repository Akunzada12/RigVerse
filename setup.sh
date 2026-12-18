#!/usr/bin/env bash
# One-time setup on macOS / Linux (Python 3.11).
set -e
cd "$(dirname "$0")"
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download_model.py
echo "Done. Start with: ./run.sh"
