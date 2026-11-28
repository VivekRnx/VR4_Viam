#!/usr/bin/env bash
# One-time setup on Linux/macOS: venv + deps + .env
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt -q
[[ -f .env ]] || cp .env.example .env
echo "Done. Edit .env, then:  source .venv/bin/activate && python -m orchestrator --dry-run pack 'place the ball'"
