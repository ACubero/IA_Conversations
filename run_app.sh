#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"

if [[ -f "$VENV_DIR/bin/activate" ]]; then
  # Activate venv if present
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

exec python "$SCRIPT_DIR/app.py"
