#!/usr/bin/env bash
# Deja una máquina nueva lista para producir. Se puede repetir sin problema.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -q numpy pillow scipy opencv-python-headless faster-whisper
[ -x .venv-voz/bin/python ] || python3 -m venv .venv-voz
.venv-voz/bin/pip install -q -r motor/requisitos-voz.txt
echo LISTO
