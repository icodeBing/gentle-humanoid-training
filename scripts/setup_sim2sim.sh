#!/usr/bin/env bash
set -euo pipefail
SIM2SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SIM2SIM_ENV="${SIM2SIM_ENV:-$HOME/.local/share/gentle-sim2sim/venv}"
SIM2SIM_PYTHON="${SIM2SIM_PYTHON:-/usr/bin/python3}"
"$SIM2SIM_PYTHON" -m venv "$SIM2SIM_ENV"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$SIM2SIM_ENV/bin/python" -r "$SIM2SIM_ROOT/requirements-sim2sim.txt"
else
  "$SIM2SIM_ENV/bin/python" -m pip install -r "$SIM2SIM_ROOT/requirements-sim2sim.txt"
fi
cd "$SIM2SIM_ROOT"
"$SIM2SIM_ENV/bin/python" -m sim2sim.build_asset
printf '\nReady. Run: %s/bin/python scripts/sim2sim.py --export-dir /path/to/export\n' "$SIM2SIM_ENV"

mkdir -p "$HOME/.local/bin"
if [[ ! -e "$HOME/.local/bin/gentle-sim2sim" || -L "$HOME/.local/bin/gentle-sim2sim" ]]; then
  ln -sfn "$SIM2SIM_ROOT/scripts/run_sim2sim.sh" "$HOME/.local/bin/gentle-sim2sim"
  printf 'Shortcut installed: gentle-sim2sim --export-dir /path/to/export\n'
fi
