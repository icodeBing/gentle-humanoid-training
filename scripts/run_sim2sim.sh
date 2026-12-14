#!/usr/bin/env bash
set -euo pipefail
SIM2SIM_SCRIPT="$(readlink -f -- "${BASH_SOURCE[0]}")"
SIM2SIM_ROOT="$(cd -- "$(dirname -- "$SIM2SIM_SCRIPT")/.." && pwd)"
SIM2SIM_ENV="${SIM2SIM_ENV:-$HOME/.local/share/gentle-sim2sim/venv}"
if [[ ! -x "$SIM2SIM_ENV/bin/python" ]]; then
  printf 'Runtime not installed. Run: bash "%s/scripts/setup_sim2sim.sh"\n' "$SIM2SIM_ROOT" >&2
  exit 1
fi
# Plain --headless uses no renderer. Video can use a small EGL context without
# the RTX renderer or the CUDA runtime; the GUI uses the desktop OpenGL context.
if [[ " $* " == *" --headless "* && " $* " == *" --video "* ]]; then
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi
exec "$SIM2SIM_ENV/bin/python" "$SIM2SIM_ROOT/scripts/sim2sim.py" "$@"
