#!/usr/bin/env bash
# Run on the GPU server after installing requirements-mjlab.txt.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
settle_python="${SETTLE_PYTHON:-.venv-mjlab/bin/python}"
settle_device="${SETTLE_DEVICE:-cuda:0}"
settle_output="${SETTLE_SMOKE_DIR:-outputs/mjlab/smoke_$(date +%Y%m%d_%H%M%S)}"
"$settle_python" scripts/check_mjlab.py --device "$settle_device"
"$settle_python" scripts/train_mjlab.py --phase train --device "$settle_device" \
  --num-envs 4 --iterations 2 --steps-per-env 8 --minibatches 2 \
  --save-interval 1 --log-dir "$settle_output/teacher"
"$settle_python" scripts/train_mjlab.py --phase train --resume --device "$settle_device" \
  --num-envs 4 --iterations 1 --steps-per-env 8 --minibatches 2 \
  --checkpoint "$settle_output/teacher/checkpoint_final.pt" --log-dir "$settle_output/resume"
"$settle_python" scripts/train_mjlab.py --phase adapt --device "$settle_device" \
  --num-envs 4 --iterations 2 --steps-per-env 8 --minibatches 2 \
  --checkpoint "$settle_output/resume/checkpoint_final.pt" --log-dir "$settle_output/adapt"
"$settle_python" scripts/train_mjlab.py --phase finetune --device "$settle_device" \
  --num-envs 4 --iterations 2 --steps-per-env 8 --minibatches 2 \
  --checkpoint "$settle_output/adapt/checkpoint_final.pt" --log-dir "$settle_output/student"
"$settle_python" - "$settle_output/student/student_policy.pt" <<'PY'
import sys
import torch
policy = torch.jit.load(sys.argv[1])
width = policy.normalizer._mean.shape[-1]
action = policy(torch.zeros(2, width))
assert action.shape == (2, 29) and torch.isfinite(action).all()
print("PASS: three phases, checkpoint resume, student export with policy-only input")
PY
