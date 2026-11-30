#!/usr/bin/env bash
set -euo pipefail
cd "$1"
work=$2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
trap 'echo "Hard-case SMS job stopped at line $LINENO; snapshots remain available." >&2' ERR
echo "Hard-case SMS job ${SLURM_JOB_ID:?} on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
.venv/bin/python sms_hardcase.py run \
    --original "$PWD/runs/pilot01" --previous "$PWD/runs/pilot01-inference" --work "$work"
