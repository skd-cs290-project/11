#!/usr/bin/env bash
set -euo pipefail
cd "$1"
work=$2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
trap 'echo "Diagnostic stopped at line $LINENO. Snapshots and logs are retained." >&2' ERR
echo "Diagnostic job ${SLURM_JOB_ID:?} on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
.venv/bin/python sms_diagnostic.py run \
    --original "$PWD/runs/pilot01" --previous "$PWD/runs/pilot01-inference" --work "$work"
