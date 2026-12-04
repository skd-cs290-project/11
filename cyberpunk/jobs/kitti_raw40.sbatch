#!/bin/bash
#SBATCH --job-name=cs290-kitti-raw40
#SBATCH --partition=critical
#SBATCH --account=hexm-critical
#SBATCH --gres=gpu:NVIDIAA40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/fuyj2026/cs290-cyberpunk/runs/kitti-raw40-%j.out
#SBATCH --error=/public/home/fuyj2026/cs290-cyberpunk/runs/kitti-raw40-%j.err

set -euo pipefail
source /public/home/fuyj2026/miniconda3/etc/profile.d/conda.sh
conda activate cs290
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ROOT=/public/home/fuyj2026/cs290-cyberpunk/CS290-main/pipeline
SUBMISSION=/public/home/fuyj2026/cs290-cyberpunk/submissions/kitti-raw40-20261203-v1
DATA=/public/home/fuyj2026/cs290-cyberpunk/data/kitti-raw40-20261203-v1
OUT=/public/home/fuyj2026/cs290-cyberpunk/runs/kitti-raw40-${SLURM_JOB_ID}
mkdir -p "$OUT"
echo "JOB=$SLURM_JOB_ID NODE=$(hostname) ENV=$CONDA_DEFAULT_ENV PYTHON=$(command -v python)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python - <<'PY'
import torch
assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
x=torch.randn(128,128,device='cuda')
assert torch.isfinite((x@x).mean())
print('CUDA PASS',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),flush=True)
PY
cp "$SUBMISSION/run.sbatch" "$OUT/submitted.sbatch"
python "$SUBMISSION/sms_dataset_pilot.py" --root "$ROOT" --data "$DATA" --sms-upstream "$SUBMISSION" --out "$OUT"
