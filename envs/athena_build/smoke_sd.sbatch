#!/bin/bash
#SBATCH --job-name=smoke-sd
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --account=plgunhype-gpu-a100
#SBATCH --time=00:40:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/net/tscratch/people/plgmiksa/envbuild/logs/%x-%j.out
set -uo pipefail
source /net/tscratch/people/plgmiksa/BARRIER/envs/activate_sd_athena.sh
echo "host $(hostname) $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
which python; python -V
python -u /net/tscratch/people/plgmiksa/envbuild/smoke_sd.py
echo "rc=$?"
