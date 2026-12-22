#!/bin/bash
#SBATCH --job-name=smoke-ddpm
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --account=plgunhype-gpu-a100
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --output=/net/tscratch/people/plgmiksa/envbuild/logs/%x-%j.out
set -uo pipefail
# (cuda libs installed by smoke_all)
source /net/tscratch/people/plgmiksa/BARRIER/envs/activate_ddpm_athena.sh
echo "host $(hostname) $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
which python; python -V
python -u /net/tscratch/people/plgmiksa/envbuild/smoke_ddpm.py
echo "=== pytest"
cd $BARRIER_ROOT && python -m pytest -q tests/test_core_untouched.py tests/test_preservers.py
echo "pytest rc=$?"
