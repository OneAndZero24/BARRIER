#!/bin/bash
#SBATCH -J attacks-smoke
#SBATCH -p plgrid-now
#SBATCH -A plgunhype-gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH -o /net/tscratch/people/plgmiksa/envbuild/logs/attacks-smoke-%j.out
# Athena attack smoke (SD: erased, RAB, UD, CCE on the 6-step esdu/B smoke checkpoint), in the job's sd env with
# the attacks conda env ($SCRATCH/envs/attacks, envs/attacks-x86_64.yml) for the UD / CCE subprocesses.
#   sbatch envs/attacks_build/athena_smoke.sbatch   (plgrid-now: 1 job, 1 h; or -p plgrid-gpu-a100)
set -uo pipefail
export SCRATCH=/net/tscratch/people/plgmiksa BARRIER_ROOT=/net/tscratch/people/plgmiksa/BARRIER
SD_UP="${SD_UP:-$SCRATCH/barrier/smoke/sd/runs/sd.esdu.B.s0/83da3c7f6541}"
nvidia-smi -L
set +u; source "$BARRIER_ROOT/envs/activate_sd_athena.sh"; set -u
bash "$BARRIER_ROOT/envs/attacks_build/smoke.sh" sd.esdu.B.s0.attack "$SD_UP" 1
rc=$?; echo "[smoke] rc=$rc"; exit $rc
