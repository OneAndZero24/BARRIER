#!/bin/bash
#SBATCH --job-name=envbuild
#SBATCH --partition=plgrid-gpu-a100
#SBATCH --account=plgunhype-gpu-a100
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/net/tscratch/people/plgmiksa/envbuild/logs/%x-%j.out
set -uo pipefail
cd /net/tscratch/people/plgmiksa/envbuild
echo "start $(date) on $(hostname)"; nvidia-smi -L
source common.sh
# conda creates sequentially (parallel creates race on the shared pkgs cache)
[ -x $SCRATCH/envs/ddpm/bin/python ] || conda create -y -p $SCRATCH/envs/ddpm --override-channels -c conda-forge python=3.10 pip
[ -x $SCRATCH/envs/sd/bin/python ] || conda create -y -p $SCRATCH/envs/sd --override-channels -c conda-forge python=3.10 pip git
echo "conda creates done $(date)"
bash build_ddpm.sh > logs/build_ddpm.$SLURM_JOB_ID.log 2>&1 &
P1=$!
bash build_sd.sh > logs/build_sd.$SLURM_JOB_ID.log 2>&1 &
P2=$!
wait $P1; echo "ddpm rc=$?"; wait $P2; echo "sd rc=$?"
echo "end $(date)"
