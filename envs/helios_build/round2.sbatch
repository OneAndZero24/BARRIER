#!/bin/bash -l
#SBATCH -J smoke-round2
#SBATCH --export=NONE
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --qos=now
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=110G
#SBATCH --time=01:30:00
#SBATCH -o /net/scratch/hscra/plgrid/plgmiksa/envbuild/smoke-round2-%j.log
# Helios allows one --qos=now job per user, so the DDPM fix/merge and the SD smoke share one allocation.
B=/net/scratch/hscra/plgrid/plgmiksa/BARRIER/envs/helios_build
bash -l $B/ddpm_fix_merge.sh
OMP_NUM_THREADS=16 bash -l $B/smoke_sd.sbatch
