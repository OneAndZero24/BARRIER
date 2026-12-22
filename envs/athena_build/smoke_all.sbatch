#!/bin/bash
#SBATCH --job-name=smoke-all
#SBATCH --partition=plgrid-now
#SBATCH --account=plgunhype-gpu-a100
#SBATCH --time=00:55:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/net/tscratch/people/plgmiksa/envbuild/logs/%x-%j.out
# plgrid-now: 1 job/user, 1h max -> ddpm + sd smoke tests sequentially in one job
set -uo pipefail
E=/net/tscratch/people/plgmiksa/envbuild
J=$SLURM_JOB_ID
bash $E/ddpm_tf_cudalibs.sh > $E/logs/ddpm_tf_cudalibs.$J.log 2>&1; echo "cudalibs rc=$?"
bash $E/sd_diffusers_fix.sh > $E/logs/sd_diffusers_fix.$J.log 2>&1; echo "diffusers fix rc=$?"
echo "##### compute_fid_full direct $(date)"
( source /net/tscratch/people/plgmiksa/BARRIER/envs/activate_ddpm_athena.sh; which ptxas; cd $SCRATCH/assets/tf_fid && \
  python $BARRIER_ROOT/DDPM/compute_fid_full.py --ref_dir $SCRATCH/smoke/ddpm/ref --sample_dir $SCRATCH/smoke/ddpm/sample ) > $E/logs/cff.$J.log 2>&1; echo "cff rc=$?"
echo "##### DDPM $(date)"
bash $E/smoke_ddpm.sbatch > $E/logs/smoke-ddpm-$J.out 2>&1; echo "ddpm smoke rc=$?"
echo "##### SD $(date)"
bash $E/smoke_sd.sbatch > $E/logs/smoke-sd-$J.out 2>&1; echo "sd smoke rc=$?"
echo "##### end $(date)"
