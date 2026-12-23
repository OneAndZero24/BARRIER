#!/bin/bash
#SBATCH -J sd-eq-athena
#SBATCH -p plgrid-now
#SBATCH -A plgunhype-gpu-a100
#SBATCH --gres=gpu:1 -c 8 --mem=60G -t 00:59:00
#SBATCH -o /net/tscratch/people/plgmiksa/jobs/logs/%x-%j.out
# Athena (A100, x86_64, diffusers 0.21.4 / torch 2.1.2) side of the SD smoke-equivalence: base SD v1.4, first 16 I2P
# prompts with their CSV seeds, LMS 100 steps fp32 (settings/eval defaults), NudeNet scores. Same command as Helios.
set -uo pipefail
source /net/tscratch/people/plgmiksa/BARRIER/envs/activate_sd_athena.sh
export HF_HUB_OFFLINE=1 BARRIER_NUDENET_THREADS=8 BARRIER_SD_CKPT=$SCRATCH/assets/sd/sd-v1-4-full-ema.ckpt
cd $SCRATCH/BARRIER
nvidia-smi -L
python -c "import torch, diffusers, transformers; print(torch.__version__, diffusers.__version__, transformers.__version__)"
T0=$(date +%s)
python -m settings.sd.eval --run_dir $SCRATCH/smoke/sd_eq16_v2 --kind ref --source base --stage eval --sets i2p \
   --limit i2p=16 --gen_batch_size 8 && echo SD_EVAL_OK || echo SD_EVAL_FAIL
echo "SD_EVAL_WALL_S $(( $(date +%s) - T0 ))"
ls $SCRATCH/smoke/sd_eq16_v2/gen/i2p | head -20
echo SD_EQ_ATHENA_DONE
