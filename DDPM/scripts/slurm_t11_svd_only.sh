#!/bin/bash
# ============================================================================
# SLURM array job – Table 11 "SVD only" rerun (DDPM, CIFAR-10, forget airplane)
# ============================================================================
# "SVD only" = the projection terms L_mean + L_res with the interval terms
# (L_low, L_high) disabled:  ablation_regions.py --interval_mode off.
#
# The original Table 11 hyperparameters are lost (the run came from a wandb
# bayes sweep of pipeline.py, sweep svd-noia-bayes-50, whose runs do not match
# the table row), so everything is held at the lambda trade-off recipe
# (scripts/slurm_ddpm_lambda_sweep.sh, lambda_sweep/plots/summary.csv):
#   targets = self-attention QKV projections + class-embedding MLP (17 layers)
#   k = 32, Adam, lr = 1e-4, 3000 steps, RL objective, no remain-set loss,
#   actual-bounds envelope, L_mean + L_res on, same UA / RA / FID protocol.
#
# Swept: lambda in {0.01, 0.1, 1, 10, 30, 50, 100} x seeds {0, 1, 2}
#        = 21 jobs (array 0-20).  Each job writes <RESULTS_DIR>/runs/*/rows.json
#
# Overrides (env, exported at submit time):
#   REPO=         checkout of branch t11-svd-only   (default $HOME/InTAct-Unl-t11)
#   RESULTS_DIR=  default /shared/results/common/miksa/intact/DDPM/t11_svd_only
#   LAMBDAS="..." SEEDS="..."   (keep --array in sync: n_lambdas * n_seeds - 1)
#
# Usage: see DDPM/T11_SVD_ONLY.md
# ============================================================================
#SBATCH --job-name=t11-svd-only
#SBATCH --qos=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --partition=rtx4090_batch
#SBATCH --exclude=dgx1,dgx2
#SBATCH --array=0-20
#SBATCH --requeue
#SBATCH -o /shared/results/common/miksa/intact/DDPM/slurm_logs/t11_svd_only.%A_%a.out

set -euo pipefail
ts() { echo "[$(date '+%F %T')] $*"; }
ts "job start on $(hostname)"

REPO=${REPO:-$HOME/InTAct-Unl-t11}
RESULTS_DIR=${RESULTS_DIR:-/shared/results/common/miksa/intact/DDPM/t11_svd_only}
read -r -a LAMBDAS <<< "${LAMBDAS:-0.01 0.1 1 10 30 50 100}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"
N_SEED=${#SEEDS[@]}
IDX=${SLURM_ARRAY_TASK_ID}
LAM=${LAMBDAS[$((IDX / N_SEED))]}
SEED=${SEEDS[$((IDX % N_SEED))]}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate /shared/results/common/miksa/envs/salun-ddpm2
ts "env activated"

# CUDA smoke test.  salun-ddpm2 has torch 2.7.1+cu128, which needs compute
# capability >= 7.5 (V100 = 7.0 fails with "no kernel image"); the run peaks
# at ~16.7 GB.  Exit 3 = unusable card -> requeue; anything else = failure.
set +e
python - <<'PYEOF'
import sys, time
t0 = time.time()
import torch
print(f"torch {torch.__version__} imported in {time.time() - t0:.1f}s", flush=True)
if not torch.cuda.is_available():
    print("SMOKE FAIL: CUDA not available", flush=True); sys.exit(1)
cap = torch.cuda.get_device_capability()
mem = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"GPU {torch.cuda.get_device_name()} capability {cap[0]}.{cap[1]} {mem:.1f} GiB", flush=True)
if cap < (7, 5) or mem < 20:
    print("SMOKE FAIL: need compute capability >= 7.5 and >= 20 GiB", flush=True); sys.exit(3)
try:
    a = torch.randn(1024, 1024, device="cuda")
    s = float((a @ a).sum()); torch.cuda.synchronize()
except Exception as e:
    print(f"SMOKE FAIL: CUDA matmul failed: {e}", flush=True); sys.exit(1)
print(f"SMOKE OK (matmul sum {s:.3e})", flush=True)
PYEOF
SMOKE=$?
set -e
if [ ${SMOKE} -eq 3 ]; then
    ATTEMPT=${SLURM_RESTART_COUNT:-0}
    if [ "${ATTEMPT}" -lt "${MAX_REQUEUE:-20}" ]; then
        ts "unusable GPU, requeueing (attempt $((ATTEMPT + 1)))"
        scontrol requeue "${SLURM_JOB_ID}"
        exit 0
    fi
    ts "giving up after ${ATTEMPT} requeues"; exit 1
elif [ ${SMOKE} -ne 0 ]; then
    ts "CUDA smoke test failed (exit ${SMOKE})"; exit ${SMOKE}
fi
ts "smoke test passed"

cd ${REPO}/DDPM
export PYTHONPATH=${PYTHONPATH:-}:${REPO}/
export HF_HOME="/shared/results/common/miksa/.cache/huggingface"
export TORCH_HOME="/shared/results/common/miksa/.cache/torch"
export XDG_CACHE_HOME="/shared/results/common/miksa/.cache"
export WANDB_DIR="/shared/results/common/miksa/.cache/wandb"

ts "Table 11 SVD only: lambda=${LAM} seed=${SEED} (array ${SLURM_ARRAY_JOB_ID}_${IDX}) results=${RESULTS_DIR}"
python ablation_regions.py \
    --experiment lambda_sweep \
    --region_mode two_corner \
    --interval_mode off \
    --lambda ${LAM} \
    --seed ${SEED} \
    --config configs/pipeline_fulleval.yaml \
    --n_iters 3000 \
    --results_dir ${RESULTS_DIR}

ts "ablation_regions.py finished (lambda=${LAM} seed=${SEED})"
