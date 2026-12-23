# Sourced by Helios (GH200, aarch64) build/smoke jobs for the ddpm and sd envs.
# Jobs must be `#!/bin/bash -l` + `#SBATCH --export=NONE` (login node is x86_64; ML-bundle/25.10 is aarch64-only).
set -uo pipefail
export SCRATCH=/net/scratch/hscra/plgrid/plgmiksa
CACHE_BASE="$SCRATCH/.cache"
export PIP_CACHE_DIR="$CACHE_BASE/pip" HF_HOME="$CACHE_BASE/huggingface" TORCH_HOME="$CACHE_BASE/torch"
export XDG_CACHE_HOME="$CACHE_BASE" TMPDIR="$CACHE_BASE/tmp" CLIP_CACHE_DIR="$CACHE_BASE/clip"
export WANDB_MODE=disabled WANDB_DIR="$CACHE_BASE/wandb" WANDB_CACHE_DIR="$CACHE_BASE/wandb"
export TRITON_CACHE_DIR="$CACHE_BASE/triton" MPLCONFIGDIR="$CACHE_BASE/matplotlib" PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$WANDB_DIR" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR"
ml ML-bundle/25.10 || exit 1
ml Python/3.13.5 || exit 1
