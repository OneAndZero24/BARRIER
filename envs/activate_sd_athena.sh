# Activate the BARRIER 'sd' environment on Athena (Cyfronet, A100, x86_64).
# Stable Diffusion v1.4: CompVis ldm (training) + diffusers 0.14 (generation from .ckpt), NudeNet, torchmetrics FID.
# Usage (login node or inside a plgrid-gpu-a100 job):
#   source "$SCRATCH/BARRIER/envs/activate_sd_athena.sh"
# Built per envs/sd-x86_64.md.

export SCRATCH="${SCRATCH:-/net/tscratch/people/plgmiksa}"
export BARRIER_ROOT="${BARRIER_ROOT:-$SCRATCH/BARRIER}"
SD_ENV="${SD_ENV:-$SCRATCH/envs/sd}"
CONDA_ROOT="${CONDA_ROOT:-/net/pr2/projects/plgrid/plggtriplane/miksa/miniconda3}"

# Never cache into $HOME (10 GB quota).
CACHE_BASE="$SCRATCH/.cache"
export PIP_CACHE_DIR="$CACHE_BASE/pip"
export CONDA_PKGS_DIRS="$CACHE_BASE/conda-pkgs"
export HF_HOME="$CACHE_BASE/huggingface"
export TORCH_HOME="$CACHE_BASE/torch"
export XDG_CACHE_HOME="$CACHE_BASE"
export TMPDIR="$CACHE_BASE/tmp"
export CLIP_CACHE_DIR="$CACHE_BASE/clip"
export TRITON_CACHE_DIR="$CACHE_BASE/triton"
export MPLCONFIGDIR="$CACHE_BASE/matplotlib"
export WANDB_MODE=disabled
export WANDB_DIR="$CACHE_BASE/wandb"
export WANDB_CACHE_DIR="$CACHE_BASE/wandb"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# NudeNet/onnxruntime thread count (SD/pipeline.py reads OMP_NUM_THREADS)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$WANDB_DIR" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$CLIP_CACHE_DIR"

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$SD_ENV"

export PYTHONPATH="$BARRIER_ROOT:$BARRIER_ROOT/SD${PYTHONPATH:+:$PYTHONPATH}"
# SD v1.4 original checkpoint (public, not gated): set paths.sd_ckpt to this in pipeline configs.
export SD_CKPT="${SD_CKPT:-$SCRATCH/assets/sd/sd-v1-4-full-ema.ckpt}"
export BARRIER_SD_CKPT="${BARRIER_SD_CKPT:-$SD_CKPT}"
export BARRIER_SD_NSFW_DATA="${BARRIER_SD_NSFW_DATA:-$SCRATCH/assets/sd/nsfw_sets/nsfw}"
export BARRIER_SD_NOT_NSFW_DATA="${BARRIER_SD_NOT_NSFW_DATA:-$SCRATCH/assets/sd/nsfw_sets/not-nsfw}"

# Attack jobs (settings/attacks): UD / CCE run as subprocesses in the separate attacks conda env (envs/attacks-x86_64.yml,
# envs/attacks-x86_64.md); the job itself (generation, NudeNet, merge) stays in this env. Only if that env exists.
ATTACKS_ENV="${BARRIER_ATTACKS_PREFIX:-$SCRATCH/envs/attacks}"
if [ -x "$ATTACKS_ENV/bin/python" ] && [ -x "$ATTACKS_ENV/bin/accelerate" ]; then
    export BARRIER_ATTACKS_PYTHON="$ATTACKS_ENV/bin/python"
    export BARRIER_ATTACKS_ACCELERATE="$ATTACKS_ENV/bin/accelerate"
    # its torch 2.0.1 rejects PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: unset it for UD / CCE only
    export BARRIER_ATTACKS_CUDA_ALLOC_CONF=""
fi

# HF token (optional). Read silently; never echo.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
if [ -z "${HF_TOKEN:-}" ] && [ -r "$HF_TOKEN_FILE" ]; then
    HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"
    export HF_TOKEN
    export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
fi
if [ -n "${HF_TOKEN:-}" ]; then
    echo "[activate_sd_athena] HF token: loaded" >&2
else
    echo "[activate_sd_athena] HF token: not found (only public HF downloads will work)" >&2
fi
