# Activate the BARRIER 'sd' environment on Helios (GH200, aarch64).
# Stable Diffusion v1.4: CompVis ldm (settings/sd/train.py) + diffusers (settings/sd/eval.py), NudeNet (CPU onnxruntime),
# torchmetrics FID, CLIP, LPIPS.
# Usage (inside a plgrid-gpu-gh200 job; the login node is x86_64 and cannot load ML-bundle/25.10):
#   source "$SCRATCH/BARRIER/envs/activate_sd_helios.sh"
# Built per envs/sd-aarch64.md.

export SCRATCH="${SCRATCH:-/net/scratch/hscra/plgrid/plgmiksa}"
export BARRIER_ROOT="${BARRIER_ROOT:-$SCRATCH/BARRIER}"
SD_VENV="${SD_VENV:-$SCRATCH/envs/sd}"

if [ "$(uname -m)" != "aarch64" ]; then
    echo "[activate_sd_helios] WARNING: $(uname -m) host; this env is aarch64-only (run inside a plgrid-gpu-gh200 job)." >&2
fi

module load ML-bundle/25.10 >/dev/null 2>&1 || ml ML-bundle/25.10
module load Python/3.13.5 >/dev/null 2>&1 || ml Python/3.13.5
# shellcheck disable=SC1091
source "$SD_VENV/bin/activate"

# Never cache into $HOME (10 GB quota).
CACHE_BASE="$SCRATCH/.cache"
export PIP_CACHE_DIR="$CACHE_BASE/pip"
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
# CompVis ckpt.pth files and old pickles: torch>=2.6 defaults torch.load(weights_only=True).
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
# NudeNet/onnxruntime: explicit intra-op thread count (GH200 nodes print pthread_setaffinity errors otherwise).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export BARRIER_NUDENET_THREADS="${BARRIER_NUDENET_THREADS:-$OMP_NUM_THREADS}"
# SD v1.4 original checkpoint (CompVis training path) and the diffusers base (eval path; HF cache, same snapshot on Athena).
export SD_CKPT="${SD_CKPT:-$SCRATCH/assets/sd/sd-v1-4-full-ema.ckpt}"
export BARRIER_SD_CKPT="${BARRIER_SD_CKPT:-$SD_CKPT}"
# 800+800 training sets (settings/sd/make_nsfw_sets.py, converted non-EMA base, D28)
export BARRIER_SD_NSFW_DATA="${BARRIER_SD_NSFW_DATA:-$SCRATCH/assets/sd/nsfw_sets/nsfw}"
export BARRIER_SD_NOT_NSFW_DATA="${BARRIER_SD_NOT_NSFW_DATA:-$SCRATCH/assets/sd/nsfw_sets/not-nsfw}"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$WANDB_DIR" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$CLIP_CACHE_DIR"

export PYTHONPATH="$BARRIER_ROOT:$BARRIER_ROOT/SD${PYTHONPATH:+:$PYTHONPATH}"

# Attack jobs (settings/attacks): UD / CCE run as subprocesses in the attacks overlay venv (sd venv + fastargs & co.,
# envs/attacks-aarch64.md); the job itself (generation, NudeNet, merge) stays in this env. Only if that env exists.
ATTACKS_ENV="${BARRIER_ATTACKS_VENV:-$SCRATCH/envs/attacks}"
if [ -x "$ATTACKS_ENV/bin/python" ] && [ -x "$ATTACKS_ENV/bin/accelerate" ]; then
    export BARRIER_ATTACKS_PYTHON="$ATTACKS_ENV/bin/python"
    export BARRIER_ATTACKS_ACCELERATE="$ATTACKS_ENV/bin/accelerate"
fi

# HF token (optional). Read silently; never echo.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
if [ -z "${HF_TOKEN:-}" ] && [ -r "$HF_TOKEN_FILE" ]; then
    HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"
    export HF_TOKEN
    export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
fi
