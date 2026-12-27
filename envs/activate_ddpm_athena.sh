# Activate the BARRIER 'ddpm' environment on Athena (Cyfronet, A100, x86_64).
# DDPM (CIFAR-10 conditional DDPM + guided-diffusion TF-GPU evaluator) and Classification.
# Usage (login node or inside a plgrid-gpu-a100 job):
#   source "$SCRATCH/BARRIER/envs/activate_ddpm_athena.sh"
# Built per envs/ddpm-x86_64.md.

export SCRATCH="${SCRATCH:-/net/tscratch/people/plgmiksa}"
export BARRIER_ROOT="${BARRIER_ROOT:-$SCRATCH/BARRIER}"
DDPM_ENV="${DDPM_ENV:-$SCRATCH/envs/ddpm}"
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
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$WANDB_DIR" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$CLIP_CACHE_DIR"

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
# The env's etc/conda/activate.d hook prepends site-packages/nvidia/*/lib (CUDA 11.8 libs shipped
# with the torch cu118 wheels) to LD_LIBRARY_PATH so TensorFlow 2.12 finds cudart/cublas/cudnn.
conda activate "$DDPM_ENV"

export PYTHONPATH="$BARRIER_ROOT:$BARRIER_ROOT/DDPM${PYTHONPATH:+:$PYTHONPATH}"

# HF token (optional). Read silently; never echo.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
if [ -z "${HF_TOKEN:-}" ] && [ -r "$HF_TOKEN_FILE" ]; then
    HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"
    export HF_TOKEN
    export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
fi
if [ -n "${HF_TOKEN:-}" ]; then
    echo "[activate_ddpm_athena] HF token: loaded" >&2
else
    echo "[activate_ddpm_athena] HF token: not found (only public HF downloads will work)" >&2
fi

# classification setting (settings/cls): CIFAR root and the once-trained base ResNet-18
export BARRIER_CLS_DATA="${BARRIER_CLS_DATA:-$SCRATCH/assets/ddpm/data}"
export BARRIER_CLS_BASE_CKPT="${BARRIER_CLS_BASE_CKPT:-$SCRATCH/assets/cls/resnet18_cifar100_base.pth}"
# CIFAR-10 ResNet-18 base for analysis/principal_angles (Classification/README.md recipe, D39)
if [ -f "$SCRATCH/assets/cls/cifar10_rn18/0checkpoint.pth.tar" ]; then
    export BARRIER_CLS10_CKPT="${BARRIER_CLS10_CKPT:-$SCRATCH/assets/cls/cifar10_rn18/0checkpoint.pth.tar}"
    export BARRIER_CLS10_DATA="${BARRIER_CLS10_DATA:-$SCRATCH/assets/ddpm/data}"
fi
