# Activate the BARRIER 'ddpm' environment on Helios (GH200, aarch64).
# DDPM (CIFAR-10 conditional DDPM, settings.ddpm.run) + the guided-diffusion TF evaluator on TF 2.20 **CPU**
# (no TF GPU wheels exist for aarch64; equivalence with Athena TF-GPU: docs/icml2027/FID_EQUIVALENCE.md).
# Usage (inside a plgrid-gpu-gh200 job; the login node is x86_64 and cannot load ML-bundle/25.10):
#   source "$SCRATCH/BARRIER/envs/activate_ddpm_helios.sh"
# Built per envs/ddpm-aarch64.md.

export SCRATCH="${SCRATCH:-/net/scratch/hscra/plgrid/plgmiksa}"
export BARRIER_ROOT="${BARRIER_ROOT:-$SCRATCH/BARRIER}"
DDPM_VENV="${DDPM_VENV:-$SCRATCH/envs/ddpm}"

if [ "$(uname -m)" != "aarch64" ]; then
    echo "[activate_ddpm_helios] WARNING: $(uname -m) host; this env is aarch64-only (run inside a plgrid-gpu-gh200 job)." >&2
fi

module load ML-bundle/25.10 >/dev/null 2>&1 || ml ML-bundle/25.10
module load Python/3.13.5 >/dev/null 2>&1 || ml Python/3.13.5
# shellcheck disable=SC1091
source "$DDPM_VENV/bin/activate"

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
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"
# The DDPM code calls torch.load() without weights_only; torch>=2.6 defaults to weights_only=True.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
# TF-CPU evaluator: Inception graph + explicit thread count (settings/eval/fid_backend.py reads these).
export BARRIER_TF_INCEPTION_PB="${BARRIER_TF_INCEPTION_PB:-$SCRATCH/assets/tf_fid/classify_image_graph_def.pb}"
export BARRIER_TF_THREADS="${BARRIER_TF_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
# Per-cluster DDPM asset paths (not part of the config hash; settings/ddpm/README.md)
A="$SCRATCH/assets/ddpm"
export BARRIER_DDPM_CLASSIFIER="${BARRIER_DDPM_CLASSIFIER:-$A/cifar10_resnet34.pth}"
export BARRIER_DDPM_REF_DIR="${BARRIER_DDPM_REF_DIR:-$A/cifar10_without_label_0}"
export BARRIER_DDPM_DATA="${BARRIER_DDPM_DATA:-$A/data}"
export BARRIER_DDPM_CKPT="${BARRIER_DDPM_CKPT:-$BARRIER_ROOT/DDPM.pth}"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$WANDB_DIR" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$CLIP_CACHE_DIR"

export PYTHONPATH="$BARRIER_ROOT:$BARRIER_ROOT/DDPM${PYTHONPATH:+:$PYTHONPATH}"

# classification setting (settings/cls): CIFAR root and the once-trained base ResNet-18
export BARRIER_CLS_DATA="${BARRIER_CLS_DATA:-$SCRATCH/assets/ddpm/data}"
export BARRIER_CLS_BASE_CKPT="${BARRIER_CLS_BASE_CKPT:-$SCRATCH/assets/cls/resnet18_cifar100_base.pth}"
# CIFAR-10 ResNet-18 base for analysis/principal_angles (Classification/README.md recipe, D39)
if [ -f "$SCRATCH/assets/cls/cifar10_rn18/0checkpoint.pth.tar" ]; then
    export BARRIER_CLS10_CKPT="${BARRIER_CLS10_CKPT:-$SCRATCH/assets/cls/cifar10_rn18/0checkpoint.pth.tar}"
    export BARRIER_CLS10_DATA="${BARRIER_CLS10_DATA:-$SCRATCH/assets/ddpm/data}"
fi
