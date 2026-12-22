# sourced by envbuild jobs
export SCRATCH=/net/tscratch/people/plgmiksa
export CACHE_BASE=$SCRATCH/.cache
export PIP_CACHE_DIR=$CACHE_BASE/pip CONDA_PKGS_DIRS=$CACHE_BASE/conda-pkgs
export HF_HOME=$CACHE_BASE/huggingface TORCH_HOME=$CACHE_BASE/torch XDG_CACHE_HOME=$CACHE_BASE
export TMPDIR=$CACHE_BASE/tmp CLIP_CACHE_DIR=$CACHE_BASE/clip WANDB_MODE=disabled
export PYTHONNOUSERSITE=1
mkdir -p $PIP_CACHE_DIR $CONDA_PKGS_DIRS $HF_HOME $TORCH_HOME $TMPDIR $CLIP_CACHE_DIR $SCRATCH/envs
CONDA_ROOT=/net/pr2/projects/plgrid/plggtriplane/miksa/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
TORCH_IDX=https://download.pytorch.org/whl/cu118
