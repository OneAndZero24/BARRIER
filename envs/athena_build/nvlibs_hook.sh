# conda activate.d hook: expose pip-installed NVIDIA CUDA 11.8 libs (nvidia-*-cu11 wheels) to TensorFlow,
# and ptxas (nvidia-cuda-nvcc-cu11) for XLA.
export _BARRIER_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export _BARRIER_OLD_PATH="$PATH"
for _d in "$CONDA_PREFIX"/lib/python3.10/site-packages/nvidia/*/lib; do
  [ -d "$_d" ] && LD_LIBRARY_PATH="$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
_d="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin"
[ -d "$_d" ] && PATH="$_d:$PATH"
export LD_LIBRARY_PATH PATH; unset _d
