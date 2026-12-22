#!/bin/bash
# The download.pytorch.org cu118 torch wheels bundle CUDA libs inside torch/lib (hash-renamed),
# so TF 2.12 needs its own CUDA 11.8 runtime: pip nvidia-*-cu11 wheels (exposed via activate.d hook).
# cuDNN must be 8.7.0.84 (= what torch 2.1.2+cu118 was compiled against): torch dlopens libcudnn.so.8 from
# LD_LIBRARY_PATH and refuses 8.6; TF 2.12 (built for 8.6) accepts 8.7.
set -euxo pipefail
source /net/tscratch/people/plgmiksa/envbuild/common.sh
conda activate $SCRATCH/envs/ddpm
pip install -c $SCRATCH/envbuild/ddpm.constraints \
  nvidia-cuda-runtime-cu11==11.8.89 nvidia-cublas-cu11==11.11.3.6 nvidia-cufft-cu11==10.9.0.58 \
  nvidia-curand-cu11==10.3.0.86 nvidia-cusolver-cu11==11.4.1.48 nvidia-cusparse-cu11==11.7.5.86 \
  nvidia-cuda-cupti-cu11==11.8.87 nvidia-cudnn-cu11==8.7.0.84 nvidia-cuda-nvcc-cu11==11.8.89 nvidia-cuda-nvrtc-cu11==11.8.89
# cuDNN 8.7 (libcudnn_cnn_infer) dlopens the unversioned libnvrtc.so; the wheel ships only libnvrtc.so.11.*
NV=$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib
[ -e $NV/libnvrtc.so ] || ln -s $(cd $NV && ls libnvrtc.so.11* | head -1) $NV/libnvrtc.so
ls -la $NV
cp $SCRATCH/envbuild/nvlibs_hook.sh   $CONDA_PREFIX/etc/conda/activate.d/barrier_nvlibs.sh
cp $SCRATCH/envbuild/nvlibs_unhook.sh $CONDA_PREFIX/etc/conda/deactivate.d/barrier_nvlibs.sh
ls -d $CONDA_PREFIX/lib/python3.10/site-packages/nvidia/*/lib
