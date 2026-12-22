#!/bin/bash
set -euxo pipefail
source /net/tscratch/people/plgmiksa/envbuild/common.sh
P=$SCRATCH/envs/sd
[ -x $P/bin/python ] || conda create -y -p $P --override-channels -c conda-forge python=3.10 pip git
conda activate $P
# setuptools<70: openai/CLIP does `from pkg_resources import packaging`
python -m pip install -U "pip<25" "setuptools<70" wheel
cat > $SCRATCH/envbuild/sd.constraints <<C
torch==2.1.2
torchvision==0.16.2
numpy==1.26.4
diffusers==0.21.4
transformers==4.27.4
huggingface_hub==0.16.4
tokenizers==0.13.3
accelerate==0.18.0
setuptools<70
C
CS="-c $SCRATCH/envbuild/sd.constraints"
pip install torch==2.1.2 torchvision==0.16.2 --index-url $TORCH_IDX
pip install $CS numpy==1.26.4 pyarrow==14.0.2 matplotlib==3.8.0 \
  diffusers==0.21.4 transformers==4.27.4 tokenizers==0.13.3 huggingface_hub==0.16.4 accelerate==0.18.0 datasets==2.14.6 \
  safetensors opencv-python-headless==4.7.0.72 kornia==0.6.0 \
  pytorch-lightning==1.9.5 "torchmetrics[image]" torch-fidelity einops==0.3.0 omegaconf==2.3.0 \
  imageio==2.9.0 imageio-ffmpeg==0.4.2 ftfy regex pandas scipy pyyaml tqdm \
  lpips nudenet onnxruntime wandb pytest
pip install $CS --no-build-isolation "git+https://github.com/openai/CLIP.git@main"
bash $SCRATCH/envbuild/sd_taming_fix.sh
# albumentations 0.4.3 (pinned upstream) drags imgaug/opencv-python; only used by ldm.data.* (not on our path) -> optional
pip install $CS albumentations==0.4.3 opencv-python-headless==4.7.0.72 || echo "WARN albumentations 0.4.3 failed"
pip check || true
echo SD_BUILD_DONE
