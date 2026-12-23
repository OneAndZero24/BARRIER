#!/bin/bash -l
#SBATCH -J envbuild-ddpm-sd
#SBATCH --export=NONE
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --qos=now
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH -o /net/scratch/hscra/plgrid/plgmiksa/envbuild/build-ddpm-sd-%j.log
# Builds $SCRATCH/envs/ddpm (torch + TF-CPU aarch64 + DDPM deps) and $SCRATCH/envs/sd (CompVis ldm + diffusers eval).
# Usage: sbatch envs/helios_build/build_ddpm_sd.sbatch [ddpm|sd|all]
WHAT=${1:-all}
source /net/scratch/hscra/plgrid/plgmiksa/BARRIER/envs/helios_build/common.sh
B=$SCRATCH/BARRIER/envs/helios_build
uname -m; hostname; nvidia-smi -L; echo "PIP_FIND_LINKS=$PIP_FIND_LINKS"

common_torch() {  # $1 = venv
  python -m venv --system-site-packages "$1" || return 1
  source "$1/bin/activate"
  pip install -q -U pip wheel
  pip install --find-links "$PIP_FIND_LINKS" "torch==2.9.1+cu129" || return 1
  pip install --no-deps --index-url https://download.pytorch.org/whl/cu129 "torchvision==0.24.1" || return 1
}

if [ "$WHAT" = all ] || [ "$WHAT" = ddpm ]; then
( set -e
  V=$SCRATCH/envs/ddpm
  export PIP_CONSTRAINT=$B/ddpm.constraints
  [ -x $V/bin/python ] || common_torch $V
  source $V/bin/activate
  pip install --find-links "$PIP_FIND_LINKS" pillow "tensorflow==2.20.0" "protobuf>=5.28,<6" \
     opencv-python-headless "scipy==1.15.3" "numpy<2.5" pandas tqdm pyyaml requests einops scikit-learn timm lmdb matplotlib pytest \
     "torchmetrics[image]" torch-fidelity datasets safetensors
  pip check || true
  python - <<'PY'
import torch, tensorflow as tf, numpy as np, cv2, google.protobuf as pb
print("torch", torch.__version__, torch.cuda.is_available(), "tf", tf.__version__, "np", np.__version__, "cv2", cv2.__version__, "protobuf", pb.__version__)
print("tf devices", tf.config.list_physical_devices())
PY
  pip freeze > $SCRATCH/envbuild/ddpm-aarch64.freeze.txt
  echo DDPM_BUILD_DONE
) || echo DDPM_BUILD_FAILED
fi

if [ "$WHAT" = all ] || [ "$WHAT" = sd ]; then
( set -e
  deactivate 2>/dev/null || true
  V=$SCRATCH/envs/sd
  export PIP_CONSTRAINT=$B/sd.constraints
  [ -x $V/bin/python ] || common_torch $V
  source $V/bin/activate
  pip install "setuptools<70"
  pip install --find-links "$PIP_FIND_LINKS" numpy pillow "pytorch-lightning==1.9.5" "omegaconf>=2.3" "kornia==0.6.0" \
     einops "transformers>=4.46,<5" "huggingface_hub>=0.26,<1.0" tokenizers accelerate "diffusers==0.34.0" \
     safetensors ftfy regex lpips "nudenet==3.4.2" onnxruntime opencv-python-headless "torchmetrics[image]" torch-fidelity \
     pandas datasets pyarrow scipy matplotlib pytest pyyaml tqdm sentencepiece
  pip install --no-build-isolation "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
  mkdir -p $SCRATCH/src
  # taming has no taming/__init__.py: the strict editable finder maps nothing -> compat (.pth) mode
  pip install --no-build-isolation --config-settings editable_mode=compat --src $SCRATCH/src -e "git+https://github.com/CompVis/taming-transformers.git@3ba01b241669f5ade541ce990f7650a3b8f65318#egg=taming-transformers"
  pip check || true
  export PYTHONPATH=$SCRATCH/BARRIER:$SCRATCH/BARRIER/SD
  python - <<'PY'
import torch, pytorch_lightning as pl, diffusers, transformers, kornia, omegaconf, clip, taming, nudenet, onnxruntime as ort
print("torch", torch.__version__, torch.cuda.is_available(), "pl", pl.__version__, "diffusers", diffusers.__version__,
      "transformers", transformers.__version__, "kornia", kornia.__version__, "omegaconf", omegaconf.__version__, "ort", ort.__version__)
import ldm.models.diffusion.ddpm  # noqa
from ldm.modules.encoders.modules import FrozenCLIPEmbedder  # noqa
print("ldm imports OK")
PY
  python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("CompVis/stable-diffusion-v1-4", allow_patterns=[
    "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
    "text_encoder/config.json", "text_encoder/model.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
print("sd14", p)
for r in ("openai/clip-vit-large-patch14", "openai/clip-vit-base-patch32"):
    print(r, snapshot_download(r, allow_patterns=["*.json", "*.txt", "*.safetensors"]))
PY
  pip freeze > $SCRATCH/envbuild/sd-aarch64.freeze.txt
  echo SD_BUILD_DONE
) || echo SD_BUILD_FAILED
fi
echo ALL_DONE
