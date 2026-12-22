#!/bin/bash -l
#SBATCH -J envbuild-flux
#SBATCH --export=NONE
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o /net/scratch/hscra/plgrid/plgmiksa/envbuild/build-%j.log
source /net/scratch/hscra/plgrid/plgmiksa/envbuild/common_flux.sh
set -x
uname -m; hostname; ml -t list 2>&1; which python; python -V
echo "PIP_FIND_LINKS=$PIP_FIND_LINKS"
curl -sS -m 15 -o /dev/null -w "pypi http %{http_code}\n" https://pypi.org/simple/pip/ || echo "NO INTERNET"
python -m pip list 2>/dev/null | grep -iE "^(torch|numpy|scipy|pillow) " || true
V=$SCRATCH/envs/flux
if [ ! -x $V/bin/python ]; then python -m venv --system-site-packages $V || exit 1; fi
source $V/bin/activate
set -e
pip install -U pip setuptools wheel
cat > $SCRATCH/envbuild/constraints.txt <<C
torch==2.9.1+cu129
torchvision==0.24.1
triton==3.5.0+gitbbb06c03
transformers<5
huggingface_hub<1.0
C
export PIP_CONSTRAINT=$SCRATCH/envbuild/constraints.txt
pip install --find-links "$PIP_FIND_LINKS" "torch==2.9.1+cu129"
# torchvision is not in the bundle wheelhouse: take the matching cu129 aarch64 build, no deps (keep bundle torch)
pip install --no-deps --index-url https://download.pytorch.org/whl/cu129 "torchvision==0.24.1"
python -c "import torch,torchvision;print('torch',torch.__version__,torch.version.cuda,'tv',torchvision.__version__)"
pip install --find-links "$PIP_FIND_LINKS" \
  "transformers>=4.46,<5" "huggingface_hub>=0.26,<1.0" "accelerate>=1.0" "safetensors" "sentencepiece" "protobuf" "tokenizers" \
  "datasets" "pandas" "pyarrow" "pyyaml" "pytest" "einops" "omegaconf" "tqdm" "matplotlib" "scipy" "regex" "importlib_metadata" \
  "torchmetrics[image]" "torch-fidelity" "lpips" "open_clip_torch" "ftfy" \
  "onnxruntime" "nudenet" "opencv-python-headless" "nltk"
# vendored, modified diffusers (FluxTransformer return_attn_maps) and peft: editable, no deps
pip install --no-deps --no-build-isolation -e $SCRATCH/BARRIER/Flux/diffusers
pip install --no-deps --no-build-isolation -e $SCRATCH/BARRIER/Flux/peft
pip check || true
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
pip freeze > $SCRATCH/envbuild/flux-aarch64.freeze.txt
echo BUILD_DONE
