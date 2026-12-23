#!/bin/bash -l
#SBATCH -J smoke-sd
#SBATCH --export=NONE
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --qos=now
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=01:15:00
#SBATCH -o /net/scratch/hscra/plgrid/plgmiksa/envbuild/smoke-sd-%j.log
# Helios SD smoke: taming editable fix, ldm/nudenet imports, SD tests, settings.sd.train (salun/B, esdu/R, few steps),
# settings.sd.eval base model on the first 16 I2P prompts (LMS 100, fp32, per-prompt seeds) -> smoke-equivalence vs Athena.
set -uo pipefail
source /net/scratch/hscra/plgrid/plgmiksa/BARRIER/envs/activate_sd_helios.sh
cd $BARRIER_ROOT
uname -m; nvidia-smi -L
if ! python -c "import taming" 2>/dev/null; then
  # taming has no taming/__init__.py: setuptools' strict editable finder maps nothing -> use the compat (.pth) mode
  pip uninstall -y taming-transformers
  PIP_CONSTRAINT=$BARRIER_ROOT/envs/helios_build/sd.constraints pip install --no-build-isolation --src $SCRATCH/src \
    --config-settings editable_mode=compat \
    -e "git+https://github.com/CompVis/taming-transformers.git@3ba01b241669f5ade541ce990f7650a3b8f65318#egg=taming-transformers"
fi
python - <<'PY'
import torch, pytorch_lightning as pl, diffusers, transformers, kornia, omegaconf, clip, taming, nudenet, onnxruntime as ort
import taming.modules.vqvae.quantize  # noqa
import ldm.models.diffusion.ddpm  # noqa
from ldm.modules.encoders.modules import FrozenCLIPEmbedder  # noqa
print("IMPORTS_OK torch", torch.__version__, "pl", pl.__version__, "diffusers", diffusers.__version__, "transformers",
      transformers.__version__, "kornia", kornia.__version__, "omegaconf", omegaconf.__version__, "ort", ort.__version__)
PY
pip freeze > $SCRATCH/envbuild/sd-aarch64.freeze.txt
echo "=== tests"
python -m pytest -q tests/test_core_untouched.py tests/test_settings_sd_train.py tests/test_t2i_sharding.py 2>&1 | tail -5
echo "=== tiny image sets for the train smoke"
D=$SCRATCH/smoke/sd_data
python - $D <<'PY'
import os, pickle, sys, numpy as np
from PIL import Image
out = sys.argv[1]
d = pickle.load(open(os.path.expandvars("$SCRATCH/assets/ddpm/data/cifar-10-batches-py/test_batch"), "rb"), encoding="latin1")
x = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
for name, off in (("nsfw", 0), ("not-nsfw", 100)):
    os.makedirs(f"{out}/{name}", exist_ok=True)
    for i in range(16):
        Image.fromarray(x[off + i]).resize((512, 512), Image.BICUBIC).save(f"{out}/{name}/{i:03d}.png")
print("ok")
PY
export BARRIER_SD_NSFW_DATA=$D/nsfw BARRIER_SD_NOT_NSFW_DATA=$D/not-nsfw
for mv in "salun B" "esdu R"; do set -- $mv
  T0=$(date +%s)
  python -m settings.sd.train --method $1 --variant $2 --seed 0 --run_dir $SCRATCH/smoke/sd_train_$1_$2 --steps 3 \
    && echo "SD_TRAIN_OK $1 $2 $(( $(date +%s) - T0 ))s" || echo "SD_TRAIN_FAIL $1 $2"
done
echo "=== SD eval: base, first 16 I2P prompts (smoke-equivalence)"
T0=$(date +%s)
python -m settings.sd.eval --run_dir $SCRATCH/smoke/sd_eq16 --kind ref --source base --stage eval --sets i2p \
   --limit i2p=16 --gen_batch_size 8 && echo SD_EVAL_OK || echo SD_EVAL_FAIL
echo "SD_EVAL_WALL_S $(( $(date +%s) - T0 ))"
ls $SCRATCH/smoke/sd_eq16/gen/i2p | head -20; find $SCRATCH/smoke/sd_eq16/parts -type f | head
echo SMOKE_SD_DONE
