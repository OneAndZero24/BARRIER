#!/bin/bash
# SD/train-scripts/convertModels.py emits new-style VAE attention keys (to_q/to_k/to_v/to_out.0, via
# conv_attn_to_linear) -> needs diffusers with the Attention-based VAE (>=0.18); 0.14 fails to load the VAE.
set -euxo pipefail
source /net/tscratch/people/plgmiksa/envbuild/common.sh
conda activate $SCRATCH/envs/sd
sed -i 's/^diffusers==.*/diffusers==0.21.4/' $SCRATCH/envbuild/sd.constraints
pip install -c $SCRATCH/envbuild/sd.constraints diffusers==0.21.4
pip check || true
