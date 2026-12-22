#!/bin/bash
# taming-transformers must be installed EDITABLE (as in SD/environment.yaml): the repo has no taming/__init__.py,
# so a regular `pip install git+...` installs metadata only and `import taming` fails.
set -euxo pipefail
source /net/tscratch/people/plgmiksa/envbuild/common.sh
conda activate $SCRATCH/envs/sd
pip uninstall -y taming-transformers || true
pip install -c $SCRATCH/envbuild/sd.constraints --no-build-isolation --src $SCRATCH/src \
  -e "git+https://github.com/CompVis/taming-transformers.git@master#egg=taming-transformers"
python -c "import taming, taming.modules.vqvae.quantize as q; print('taming ok', taming.__path__)"
