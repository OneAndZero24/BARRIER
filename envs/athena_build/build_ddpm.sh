#!/bin/bash
set -euxo pipefail
source /net/tscratch/people/plgmiksa/envbuild/common.sh
P=$SCRATCH/envs/ddpm
[ -x $P/bin/python ] || conda create -y -p $P --override-channels -c conda-forge python=3.10 pip
conda activate $P
python -m pip install -U "pip<25" "setuptools<70" wheel
cat > $SCRATCH/envbuild/ddpm.constraints <<C
torch==2.1.2
torchvision==0.16.2
numpy==1.23.5
tensorflow==2.12.0
protobuf<5
C
pip install torch==2.1.2 torchvision==0.16.2 --index-url $TORCH_IDX
pip install -c $SCRATCH/envbuild/ddpm.constraints tensorflow==2.12.0 numpy==1.23.5
pip install -c $SCRATCH/envbuild/ddpm.constraints scipy pandas opencv-python-headless pyyaml tqdm matplotlib \
   einops timm scikit-learn lmdb datasets "torchmetrics[image]" torch-fidelity requests pytest wandb pillow
mkdir -p $P/etc/conda/activate.d $P/etc/conda/deactivate.d
cp $SCRATCH/envbuild/nvlibs_hook.sh $P/etc/conda/activate.d/barrier_nvlibs.sh
cp $SCRATCH/envbuild/nvlibs_unhook.sh $P/etc/conda/deactivate.d/barrier_nvlibs.sh
pip check || true
bash $SCRATCH/envbuild/ddpm_tf_cudalibs.sh
echo DDPM_BUILD_DONE
