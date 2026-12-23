#!/bin/bash -l
#SBATCH -J smoke-sd-v2
#SBATCH --export=NONE
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --qos=now
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=00:50:00
#SBATCH -o /net/scratch/hscra/plgrid/plgmiksa/envbuild/smoke-sd-v2-%j.log
# SD smoke-equivalence with the D28 base (CompVis ckpt converted, extract_ema=False): first 16 I2P prompts.
set -uo pipefail
source /net/scratch/hscra/plgrid/plgmiksa/BARRIER/envs/activate_sd_helios.sh
cd $BARRIER_ROOT
PIP_CONSTRAINT=$BARRIER_ROOT/envs/helios_build/sd.constraints pip install -q "diffusers==0.34.0"
python -c "import diffusers; print('diffusers', diffusers.__version__)"
pip freeze > $SCRATCH/envbuild/sd-aarch64.freeze.txt
rm -rf $SCRATCH/smoke/sd_eq16_v2 $SCRATCH/smoke/sd_eq16_v2_rerun
python -m pytest -q tests/test_core_untouched.py 2>&1 | tail -1
T0=$(date +%s)
python -m settings.sd.eval --run_dir $SCRATCH/smoke/sd_eq16_v2 --kind ref --source base --stage eval --sets i2p \
   --limit i2p=16 --gen_batch_size 8 && echo SD_EVAL_OK || echo SD_EVAL_FAIL
echo "SD_EVAL_WALL_S $(( $(date +%s) - T0 ))"
T0=$(date +%s)
python -m settings.sd.eval --run_dir $SCRATCH/smoke/sd_eq16_v2_rerun --kind ref --source base --stage gen --sets i2p \
   --limit i2p=16 --gen_batch_size 16 && echo SD_GEN2_OK || echo SD_GEN2_FAIL
echo "SD_GEN2_WALL_S $(( $(date +%s) - T0 ))"
echo SMOKE_SD_V2_DONE
