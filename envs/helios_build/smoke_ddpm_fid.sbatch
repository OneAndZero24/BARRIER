#!/bin/bash -l
#SBATCH -J smoke-ddpm-fid
#SBATCH --export=NONE
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --qos=now
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=110G
#SBATCH --time=01:30:00
#SBATCH -o /net/scratch/hscra/plgrid/plgmiksa/envbuild/smoke-ddpm-fid-%j.log
# Helios smoke: (1) settings.ddpm.run 10 train steps + tiny eval (8/class, TF-CPU FID), (2) TF-CPU features + FIDs of
# the FID-equivalence folders, (3) 45k FID profile on CPU, (4) DDPM sampling throughput (same bench as Athena 3653625).
# Usage: sbatch smoke_ddpm_fid.sbatch [all|smoke|fid|bench]
WHAT=${1:-all}
set -uo pipefail
source /net/scratch/hscra/plgrid/plgmiksa/BARRIER/envs/activate_ddpm_helios.sh
cd $BARRIER_ROOT
uname -m; nvidia-smi -L; nproc
python -c "import torch, tensorflow as tf; print('torch', torch.__version__, torch.cuda.get_device_name(0), 'tf', tf.__version__, tf.config.list_physical_devices())"
REF=$BARRIER_DDPM_REF_DIR; E=$SCRATCH/fid_eq; O=$E/helios; mkdir -p $O

if [ $WHAT = all ] || [ $WHAT = smoke ]; then
  echo "=== tests"
  python -m pytest -q tests/test_core_untouched.py tests/test_preservers.py 2>&1 | tail -3
  echo "=== settings.ddpm.run: rl/B 10 steps + tiny eval"
  T0=$(date +%s)
  python -m settings.ddpm.run --method rl --variant B --seed 0 --run_dir $SCRATCH/smoke/ddpm_rl_B_10 \
      --n_iters 10 --log_freq 1 --eval_n_clf 8 --eval_n_fid 8 && echo DDPM_SMOKE_OK || echo DDPM_SMOKE_FAIL
  echo "DDPM_SMOKE_WALL_S $(( $(date +%s) - T0 ))"
  python -c "import json;r=json.load(open('$SCRATCH/smoke/ddpm_rl_B_10/results.json'));print(json.dumps(r.get('metrics',r),indent=1)[:1500])"
fi

if [ $WHAT = all ] || [ $WHAT = fid ]; then
  echo "=== TF-CPU features + FIDs (equivalence folders)"
  for n in ref real_test_c123 real_test_c789 bench; do
    d=$E/$n; [ $n = ref ] && d=$REF
    [ -d $d ] || { echo "SKIP $n"; continue; }
    python -m settings.eval.fid_backend features --dir $d --out $O/feats_$n.npz
    [ $n = ref ] && continue
    python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $d --cache_dir $O/cache --out $O/fid_$n.json
  done
  echo "=== profile 45k vs ref on TF-CPU ($BARRIER_TF_THREADS threads)"
  python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $E/train45k --cache_dir $O/cache --out $O/fid_train45k.json
fi

if [ $WHAT = all ] || [ $WHAT = bench ]; then
  echo "=== sampling throughput (same as Athena 3653625: base, proxy, 50/class clf + 50/class fid)"
  T0=$(date +%s)
  timeout 40m python -m settings.ddpm.run --method base --variant none --stage all --seed 0 \
    --run_dir $SCRATCH/bench/ddpm_base_bench --eval_profile proxy --eval_n_clf 50 --eval_n_fid 50 || echo "BENCH_EXIT $?"
  echo "BENCH_WALL_S $(( $(date +%s) - T0 ))"
  find $SCRATCH/bench/ddpm_base_bench -name "*.png" | wc -l
fi
echo SMOKE_DONE
