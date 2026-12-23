#!/bin/bash -l
# Round 2 of the Helios DDPM smoke: pin scipy 1.15.3 (sqrtm disp=), re-run the smoke run (train/sampling cached ->
# merge only), then the FID jsons of the equivalence folders and the 45k FID-only timing on TF-CPU.
set -uo pipefail
source /net/scratch/hscra/plgrid/plgmiksa/BARRIER/envs/activate_ddpm_helios.sh
cd $BARRIER_ROOT
PIP_CONSTRAINT=$BARRIER_ROOT/envs/helios_build/ddpm.constraints pip install -q "scipy==1.15.3" "numpy<2.5"
pip check | grep -v "^No broken" || true
python -c "import scipy, numpy, tensorflow as tf, torch, cv2; print('scipy', scipy.__version__, 'numpy', numpy.__version__, 'tf', tf.__version__, 'cv2', cv2.__version__)"
pip freeze > $SCRATCH/envbuild/ddpm-aarch64.freeze.txt
T0=$(date +%s)
python -m settings.ddpm.run --method rl --variant B --seed 0 --run_dir $SCRATCH/smoke/ddpm_rl_B_10 \
    --n_iters 10 --log_freq 1 --eval_n_clf 8 --eval_n_fid 8 && echo DDPM_SMOKE_OK || echo DDPM_SMOKE_FAIL
echo "DDPM_MERGE_WALL_S $(( $(date +%s) - T0 ))"
python -c "import json;r=json.load(open('$SCRATCH/smoke/ddpm_rl_B_10/results.json'));print(json.dumps(r.get('metrics',r),indent=1)[:1200])"
REF=$BARRIER_DDPM_REF_DIR; E=$SCRATCH/fid_eq; O=$E/helios; mkdir -p $O
for n in ref real_test_c123 real_test_c789 bench; do
  d=$E/$n; [ $n = ref ] && d=$REF
  [ -f $O/feats_$n.npz ] || python -m settings.eval.fid_backend features --dir $d --out $O/feats_$n.npz
  [ $n = ref ] || python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $d --cache_dir $O/cache --out $O/fid_$n.json
done
echo "=== 45k FID-only on TF-CPU ($BARRIER_TF_THREADS threads), ref cached"
python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $E/train45k --cache_dir $O/cache --out $O/fid_train45k.json
echo DDPM_ROUND2_DONE
