#!/bin/bash
#SBATCH -J fid-eq-athena
#SBATCH -p plgrid-now
#SBATCH -A plgunhype-gpu-a100
#SBATCH --gres=gpu:1 -c 8 --mem=60G -t 00:59:00
#SBATCH -o /net/tscratch/people/plgmiksa/jobs/logs/%x-%j.out
# Athena (A100, TF 2.12 GPU) side of the FID equivalence test + the 45k FID profile.
# Inputs: $SCRATCH/fid_eq/{real_test_c123,real_test_c789,train45k} (make_fid_eq_folders.py), the base-model bench
# samples of job 3653625, the 4500-image reference. Outputs: $SCRATCH/fid_eq/athena/*.{npz,json}.
set -uo pipefail
source /net/tscratch/people/plgmiksa/BARRIER/envs/activate_ddpm_athena.sh
export BARRIER_TF_INCEPTION_PB=$SCRATCH/assets/tf_fid/classify_image_graph_def.pb
cd $SCRATCH/BARRIER
E=$SCRATCH/fid_eq; O=$E/athena; mkdir -p $O
REF=$SCRATCH/assets/ddpm/cifar10_without_label_0
BENCH=$(ls -d $SCRATCH/bench/ddpm_base_bench/fid_samples_guidance_*_excluded_class_0 2>/dev/null | head -1)
[ -n "$BENCH" ] && ln -sfn "$BENCH" $E/bench
nvidia-smi -L; python -c "import tensorflow as tf; print('TF', tf.__version__, tf.config.list_physical_devices('GPU'))"
declare -A D=([ref]=$REF [bench]=$BENCH [real_test_c123]=$E/real_test_c123 [real_test_c789]=$E/real_test_c789)
for n in ref bench real_test_c123 real_test_c789; do
  d=${D[$n]}; [ -n "$d" ] && [ -d "$d" ] || { echo "SKIP $n (missing)"; continue; }
  python -m settings.eval.fid_backend features --dir $d --out $O/feats_$n.npz
  [ $n = ref ] && continue
  python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $d --cache_dir $O/cache --out $O/fid_$n.json
  # old path, unchanged: DDPM/pipeline.py::compute_fid_reference (FID + IS + sFID + P/R), timed
  python - "$REF" "$d" "$O/old_$n.json" <<'PY'
import json, sys, time
sys.path.insert(0, "DDPM")
from pipeline import compute_fid_reference
t = time.time(); m = compute_fid_reference(sys.argv[1], sys.argv[2]); m["wall_s"] = time.time() - t
json.dump(m, open(sys.argv[3], "w"), indent=1); print("OLD", sys.argv[2], m)
PY
done
echo "=== profile 45k vs ref (every evaluator step)"
python -m settings.eval.fid_backend profile --ref_dir $REF --sample_dir $E/train45k --out $O/profile45k.json
echo "=== FID-only 45k, cached ref"
python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $E/train45k --cache_dir $O/cache --out $O/fid_train45k.json
python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $E/train45k --cache_dir $O/cache --out $O/fid_train45k_cached.json
echo FID_EQ_ATHENA_DONE
