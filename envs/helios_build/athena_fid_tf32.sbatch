#!/bin/bash
#SBATCH -J fid-tf32-athena
#SBATCH -p plgrid-now
#SBATCH -A plgunhype-gpu-a100
#SBATCH --gres=gpu:1 -c 8 --mem=60G -t 00:40:00
#SBATCH -o /net/tscratch/people/plgmiksa/jobs/logs/%x-%j.out
# Is the Athena-vs-Helios FID gap TF32? (TF 2.12 enables TF32 on Ampere by default.)
# (1) TF32 on, same command as athena_fid_eq.sbatch again -> run-to-run determinism;
# (2) NVIDIA_TF32_OVERRIDE=0 (cuBLAS/cuDNN in true fp32) -> features + FIDs, compare with Helios TF-CPU (fp32).
set -uo pipefail
source /net/tscratch/people/plgmiksa/BARRIER/envs/activate_ddpm_athena.sh
export BARRIER_TF_INCEPTION_PB=$SCRATCH/assets/tf_fid/classify_image_graph_def.pb
cd $SCRATCH/BARRIER
E=$SCRATCH/fid_eq; REF=$SCRATCH/assets/ddpm/cifar10_without_label_0
mkdir -p $E/athena_rep $E/athena_fp32
for n in real_test_c789 bench; do
  python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $E/$n --cache_dir $E/athena_rep/cache --out $E/athena_rep/fid_$n.json
done
export NVIDIA_TF32_OVERRIDE=0
for n in ref bench real_test_c123 real_test_c789; do
  d=$E/$n; [ $n = ref ] && d=$REF
  python -m settings.eval.fid_backend features --dir $d --out $E/athena_fp32/feats_$n.npz
  [ $n = ref ] && continue
  python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $d --cache_dir $E/athena_fp32/cache --out $E/athena_fp32/fid_$n.json
  python - "$REF" "$d" "$E/athena_fp32/old_$n.json" <<'PY'
import json, sys, time
sys.path.insert(0, "DDPM")
from pipeline import compute_fid_reference
t = time.time(); m = compute_fid_reference(sys.argv[1], sys.argv[2]); m["wall_s"] = time.time() - t
json.dump(m, open(sys.argv[3], "w"), indent=1); print("OLD_FP32", sys.argv[2], m)
PY
done
python -m settings.eval.fid_backend fid --ref_dir $REF --sample_dir $E/train45k --cache_dir $E/athena_fp32/cache --out $E/athena_fp32/fid_train45k.json
echo FID_TF32_DONE
