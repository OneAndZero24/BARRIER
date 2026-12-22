#!/bin/bash
#SBATCH --job-name=ddpm-assets
#SBATCH --partition=plgrid-now
#SBATCH --account=plgunhype-gpu-a100
#SBATCH --time=00:59:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/net/tscratch/people/plgmiksa/envbuild/logs/%x-%j.out
# 0) ddpm env nvrtc fix + TF evaluator re-check, (b) FID reference set (500/class, label 0 removed),
# (c) RN34 CIFAR-10 classifier @224 with repo defaults.
set -uo pipefail
E=/net/tscratch/people/plgmiksa/envbuild; J=$SLURM_JOB_ID
bash $E/ddpm_tf_cudalibs.sh > $E/logs/ddpm_tf_cudalibs.$J.log 2>&1; echo "cudalibs rc=$?"
source /net/tscratch/people/plgmiksa/BARRIER/envs/activate_ddpm_athena.sh
echo "host $(hostname) $(date)"
echo "##### compute_fid_full (subprocess, TF only)"
( cd $SCRATCH/assets/tf_fid && python $BARRIER_ROOT/DDPM/compute_fid_full.py --ref_dir $SCRATCH/smoke/ddpm/ref --sample_dir $SCRATCH/smoke/ddpm/sample 2>&1 | grep -v "it/s\]" | tail -12 ); echo "cff rc=${PIPESTATUS[0]}"
echo "##### smoke_ddpm"
python -u $E/smoke_ddpm.py 2>&1 | grep -E "torch |sampled|TF GPUs|FID|rc|SMOKE|Error|Traceback|nvrtc|cudnn"
A=$SCRATCH/assets/ddpm; cd $A
echo "##### save_base_dataset $(date)"
if [ ! -d $A/cifar10_without_label_0 ] || [ $(ls $A/cifar10_without_label_0 | wc -l) -ne 4500 ]; then
  python -u $BARRIER_ROOT/DDPM/save_base_dataset.py --dataset cifar10 --data_path $A/data --label_to_forget 0 2>&1 | grep -v "it/s\]"
fi
echo "ref imgs: $(ls $A/cifar10_without_label_0 | wc -l)"
echo "##### train_classifier $(date)"
python -u $BARRIER_ROOT/DDPM/train_classifier.py --dataset cifar10 --data_path $A/data --img_size 224 --out $A/cifar10_resnet34.pth
echo "train rc=$? $(date)"; ls -la $A
