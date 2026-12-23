#!/bin/bash
# Submit the GPU-less watchdog job (exp/watchdog.py) on THIS cluster; it resubmits itself (singleton chain).
#   bash exp/watchdog_submit.sh helios|athena        (run on the cluster login node, from the repo copy)
# Stop: touch $SCRATCH/barrier/watchdog/STOP-<cluster>   (current job exits at its next tick, no successor)
set -euo pipefail
CL=${1:?helios|athena}
REPO=$(cd "$(dirname "$0")/.." && pwd)
case "$CL" in
  helios) HDR='#!/bin/bash -l
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --export=NONE'; ACT="$REPO/envs/activate_sd_helios.sh"; T=24:00:00 ;;
  athena) HDR='#!/bin/bash
#SBATCH -p plgrid-gpu-a100
#SBATCH -A plgunhype-gpu-a100'; ACT="$REPO/envs/activate_sd_athena.sh"; T=24:00:00 ;;
  *) echo "unknown cluster" >&2; exit 2 ;;
esac
W=$SCRATCH/barrier/watchdog; mkdir -p "$W/logs"
S=$W/watchdog-$CL.sbatch
cat > "$S" <<EOS
$HDR
#SBATCH -J bx-watchdog-$CL
#SBATCH --dependency=singleton
#SBATCH -c 1 --mem=6G -t $T
#SBATCH -o $W/logs/%x-%j.out
set -uo pipefail
export BARRIER_ROOT=$REPO
set +u; source $ACT; set -u
export WANDB_MODE=disabled
cd $REPO
# successor first (waits on singleton), unless stopped or one is already pending
if [ ! -e $W/STOP-$CL ] && [ -z "\$(squeue -u \$USER -h -t PENDING -n bx-watchdog-$CL -o %i)" ]; then
  sbatch --parsable $S || echo "successor submit failed"
fi
WATCHDOG_RUNTIME_S=\$(( $(echo $T | awk -F: '{print $1*3600+$2*60+$3}') - 1800 )) python -m exp.watchdog --cluster $CL
EOS
if [ -n "$(squeue -u "$USER" -h -n "bx-watchdog-$CL" -o %i)" ]; then
  echo "watchdog already queued/running on $CL; script refreshed at $S"
else
  sbatch --parsable "$S"
fi
