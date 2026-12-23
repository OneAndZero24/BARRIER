#!/bin/bash -l
# One watchdog tick (exp/watchdog.py --once) from the cluster LOGIN node: Slurm accepts submissions only
# from login nodes (partition AllocNodes), so the watchdog runs from cron there, not inside a job.
#   install (on login01):  bash exp/watchdog_cron.sh --install helios|athena
#   stop:                  touch $SCRATCH/barrier/watchdog/STOP-<cluster>   (or crontab -e and delete the line)
set -u
if [ "${1:-}" = "--install" ]; then
  CL=${2:?helios|athena}; SELF=$(cd "$(dirname "$0")" && pwd)/watchdog_cron.sh
  LINE="*/15 * * * * /bin/bash -l $SELF $CL >> $SCRATCH/barrier/watchdog/cron-$CL.log 2>&1"
  mkdir -p "$SCRATCH/barrier/watchdog"
  ( crontab -l 2>/dev/null | grep -v "watchdog_cron.sh"; echo "$LINE" ) | crontab -
  crontab -l; exit 0
fi
CL=${1:?helios|athena}
case "$CL" in
  helios) export SCRATCH=${SCRATCH:-/net/scratch/hscra/plgrid/plgmiksa}; PY=$SCRATCH/envs/launcher-x86/bin/python ;;
  athena) export SCRATCH=${SCRATCH:-/net/tscratch/people/plgmiksa}; PY=$SCRATCH/envs/sd/bin/python ;;
  *) echo "unknown cluster $CL" >&2; exit 2 ;;
esac
export USER=${USER:-$(id -un)} WANDB_MODE=disabled
W=$SCRATCH/barrier/watchdog; mkdir -p "$W"
[ -e "$W/STOP-$CL" ] && exit 0
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO" || exit 1
exec flock -n "$W/lock-$CL" "$PY" -m exp.watchdog --cluster "$CL" --once
