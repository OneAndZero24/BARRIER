#!/bin/bash
# Re-run the idempotent launcher on a cluster every PERIOD seconds (resubmits missing stages, one retry,
# respects grid-selection gates). Usage: exp/feeder.sh helios R2 "flux.*" "ddpm.*"
# Only include settings whose smoke gate already passed: a job that left the queue is resubmitted ungated.
set -u
CL=$1; RING=$2; shift 2
PERIOD=${PERIOD:-1800}
HOST=plgmiksa@${CL}.cyfronet.pl
ONLY=""; for g in "$@"; do ONLY="$ONLY --only '$g'"; done
while true; do
  echo "== $(date '+%F %T')"
  ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" \
    "cd \$SCRATCH/BARRIER && \$SCRATCH/envs/launcher-x86/bin/python exp/launch.py --cluster $CL --ring $RING $ONLY --max-queued 400 2>&1 | grep -E 'submit|summary|BLOCK|error'" 2>&1 \
    | grep -viE "quantum|store now|pq.html|upgraded"
  sleep "$PERIOD"
done
