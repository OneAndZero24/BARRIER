#!/bin/bash
# athena_chain.sh WAIT_JOBID SCRIPT [SCRIPT...]: plgrid-now allows one submitted job per user, so submit the scripts
# one after another, each once the previous job has left the queue (retrying while another job holds the slot).
prev=$1; shift
for s in "$@"; do
  while squeue -h -j "$prev" 2>/dev/null | grep -q .; do sleep 30; done
  id=""
  for i in $(seq 1 480); do id=$(sbatch --parsable "$s") && break; sleep 30; done
  echo "$(date) submitted $s -> $id"; prev=$id
done
