#!/bin/bash -l
#SBATCH -J attacks-smoke
#SBATCH --export=NONE
#SBATCH -p plgrid-gpu-gh200
#SBATCH -A plgunhype-gpu-gh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH -o /net/scratch/hscra/plgrid/plgmiksa/envbuild/logs/attacks-smoke-%j.out
# Helios: build the attacks overlay venv (if missing), then the attack smokes (SD UD+CCE+erased+RAB; Flux transfer).
#   sbatch envs/attacks_build/helios_build_smoke.sbatch [sd|flux|all]
set -uo pipefail
export SCRATCH=/net/scratch/hscra/plgrid/plgmiksa BARRIER_ROOT=/net/scratch/hscra/plgrid/plgmiksa/BARRIER
WHAT="${1:-all}"
SD_UP="${SD_UP:-$SCRATCH/barrier/smoke/sd/runs/sd.esdu.B.s0/83da3c7f6541}"
FLUX_UP="${FLUX_UP:-$SCRATCH/barrier/results/flux/flux.repro.B.s0/c0b35bed0e0e}"
nvidia-smi -L; uname -m
rc=0
if [ "$WHAT" != flux ]; then
  ( set +u; source "$BARRIER_ROOT/envs/activate_sd_helios.sh"; set -u
    bash "$BARRIER_ROOT/envs/attacks_build/build_attacks_helios.sh" || exit 1
    source "$BARRIER_ROOT/envs/activate_sd_helios.sh"      # re-source: exports BARRIER_ATTACKS_* now the venv exists
    bash "$BARRIER_ROOT/envs/attacks_build/smoke.sh" sd.esdu.B.s0.attack "$SD_UP" 1 ) || { echo "[smoke] SD FAILED"; rc=1; }
fi
if [ "$WHAT" != sd ]; then
  ( set +u; source "$BARRIER_ROOT/envs/activate_flux_helios.sh"; set -u
    bash "$BARRIER_ROOT/envs/attacks_build/smoke.sh" flux.eraseanything.B.s0.attack "$FLUX_UP" 1 ) || { echo "[smoke] FLUX FAILED"; rc=1; }
fi
echo "[smoke] rc=$rc"
exit $rc
