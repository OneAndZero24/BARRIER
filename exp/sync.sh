#!/usr/bin/env bash
# Sync this checkout to a cluster copy (no .git there) and record the exact revision.
#   exp/sync.sh athena | helios
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:?athena|helios}" in
  athena) DEST=plgmiksa@athena.cyfronet.pl:/net/tscratch/people/plgmiksa/BARRIER/ ;;
  helios) DEST=plgmiksa@helios.cyfronet.pl:/net/scratch/hscra/plgrid/plgmiksa/BARRIER/ ;;
  *) echo "unknown cluster $1" >&2; exit 2 ;;
esac
DIRTY=false; [ -n "$(git status --porcelain --untracked-files=no)" ] && DIRTY=true
printf '{"git_sha": "%s", "git_dirty": %s, "synced_at": "%s"}\n' "$(git rev-parse HEAD)" "$DIRTY" "$(date -u +%FT%TZ)" > .barrier_revision.json
# selected_hparams*.yaml are written on the cluster by the watchdog (D15/D47): never overwrite them from here
rsync -a --exclude .git --exclude .claude --exclude 'exp/selected_hparams*.yaml' --exclude 'docs/*.pdf' --exclude '__pycache__' --exclude DDPM.pth ./ "$DEST"
[ "$1" = helios ] && rsync -a DDPM.pth "$DEST" || true
echo "synced $(git rev-parse --short HEAD) (dirty=$DIRTY) -> $1"
