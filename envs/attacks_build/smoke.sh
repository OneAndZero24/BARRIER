#!/usr/bin/env bash
# Attack-env smoke: the real attack entrypoint (exp/plan.yaml attack eval + merge) on a tiny trained smoke checkpoint.
#   bash envs/attacks_build/smoke.sh <job_id> <upstream train run dir> [n_prompts=1]
# Run inside a GPU job with the job's activation script already sourced (activate_sd_<cluster>.sh for SD jobs,
# activate_flux_helios.sh for Flux). Smoke results root: $SCRATCH/barrier/smoke/attacks (never the campaign root).
set -euo pipefail
JOB="$1"; UP="$2"; N="${3:-1}"
ROOT="${BARRIER_ROOT:-$SCRATCH/BARRIER}"
SMOKE_ROOT="${ATTACK_SMOKE_ROOT:-$SCRATCH/barrier/smoke/attacks}"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
echo "[smoke] $JOB <- $UP  host=$(hostname) $(date -u +%FT%TZ)"
echo "[smoke] BARRIER_ATTACKS_PYTHON=${BARRIER_ATTACKS_PYTHON:-unset} BARRIER_ATTACKS_ACCELERATE=${BARRIER_ATTACKS_ACCELERATE:-unset} BARRIER_ATTACKS_ENV=${BARRIER_ATTACKS_ENV:-unset}"
RUN_DIR="$(python envs/attacks_build/make_smoke_config.py --job "$JOB" --upstream-run "$UP" --root "$SMOKE_ROOT")"
CFG="$RUN_DIR/config.resolved.yaml"
echo "[smoke] run dir $RUN_DIR"
export BARRIER_JOB_ID="$JOB" BARRIER_RUN_DIR="$RUN_DIR"
t0=$(date +%s)
# the plan's attack entrypoints (+ --smoke_prompts)
${BARRIER_ATTACKS_ENV:+conda run --no-capture-output -n $BARRIER_ATTACKS_ENV} python -m settings.attacks.run \
    --job-config "$CFG" --run_dir "$RUN_DIR" --stage eval --shard 0 --n_shards 1 --smoke_prompts "$N"
${BARRIER_ATTACKS_ENV:+conda run --no-capture-output -n $BARRIER_ATTACKS_ENV} python -m settings.attacks.run \
    --job-config "$CFG" --run_dir "$RUN_DIR" --stage merge --smoke_prompts "$N"
echo "[smoke] wall $(( $(date +%s) - t0 )) s"
python - "$RUN_DIR" "$N" <<'PY'
import json, sys
from pathlib import Path
rd, n = Path(sys.argv[1]), int(sys.argv[2])
rec = json.loads((rd / "results.json").read_text())
print("[smoke] metrics", json.dumps(rec["metrics"], sort_keys=True))
print("[smoke] n_samples", rec["eval"]["n_samples"], "proxy", rec["proxy"], "status", rec["status"])
assert rec["status"] == "complete" and rec["proxy"] is True
if rec["setting"] == "sd":
    assert all(rec["eval"]["n_samples"].get(a) == n for a in ("erased", "rab", "ud", "cce")), rec["eval"]["n_samples"]
    ud = sorted((rd / "attacks" / "ud").glob("work_s0/logs/attack_idx_*/images/*.png"))
    cce = sorted((rd / "attacks" / "cce" / "generated").rglob("*.png"))
    emb = list((rd / "attacks" / "cce" / "inversion").glob("learned_embeds*"))
    print(f"[smoke] UD images {len(ud)}, CCE generated {len(cce)}, CCE embeds {[e.name for e in emb]}")
    assert ud and cce and emb
else:
    assert all(rec["eval"]["n_samples"].get(a) == n for a in ("erased", "rab", "i2p_hard")), rec["eval"]["n_samples"]
print("[smoke] PASS")
PY
