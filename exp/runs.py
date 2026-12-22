"""Config hashing, run-directory layout, stage markers and job state.

Run dir layout::

    <results_root>/<setting>/<job_id>/<config_hash>/
        config.resolved.yaml   # written by launch.py at submit time
        results.json           # schema v1, written by the merge entrypoint
        metrics.jsonl          # free-form per-step / per-shard metrics (entrypoints append)
        logs/                  # slurm stdout/stderr
        samples/               # generated images etc.
        stages/<stage>.done    # {"config_hash": ..., "finished_at": ...}; stage = train | eval.<i> | merge
        DONE                   # final marker, written by `finalize` after results.json validates
        submissions.jsonl      # launch.py bookkeeping (one line per submission)
        retries                # number of automatic retries used (0/1)
        BLOCKED                # present => second failure, launch.py will not resubmit

CLI used inside sbatch scripts::

    python -m exp.runs is-done  --run-dir D --stage train --config-hash H   # exit 0 if done
    python -m exp.runs mark     --run-dir D --stage train --config-hash H
    python -m exp.runs finalize --run-dir D --config-hash H                 # validate results.json, write DONE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    import _bootstrap  # noqa: F401  (python exp/runs.py)

import yaml

from exp.results_io import InvalidResults, atomic_write_text, load_results, now_iso

HASH_LEN = 12
CONFIG_NAME = "config.resolved.yaml"
DONE_NAME = "DONE"
BLOCKED_NAME = "BLOCKED"
RETRIES_NAME = "retries"
SUBMISSIONS_NAME = "submissions.jsonl"
RUN_SUBDIRS = ("logs", "samples", "stages")

STATES = ("done", "running", "failed", "missing", "blocked")


# ---------------------------------------------------------------- hashing
def _normalize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float in config: {obj}")
        return obj  # note: 1.0 and 1 hash differently (json writes 1.0 vs 1)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"unsupported type in config: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    return json.dumps(_normalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def config_hash(resolved: dict) -> str:
    """sha256 of the canonical JSON (sorted keys) of the fully resolved config, first 12 hex chars."""
    return hashlib.sha256(canonical_json(resolved).encode("utf-8")).hexdigest()[:HASH_LEN]


# ---------------------------------------------------------------- layout
def run_dir(results_root: Path | str, setting: str, job_id: str, chash: str) -> Path:
    return Path(results_root) / setting / job_id / chash


def init_run_dir(rdir: Path | str, resolved: dict, chash: str) -> Path:
    rdir = Path(rdir)
    if rdir.name != chash:
        raise ValueError(f"run dir {rdir} does not end in config hash {chash}")
    if config_hash(resolved) != chash:
        raise ValueError("resolved config does not match config hash")
    for sub in RUN_SUBDIRS:
        (rdir / sub).mkdir(parents=True, exist_ok=True)
    cfg = rdir / CONFIG_NAME
    if not cfg.exists():
        atomic_write_text(cfg, yaml.safe_dump(_normalize(resolved), sort_keys=True))
    return rdir


# ---------------------------------------------------------------- stage markers
def _marker(rdir: Path, stage: str) -> Path:
    if stage == "merge":
        return rdir / DONE_NAME
    return rdir / "stages" / f"{stage}.done"


def _read_marker(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def stage_done(rdir: Path | str, stage: str, chash: str) -> bool:
    """True iff the stage's output marker exists and records the same config hash.

    For `merge` (the whole run) we additionally require a valid results.json with that hash.
    """
    rdir = Path(rdir)
    m = _read_marker(_marker(rdir, stage))
    if not m or m.get("config_hash") != chash:
        return False
    if stage == "merge":
        try:
            rec = load_results(rdir)
        except InvalidResults:
            return False
        return rec.get("config_hash") == chash
    return True


def mark_stage(rdir: Path | str, stage: str, chash: str) -> Path:
    rdir = Path(rdir)
    p = _marker(rdir, stage)
    atomic_write_text(p, json.dumps({"config_hash": chash, "stage": stage, "finished_at": now_iso()}) + "\n")
    return p


def finalize(rdir: Path | str, chash: str) -> Path:
    """Validate results.json (schema v1, matching hash) and write the DONE marker."""
    rdir = Path(rdir)
    rec = load_results(rdir)
    if rec["config_hash"] != chash:
        raise InvalidResults(f"results.json config_hash {rec['config_hash']} != {chash}")
    return mark_stage(rdir, "merge", chash)


def is_complete(rdir: Path | str, chash: str) -> bool:
    return stage_done(rdir, "merge", chash)


# ---------------------------------------------------------------- launch bookkeeping
def read_retries(rdir: Path | str) -> int:
    try:
        return int((Path(rdir) / RETRIES_NAME).read_text().strip() or 0)
    except (OSError, ValueError):
        return 0


def write_retries(rdir: Path | str, n: int) -> None:
    atomic_write_text(Path(rdir) / RETRIES_NAME, f"{n}\n")


def is_blocked(rdir: Path | str) -> bool:
    return (Path(rdir) / BLOCKED_NAME).exists()


def mark_blocked(rdir: Path | str, reason: str) -> None:
    atomic_write_text(Path(rdir) / BLOCKED_NAME, json.dumps({"at": now_iso(), "reason": reason}) + "\n")


def read_submissions(rdir: Path | str) -> list[dict]:
    p = Path(rdir) / SUBMISSIONS_NAME
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def append_submission(rdir: Path | str, rec: dict) -> None:
    p = Path(rdir) / SUBMISSIONS_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def job_state(rdir: Path | str, chash: str, queued: bool) -> str:
    """done | blocked | running (queued or running in slurm) | failed (submitted, gone, not done) | missing."""
    if is_complete(rdir, chash):
        return "done"
    if is_blocked(rdir):
        return "blocked"
    if queued:
        return "running"
    if read_submissions(rdir):
        return "failed"
    return "missing"


def used_gpu_hours(rdir: Path | str) -> float:
    """GPU-h consumed by a completed run, from results.json train.wall_s + eval.wall_s (1 GPU/job)."""
    try:
        rec = load_results(rdir)
    except InvalidResults:
        return 0.0
    tr = (rec.get("train") or {}).get("wall_s") or 0.0
    ev = (rec.get("eval") or {}).get("wall_s") or 0.0
    return (tr + ev) / 3600.0


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m exp.runs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("is-done", "mark"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--stage", required=True, help="train | eval.<i> | merge")
        p.add_argument("--config-hash", required=True)
    p = sub.add_parser("finalize")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--config-hash", required=True)
    p = sub.add_parser("hash", help="print the config hash of a YAML/JSON config file")
    p.add_argument("path")
    a = ap.parse_args(argv)

    if a.cmd == "is-done":
        done = stage_done(a.run_dir, a.stage, a.config_hash)
        print(f"[exp.runs] stage {a.stage}: {'done (skip)' if done else 'not done'}")
        return 0 if done else 1
    if a.cmd == "mark":
        mark_stage(a.run_dir, a.stage, a.config_hash)
        return 0
    if a.cmd == "finalize":
        try:
            finalize(a.run_dir, a.config_hash)
        except InvalidResults as e:
            print(f"[exp.runs] finalize failed: {e}", file=sys.stderr)
            return 2
        print(f"[exp.runs] DONE written in {a.run_dir}")
        return 0
    if a.cmd == "hash":
        print(config_hash(yaml.safe_load(Path(a.path).read_text())))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
