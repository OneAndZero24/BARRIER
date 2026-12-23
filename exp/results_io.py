"""Tiny helpers to write/read `results.json` (schema v1, see exp/SCHEMA.md).

Entrypoints call `write_results(run_dir, record)`; it validates and writes atomically
(tmp file + fsync + os.replace) so a crash never leaves a half-written results.json.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import socket
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from exp.schema import SCHEMA_VERSION, validate

RESULTS_NAME = "results.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_FILES = ("InTAct/intact.py", "InTAct/__init__.py")


class InvalidResults(ValueError):
    pass


def atomic_write_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_results(run_dir: Path | str, record: dict, validate_schema: bool = True) -> Path:
    """Validate `record` against schema v1 and write `<run_dir>/results.json` atomically."""
    record = dict(record)
    record.setdefault("schema", SCHEMA_VERSION)
    if validate_schema:
        errs = validate(record)
        if errs:
            raise InvalidResults("; ".join(errs))
    out = Path(run_dir) / RESULTS_NAME
    atomic_write_text(out, json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return out


def load_results(path_or_run_dir: Path | str, validate_schema: bool = True) -> dict:
    """Load results.json (path to the file or to its run dir). Raises InvalidResults if invalid."""
    p = Path(path_or_run_dir)
    if p.is_dir():
        p = p / RESULTS_NAME
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise InvalidResults(f"{p}: unreadable JSON ({e})") from e
    if validate_schema:
        errs = validate(rec)
        if errs:
            raise InvalidResults(f"{p}: " + "; ".join(errs))
    return rec


# ---------------------------------------------------------------- provenance helpers for entrypoints
def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


REVISION_FILE = ".barrier_revision.json"   # written by exp/sync.sh into cluster copies (rsynced without .git)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def _revision() -> tuple[str, bool]:
    """(git sha, dirty) from git, or from the revision file of a synced copy."""
    sha = _git("rev-parse", "HEAD")
    if sha:
        return sha, bool(_git("status", "--porcelain", "--untracked-files=no"))
    try:
        rec = json.loads((REPO_ROOT / REVISION_FILE).read_text())
        return str(rec.get("git_sha", "")), bool(rec.get("git_dirty", True))
    except Exception:
        return "", True


def environment_info() -> dict[str, Any]:
    """Fields of the schema that describe where/what code ran (git, core hashes, node, gpu, slurm)."""
    gpu = ""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        pass
    core = {}
    for rel in CORE_FILES:
        p = REPO_ROOT / rel
        if p.exists():
            core[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "git_sha": _revision()[0],
        "git_dirty": _revision()[1],
        "core_sha256": core,
        "cluster": os.environ.get("BARRIER_CLUSTER", ""),
        "node": socket.gethostname(),
        "gpu": gpu,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
