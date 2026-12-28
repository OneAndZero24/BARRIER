"""Run-dir cleanup: a finished run keeps only logs and results.

Used by
  * every merge job, right after a successful merge (exp/launch.py appends
    ``python -m exp.cleanup --run-dir "$RUN_DIR" --samples``): the run deletes its own sample
    images, eval feature parts and FID link folders. Base refs that other jobs read (plan
    ``eval_after_base_ref``) are rendered without that line;
  * exp/watchdog.py, which additionally deletes checkpoints / masks once every job depending on
    the run is merged (``prunable``), and catches runs merged before this existed.

    python -m exp.cleanup --run-dir RUN_DIR [--samples | --full]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path


def now() -> str:
    return dt.datetime.now().strftime("%F %T")


PRUNED = "PRUNED"
SAMPLES_PRUNED = "SAMPLES_PRUNED"
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
# what a finished run keeps: logs + results (+ the sbatch scripts). Everything else (sample images,
# checkpoints, masks, feature caches) is deleted once nothing downstream needs it.
KEEP_EXT = (".json", ".jsonl", ".yaml", ".yml", ".csv", ".parquet", ".txt", ".out", ".err", ".log", ".done",
            ".DONE", ".retries", ".md", ".sbatch")
# run bookkeeping markers have no extension (exp/runs.py DONE / retries / BLOCKED): deleting DONE
# would make the launcher re-run a finished job. Every extension-less file is kept.
KEEP_NAMES = ("DONE", "retries", "BLOCKED", PRUNED, SAMPLES_PRUNED)
BACKUP_INCLUDE = tuple(e for e in KEEP_EXT if e != ".sbatch")


def _keep(f: Path) -> bool:
    return not f.is_symlink() and (f.suffix in KEEP_EXT or f.name in KEEP_NAMES or f.suffix == "")


def _is_sample(f: Path, rdir: Path) -> bool:
    """Sample images, links (DDPM FID folder), per-shard eval feature parts: needed only until the
    run's own merge."""
    return (f.is_symlink() or f.suffix.lower() in IMG_EXT
            or f.relative_to(rdir).parts[0] in ("parts", "fid_parts"))


def prune_run(rdir: Path, full: bool = True) -> tuple[int, int]:
    """Delete everything but logs/results (full) or only the samples (full=False) in one finished run
    dir; returns (files, bytes) removed."""
    rdir = Path(rdir)
    n = size = 0
    for f in sorted(rdir.rglob("*")):
        try:   # a merge job's own cleanup and the watchdog may prune the same run concurrently
            if (f.is_file() or f.is_symlink()) and not _keep(f) and (full or _is_sample(f, rdir)):
                size += f.lstat().st_size
                f.unlink()
                n += 1
        except FileNotFoundError:
            continue
    for d in sorted((d for d in Path(rdir).rglob("*") if d.is_dir()), key=lambda d: -len(d.parts)):
        try:
            d.rmdir()  # only empty dirs
        except OSError:
            pass
    (rdir / (PRUNED if full else SAMPLES_PRUNED)).write_text(
        f"{now()} {n} files, {size / 2**30:.2f} GiB deleted ({'logs/results kept' if full else 'samples'}; "
        f"exp/watchdog.py)\n")
    return n, size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--samples", action="store_true", help="samples / feature parts / links only (default)")
    g.add_argument("--full", action="store_true", help="everything but logs and results")
    a = ap.parse_args(argv)
    rdir = Path(a.run_dir)
    if not (rdir / "DONE").exists():
        print(f"[cleanup] {rdir}: not merged (no DONE); nothing deleted", file=sys.stderr)
        return 0
    n, size = prune_run(rdir, full=a.full)
    print(f"[cleanup] {rdir}: {n} files, {size / 2**30:.2f} GiB deleted ({'full' if a.full else 'samples'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
