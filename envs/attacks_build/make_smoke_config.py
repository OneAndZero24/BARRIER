#!/usr/bin/env python3
"""Lay out an attack smoke run under a smoke results root, exactly as exp/launch.py would.

    python envs/attacks_build/make_smoke_config.py --job sd.esdu.B.s0.attack \
        --upstream-run $SCRATCH/barrier/smoke/sd/runs/sd.esdu.B.s0/<hash> --root $SCRATCH/barrier/smoke/attacks

Writes <root>/<setting>/<job_id>/<hash>/config.resolved.yaml (the plan's resolved config, untouched) and links
<root>/<setting>/<upstream job>/<upstream hash> -> --upstream-run, so settings/common/ckpt.py upstream_run_dirs
finds the (tiny, already trained) smoke checkpoint. Prints the attack run dir. Sizes are limited at run time
with settings.attacks.run --smoke_prompts.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp import runs  # noqa: E402
from exp.registry import expand, load_plan  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--upstream-run", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    job = next((j for j in expand(load_plan()) if j.job_id == a.job), None)
    if job is None:
        raise SystemExit(f"no job {a.job} in exp/plan.yaml")
    ups = job.resolved.get("upstream") or {}
    if len(ups) != 1:
        raise SystemExit(f"expected one upstream job, got {ups}")
    (up_id, up_hash), = ups.items()
    src = Path(a.upstream_run).resolve()
    if not (src / "ckpt" / "manifest.json").exists():
        raise SystemExit(f"{src} has no ckpt/manifest.json")
    link = runs.run_dir(a.root, job.setting, up_id, up_hash)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.resolve() != src:
            raise SystemExit(f"{link} already points at {link.resolve()}")
    else:
        os.symlink(src, link)
    rdir = runs.init_run_dir(runs.run_dir(a.root, job.setting, job.job_id, job.config_hash), job.resolved,
                             job.config_hash)
    print(rdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
