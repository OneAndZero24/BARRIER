#!/usr/bin/env python3
"""Shared T2I eval entrypoint (normally called through settings/sd/eval.py or settings/flux/eval.py).

    python -m settings.sd.eval   --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 \
        --stage {gen,score,eval,merge,ref-stats,all} [--shard i --n_shards n]
    python -m settings.flux.eval ...                                   (same flags)

Stages: ``gen`` generates the shard's images, ``score`` computes their per-image records, ``eval`` = gen +
score (the plan's eval stage), ``merge`` fills any missing record, aggregates and writes results.json,
``ref-stats`` caches the real COCO FID statistics, ``all`` = eval (one shard) + merge.
See settings/eval/README.md.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from settings.eval import pipeline as P  # noqa: E402
from settings.eval.backends import Backends  # noqa: E402

log = logging.getLogger("settings.eval")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=sorted(P.SETTING_DEFAULTS), required=True)
    ap.add_argument("--job-config", "--job_config", dest="job_config")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--stage", choices=["gen", "score", "eval", "merge", "ref-stats", "all"], default="all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--sets", help="comma list (default by job kind: main i2p,coco,nsfw95; ref +neighbour; "
                                   "neighbour neighbour; attack nsfw95)")
    ap.add_argument("--source", help="model to evaluate: 'base' or a training run dir (default from the job)")
    ap.add_argument("--base_ref_dir", help="run dir of the base-model reference job (paired metrics)")
    ap.add_argument("--cache_dir", help="FID reference-stat cache (default <results_root>/<setting>/_cache)")
    ap.add_argument("--gen_batch_size", type=int)
    ap.add_argument("--metric_batch_size", type=int)
    ap.add_argument("--device")
    ap.add_argument("--proxy", action="store_true", help="proxy subsets (eval/prompts/proxy), results proxy: true")
    ap.add_argument("--limit", help="debug: 'i2p=10,coco=20' keeps the first n items (results proxy: true)")
    ap.add_argument("--allow_missing_pair", action="store_true",
                    help="merge without LPIPS/CLIP-I when base images are missing")
    ap.add_argument("--method")
    ap.add_argument("--variant")
    ap.add_argument("--kind", choices=sorted(P.SETS_BY_KIND))
    ap.add_argument("--job_id")
    return ap


def make_ctx(argv: Optional[List[str]] = None, backends: Optional[Backends] = None) -> tuple:
    a = build_parser().parse_args(argv)
    resolved = yaml.safe_load(Path(a.job_config).read_text()) if a.job_config else None
    jr = (resolved or {}).get("job") or {}
    cfg_all = (resolved or {}).get("config") or {}
    method = a.method or jr.get("method") or ((cfg_all.get("method") or {}).get("name")) or "base"
    kind = a.kind or jr.get("kind") or ("ref" if method == "base" else "main")
    seed = a.seed if a.seed is not None else int(jr.get("seed", 0))
    variant = a.variant or jr.get("variant") or "none"
    # exp layout <results_root>/<setting>/<job_id>/<hash>: a job config inside the run dir names the job
    in_layout = bool(a.job_config) and Path(a.job_config).resolve().parent == Path(a.run_dir).resolve()
    job_id = os.environ.get("BARRIER_JOB_ID") or a.job_id or jr.get("job_id") or \
        (Path(a.run_dir).resolve().parent.name if in_layout else None) or \
        (f"{a.setting}.base.ref.s{seed}" if kind == "ref" else f"{a.setting}.{method}.{variant}.s{seed}")
    job = {"job_id": job_id, "method": method, "variant": variant, "seed": seed, "kind": kind, "row": jr.get("row")}
    cfg = P.eval_config(a.setting, resolved, {"gen_batch_size": a.gen_batch_size,
                                              "metric_batch_size": a.metric_batch_size})
    from settings.eval.base_model import check_base_override
    check_base_override(cfg, a.setting, kind, method)   # hf_ema only for the diagnostic SD EMA reference
    run_dir = Path(a.run_dir)
    sets = [s for s in (a.sets or ",".join(cfg.get("sets") or P.SETS_BY_KIND[kind])).split(",") if s]
    proxy = bool(a.proxy or cfg_all.get("proxy") or cfg.get("profile") == "proxy")
    limits = {k: int(v) for k, v in (kv.split("=") for kv in a.limit.split(","))} if a.limit else {}
    device = a.device or ("cuda" if _cuda() else "cpu")
    ctx = P.Ctx(setting=a.setting, run_dir=run_dir, cfg=cfg, sets=sets,
                source=P.model_source(a.setting, run_dir, job, resolved, a.source), job=job, proxy=proxy,
                resolved=resolved, cache_dir=Path(a.cache_dir) if a.cache_dir else None,
                base_ref_dir=Path(a.base_ref_dir) if a.base_ref_dir else None, device=device,
                allow_missing_pair=a.allow_missing_pair, backends=backends or Backends(device, cfg), limits=limits)
    return a, ctx


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # pragma: no cover
        return False


def run(argv: Optional[List[str]] = None, backends: Optional[Backends] = None):
    a, ctx = make_ctx(argv, backends)
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = ctx.run_dir / "eval_shards"
    if not (shards_dir / "_started.json").exists():
        from exp.results_io import now_iso
        P._write_json(shards_dir / "_started.json", {"at": now_iso()})
    out = None
    if a.stage in ("gen", "score", "eval", "all"):
        n = 1 if a.stage == "all" else a.n_shards
        s = 0 if a.stage == "all" else a.shard
        t0 = time.time()
        if a.stage in ("gen", "eval", "all"):
            out = {"gen": P.stage_gen(ctx, s, n)}
        if a.stage in ("score", "eval", "all"):
            out = {**(out or {}), "score": P.stage_score(ctx, s, n)}
        P._write_json(shards_dir / f"{a.stage}_{s}of{n}.json", {"wall_s": time.time() - t0, **out})
    if a.stage == "ref-stats":
        stats, key = P.stage_ref_stats(ctx)
        out = {"key": key, "n": stats.n}
    if a.stage in ("merge", "all"):
        out = P.stage_merge(ctx)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run(argv)
    if isinstance(out, dict) and "metrics" in out:
        print(json.dumps(out["metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
