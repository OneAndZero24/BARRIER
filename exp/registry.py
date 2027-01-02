"""Expand exp/plan.yaml into ordered job specs.

    python exp/registry.py                 # list all jobs in launch order
    python exp/registry.py --ring R3 --table robustness --json
"""
from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

if __package__ in (None, ""):
    import _bootstrap  # noqa: F401

import yaml

from exp.runs import config_hash as _config_hash

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
DEFAULT_PLAN = EXP_DIR / "plan.yaml"

RINGS = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")
PRIORITIES = ("P0", "P1", "P2")
STAGE_ORDER = ("train", "eval", "merge")


def ring_num(r: str | int) -> int:
    """'R3' | '3' | '<=R3' | 3 -> 3."""
    s = str(r).strip().lstrip("<=").strip().upper().lstrip("R")
    n = int(s)
    if not 1 <= n <= len(RINGS):
        raise ValueError(f"ring out of range: {r}")
    return n


def priority_num(p: str) -> int:
    return PRIORITIES.index(p)


def deep_merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def row_slug(row: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", row) if row else ""


@dataclass
class JobSpec:
    job_id: str
    setting: str
    method: str
    variant: str
    seed: int
    kind: str                      # main | ref | attack | neighbour | ablation | analysis
    row: str | None                # e.g. "abl:lam0" for ablation rows
    ring: str
    priority: str
    cost_gpu_h: float
    cluster: str
    entrypoint: dict[str, str]     # stage -> command template
    stages: tuple[str, ...]
    config: dict                   # merged config overrides
    base_config: str | None
    eval_shards: int
    depends_on: tuple[str, ...]
    table_tags: tuple[str, ...]
    time: dict[str, str]
    gate: str = ""                 # non-empty => launch skips the job (e.g. awaiting grid selection)
    also_clusters: tuple = ()      # plan cluster_also: deterministic jobs (base refs) also run here
    spiral: tuple = field(default=(), repr=False)
    resolved: dict = field(default_factory=dict, repr=False)
    config_hash: str = ""

    @property
    def sort_key(self) -> tuple:
        return (ring_num(self.ring), priority_num(self.priority), self.spiral, self.cost_gpu_h, self.job_id)

    def identity(self) -> dict:
        return {"job_id": self.job_id, "setting": self.setting, "method": self.method,
                "variant": self.variant, "seed": self.seed, "kind": self.kind, "row": self.row}

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("spiral")
        d["stages"] = list(self.stages)
        d["depends_on"] = list(self.depends_on)
        d["table_tags"] = list(self.table_tags)
        return d


# ---------------------------------------------------------------- spiral rule
def assign_ring(kind: str, setting: str, method: str, variant: str, seed: int, priority: str,
                r1_methods: Iterable[str]) -> str:
    """Spiral rule. R7 is never assigned automatically (explicit `ring: R7` only)."""
    if kind == "main" and variant == "P":
        return "R6"
    if priority == "P2":
        return "R6"
    if seed == 0:
        if kind == "main":
            return "R1" if f"{setting}.{method}" in set(r1_methods) else "R2"
        return "R3"
    if seed == 1:
        return "R4"
    if seed == 2:
        return "R5"
    return "R6"


def _idx(seq: list, x: Any) -> int:
    return seq.index(x) if x in seq else len(seq)


def spiral_key(plan: dict, ring: str, kind: str, setting: str, method: str, variant: str,
               seed: int, row: str | None) -> tuple:
    settings = plan.get("setting_order", list(plan["settings"]))
    kinds = plan.get("kind_order", [])
    variants = list(plan.get("variants", [])) + ["none"]
    methods = list(plan["settings"].get(setting, {}).get("methods", {}))
    k = (_idx(kinds, kind), _idx(settings, setting), _idx(methods, method), _idx(variants, variant), row or "")
    if ring == "R6":  # seed spiral: all of seed 0 (ddpm -> sd -> flux), then seed 1, ...
        return (seed,) + k
    return k + (seed,)


# ---------------------------------------------------------------- expansion
def _resolve_base_config(path: str | None, repo_root: Path) -> dict:
    if not path:
        return {}
    p = (repo_root / path) if not Path(path).is_absolute() else Path(path)
    if not p.exists():
        raise FileNotFoundError(f"base_config not found: {p}")
    return yaml.safe_load(p.read_text()) or {}


def _cost(setting_cfg: dict, stages: Iterable[str], override: Any) -> float:
    if override is None:
        c = setting_cfg.get("cost_gpu_h", {})
        if isinstance(c, (int, float)):
            return float(c)
        return float(sum(c.get(s, 0.0) for s in stages))
    return float(override)


def _variant_overrides(plan: dict, scfg: dict, variant: str | None) -> dict:
    if not variant or variant == "none":
        return {}
    return deep_merge(plan.get("variant_overrides", {}).get(variant, {}),
                      scfg.get("variant_overrides", {}).get(variant, {}))


def _cluster_for(plan: dict, job_id: str, default: str) -> str:
    """plan `cluster_overrides`: first {glob, cluster} whose glob matches job_id wins (not part of the config hash)."""
    import fnmatch
    if os.environ.get("BARRIER_IGNORE_CLUSTER_OVERRIDES") == "1":   # watchdog fallback: run them where the setting lives
        return default
    for o in plan.get("cluster_overrides") or []:
        if fnmatch.fnmatchcase(job_id, o["glob"]):
            return o["cluster"]
    return default


def _make_job(plan: dict, *, job_id: str, setting: str, method: str, variant: str, seed: int,
              kind: str, row: str | None, priority: str, ring: str | None, stages: list[str],
              overrides: dict, cost_override: Any, eval_shards: int | None, depends_on: list[str],
              table_tags: list[str], entrypoint: dict | None, gate: str = "",
              time_override: dict | None = None) -> JobSpec:
    scfg = plan["settings"][setting]
    if ring in (None, "auto"):
        ring = assign_ring(kind, setting, method, variant, seed, priority, plan.get("r1_methods", []))
    ring = f"R{ring_num(ring)}"
    ep_all = deep_merge(plan.get("default_entrypoint", {}), scfg.get("entrypoint", {}))
    ep_all = deep_merge(ep_all, entrypoint or {})
    ep = {s: ep_all[s] for s in stages}
    stage_time = {**scfg.get("time", {}), **(time_override or {})}   # generator `time` wins (not hashed)
    return JobSpec(
        job_id=job_id, setting=setting, method=method, variant=variant, seed=int(seed), kind=kind,
        row=row, ring=ring, priority=priority,
        cost_gpu_h=_cost(scfg, stages, cost_override),
        cluster=_cluster_for(plan, job_id, scfg.get("cluster", "athena")),
        also_clusters=tuple(o["cluster"] for o in plan.get("cluster_also") or []
                            if fnmatch.fnmatchcase(job_id, o["glob"])),
        entrypoint=ep, stages=tuple(stages), config=overrides,
        base_config=scfg.get("base_config"),
        eval_shards=int(eval_shards if eval_shards is not None else scfg.get("eval_shards", 1)) if "eval" in stages else 0,
        depends_on=tuple(depends_on), table_tags=tuple(dict.fromkeys(table_tags)),
        time={s: stage_time.get(s, "48:00:00") for s in stages}, gate=gate,
        spiral=spiral_key(plan, ring, kind, setting, method, variant, seed, row),
    )


def set_path(d: dict, dotted: str, value: Any) -> dict:
    """deep_merge(d, {a: {b: value}}) for dotted='a.b'."""
    over: dict = {}
    cur = over
    keys = dotted.split(".")
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value
    return deep_merge(d, over)


def get_path(d: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_selection(plan: dict, repo_root: Path) -> dict[str, dict]:
    """{setting: selected_hparams dict} for settings with a `selection:` block (missing file -> {})."""
    out = {}
    for setting, scfg in plan["settings"].items():
        sel = scfg.get("selection")
        if not sel:
            continue
        p = Path(sel["file"])
        p = p if p.is_absolute() else repo_root / p
        out[setting] = (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}
    return out


def _apply_selection(scfg: dict, selection: dict, method: str, variant: str, seed: int,
                     ov: dict) -> tuple[dict, list[str], str]:
    """Main-row hyper-parameter from the grid selection (DECISIONS D15).

    Returns (overrides, depends_on, gate). Seed 0 reuses the selected grid run's
    checkpoint (`reuse_ckpt_from` + a dependency, so the grid run's hash enters the config).
    """
    sel_cfg = scfg.get("selection")
    if not sel_cfg or method not in sel_cfg.get("methods", []) or variant not in sel_cfg.get("params", {}):
        return ov, [], ""
    param = sel_cfg["params"][variant]
    if isinstance(param, dict):            # per-method parameter (D56: only some methods select R)
        if method not in param:
            return ov, [], ""
        param = param[method]
    entry = ((selection.get("selected") or {}).get(method) or {}).get(variant)
    if not entry:
        return ov, [], (f"awaiting grid selection for {method}/{variant} "
                        f"(run exp/select_grid.py -> {sel_cfg['file']})")
    ov = set_path(ov, param, entry["value"])
    deps: list[str] = []
    if seed == 0 and entry.get("job_id"):
        ov = deep_merge(ov, {"reuse_ckpt_from": {"job_id": entry["job_id"]}})
        deps = [entry["job_id"]]
    return ov, deps, ""


def _expand_main(plan: dict, selection: dict | None = None) -> list[JobSpec]:
    jobs = []
    pri = plan.get("priority", {})
    selection = selection or {}
    for setting, scfg in plan["settings"].items():
        for method, mcfg in scfg.get("methods", {}).items():
            mcfg = mcfg or {}
            for variant in plan["variants"]:
                # D19: P is an ablation (DDPM + SD only, if time allows), not a main-table variant
                if variant == "P" and f"{setting}.{method}" not in set(plan.get("p_ablation_scope", [])):
                    continue
                for seed in plan["seeds"]:
                    ov = deep_merge(scfg.get("overrides", {}), _variant_overrides(plan, scfg, variant))
                    ov = deep_merge(ov, mcfg.get("overrides", {}))
                    ov, deps, gate = _apply_selection(scfg, selection.get(setting, {}), method, variant, seed, ov)
                    tags = list(scfg.get("table_tags", [])) + list(mcfg.get("extra_tags", {}).get(variant, []))
                    if variant == "P":
                        tags = list(plan.get("p_ablation_tags", ["pointwise_ablation"]))
                    priority = pri.get("main_P", "P1") if variant == "P" else pri.get("main_RB", "P0")
                    jobs.append(_make_job(
                        plan, job_id=f"{setting}.{method}.{variant}.s{seed}", setting=setting,
                        method=method, variant=variant, seed=seed, kind="main", row=None,
                        priority=mcfg.get("priority", priority), ring=mcfg.get("ring"),
                        stages=list(STAGE_ORDER), overrides=ov, cost_override=None,
                        eval_shards=None, depends_on=deps, table_tags=tags,
                        entrypoint=mcfg.get("entrypoint"), gate=gate))
    return jobs


def _expand_secondary(plan: dict, selection: dict | None = None) -> list[JobSpec]:
    jobs = []
    selection = selection or {}
    for block in plan.get("secondary", []) or []:
        settings = block.get("settings") or [block["setting"]]
        for setting in settings:
            scfg = plan["settings"][setting]
            methods = block.get("methods", ["base"])
            methods = list(scfg.get("methods", {})) if methods == "*" else list(methods)
            for method in methods:
                mcfg = scfg.get("methods", {}).get(method) or {}
                rows = list(block.get("rows", [None]))
                row_ov = dict(block.get("row_overrides") or {})
                if block.get("grid"):  # {param: dotted.key, values: [...]} -> rows "grid:<leaf>=<v>"
                    g = block["grid"]
                    leaf = g["param"].split(".")[-1]
                    rows = [f"grid:{leaf}={v:g}" for v in g["values"]]
                    row_ov = {r: set_path({}, g["param"], v) for r, v in zip(rows, g["values"])}
                for variant in block.get("variants", ["none"]):
                    for row in rows:
                        for seed in block.get("seeds", [0]):
                            fmt = dict(setting=setting, method=method, variant=variant, seed=seed,
                                       row=row or "", row_slug=row_slug(row))
                            cfg_variant = block.get("base_variant", variant)
                            ov = deep_merge(scfg.get("overrides", {}), _variant_overrides(plan, scfg, cfg_variant))
                            ov = deep_merge(ov, mcfg.get("overrides", {}))
                            ov = deep_merge(ov, block.get("overrides", {}))
                            if row:
                                ov = deep_merge(ov, row_ov.get(row, {}))
                            gate = ""
                            if block.get("use_selection"):   # D48: the main B row's selected value, no ckpt reuse
                                ov, _, gate = _apply_selection(scfg, selection.get(setting, {}), method, cfg_variant, 1, ov)
                            tags = block.get("table_tags", [])
                            tags = tags.get(setting, []) if isinstance(tags, dict) else tags
                            cost = block.get("cost_gpu_h")
                            if isinstance(cost, dict):
                                cost = cost.get(setting)
                            jobs.append(_make_job(
                                plan, job_id=block["job_id"].format(**fmt), setting=setting,
                                method=method, variant=variant, seed=seed, kind=block["kind"], row=row,
                                priority=block.get("priority", "P1"), ring=block.get("ring"),
                                stages=list(block.get("stages", STAGE_ORDER)), overrides=ov,
                                cost_override=cost, eval_shards=block.get("eval_shards"),
                                depends_on=[d.format(**fmt) for d in block.get("depends_on", [])],
                                table_tags=list(tags),
                                entrypoint=deep_merge(block.get("entrypoint") or {}, mcfg.get("entrypoint") or {}),
                                gate=gate, time_override=block.get("time")))
    return jobs


def expand(plan: dict | None = None, repo_root: Path | str = REPO_ROOT,
           selection: dict | None = None) -> list[JobSpec]:
    """Expand the plan into JobSpecs (with resolved config + hash), sorted by launch order.

    `selection` ({setting: selected_hparams}) replaces the files named by the
    settings' `selection:` blocks (used by tests)."""
    plan = load_plan() if plan is None else plan
    repo_root = Path(repo_root)
    if selection is None:
        selection = load_selection(plan, repo_root)
    jobs = _expand_main(plan, selection) + _expand_secondary(plan, selection)
    by_id: dict[str, JobSpec] = {}
    for j in jobs:
        if j.job_id in by_id:
            raise ValueError(f"duplicate job_id {j.job_id}")
        if j.priority not in PRIORITIES:
            raise ValueError(f"{j.job_id}: bad priority {j.priority}")
        by_id[j.job_id] = j
    for j in jobs:
        for d in j.depends_on:
            if d not in by_id:
                raise ValueError(f"{j.job_id} depends on unknown job {d}")

    base_cache: dict[str | None, dict] = {}

    def resolve(j: JobSpec, stack=()) -> None:
        if j.config_hash:
            return
        if j.job_id in stack:
            raise ValueError(f"dependency cycle at {j.job_id}")
        for d in j.depends_on:
            resolve(by_id[d], stack + (j.job_id,))
        if j.base_config not in base_cache:
            base_cache[j.base_config] = _resolve_base_config(j.base_config, repo_root)
        j.resolved = {
            "job": {k: v for k, v in j.identity().items() if k != "job_id"},
            "base_config": j.base_config,
            "config": deep_merge(base_cache[j.base_config], j.config),
            "upstream": {d: by_id[d].config_hash for d in j.depends_on},
        }
        j.config_hash = _config_hash(j.resolved)

    for j in jobs:
        resolve(j)
    return sorted(jobs, key=lambda j: j.sort_key)


def load_plan(path: Path | str = DEFAULT_PLAN) -> dict:
    return yaml.safe_load(Path(path).read_text())


def select(jobs: list[JobSpec], *, cluster: str | None = None, max_ring: str | int | None = None,
           tables: Iterable[str] | None = None, only: Iterable[str] | None = None,
           with_deps: bool = True) -> list[JobSpec]:
    """Filter jobs. `tables` selects jobs tagged for any of the tables (plus their dependencies)."""
    by_id = {j.job_id: j for j in jobs}
    sel = list(jobs)
    tables = list(tables or [])
    only = list(only or [])
    if tables:
        keep = {j.job_id for j in sel if set(j.table_tags) & set(tables)}
        if with_deps:
            frontier = list(keep)
            while frontier:
                for d in by_id[frontier.pop()].depends_on:
                    if d not in keep:
                        keep.add(d)
                        frontier.append(d)
        sel = [j for j in sel if j.job_id in keep]
    if only:
        sel = [j for j in sel if any(fnmatch.fnmatchcase(j.job_id, g) for g in only)]
    if max_ring is not None:
        sel = [j for j in sel if ring_num(j.ring) <= ring_num(max_ring)]
    if cluster:
        sel = [j for j in sel if j.cluster == cluster or cluster in j.also_clusters]
    return sel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--cluster")
    ap.add_argument("--ring", help="max ring, e.g. R3")
    ap.add_argument("--table", action="append")
    ap.add_argument("--only", action="append")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    jobs = select(expand(load_plan(a.plan)), cluster=a.cluster, max_ring=a.ring, tables=a.table, only=a.only)
    if a.json:
        print(json.dumps([j.to_dict() for j in jobs], indent=1))
        return 0
    print(f"{'#':>4} {'ring':4} {'pri':3} {'cost':>6} {'cluster':7} {'hash':12}  job_id  [tags]")
    for i, j in enumerate(jobs):
        print(f"{i:4d} {j.ring:4} {j.priority:3} {j.cost_gpu_h:6.1f} {j.cluster:7} {j.config_hash}  "
              f"{j.job_id}  [{','.join(j.table_tags)}]" + (f"  GATED: {j.gate}" if j.gate else ""))
    print(f"{len(jobs)} jobs, {sum(j.cost_gpu_h for j in jobs):.1f} GPU-h planned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
