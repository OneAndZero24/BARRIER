"""Cluster-side watchdog: keeps the campaign moving with no laptop attached.

Runs from cron on the cluster LOGIN node (exp/watchdog_cron.sh, every 15 min, one tick per run):
Slurm accepts submissions only from login nodes. Each tick it

  0. quota guard: holds our pending train/eval jobs when $SCRATCH inodes reach ``hold_at`` %
     (merges continue; each merge deletes its run's samples) and releases them below ``release_at``;
  1. evaluates gates (smoke logs / marker files) -> which job groups may be launched;
  2. runs exp/select_grid.py when DDPM grids are complete (the D15 rule; if every grid job is
     terminal but some are BLOCKED, it selects from the finished points with --allow-incomplete
     and records an ALERT);
  3. runs exp/launch.py for every open group (idempotent: missing stages, one retry, gates);
  4. keeps the cluster's immediate-start QOS slot busy (``now_slot``: moves the longest eligible
     pending job there; Helios "now" = 1 job, <= 12 h);
  5. deletes everything but logs/results of finished runs that nothing downstream needs any more
     (``prune``: sample images, checkpoints, masks, feature caches);
  6. writes status / alerts / a results snapshot under $SCRATCH/barrier/watchdog/ and copies the
     small result files (json/yaml/csv/parquet/logs, no images, no checkpoints) to ``backup``.

    python -m exp.watchdog --cluster helios [--once] [--dry-run]

Config: exp/watchdog.yaml. Stop: touch $SCRATCH/barrier/watchdog/STOP-<cluster>.
"""
from __future__ import annotations

import argparse
import fnmatch
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CFG = REPO / "exp" / "watchdog.yaml"


def _x(s: str) -> str:
    return os.path.expanduser(os.path.expandvars(str(s)))


def now() -> str:
    return dt.datetime.now().strftime("%F %T")


# ---------------------------------------------------------------- gates
def gate_state(gate: dict | None, today: dt.date | None = None) -> str:
    """'open' | 'pending' | 'failed' for one gate spec.

    gate keys (all optional, all must hold):
      log + pass_re [+ fail_re]   smoke log: open when pass_re matches, failed when fail_re matches
      marker / fail_marker        files: open when marker exists, failed when fail_marker exists
      not_before: YYYY-MM-DD      open only from that date on
    """
    if not gate:
        return "open"
    today = today or dt.date.today()
    states = []
    if "log" in gate:
        p = Path(_x(gate["log"]))
        txt = p.read_text(errors="replace") if p.exists() else ""
        if gate.get("fail_re") and re.search(gate["fail_re"], txt, re.M):
            states.append("failed")
        elif re.search(gate["pass_re"], txt, re.M):
            states.append("open")
        else:
            states.append("pending")
    if "marker" in gate or "fail_marker" in gate:
        if gate.get("fail_marker") and Path(_x(gate["fail_marker"])).exists():
            states.append("failed")
        elif gate.get("marker") and Path(_x(gate["marker"])).exists():
            states.append("open")
        else:
            states.append("pending")
    if "not_before" in gate:
        states.append("open" if today >= dt.date.fromisoformat(str(gate["not_before"])) else "pending")
    if "failed" in states:
        return "failed"
    return "pending" if "pending" in states else "open"


# ---------------------------------------------------------------- helpers
def run(cmd: list[str], env: dict | None = None, timeout: int = 1800) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, **(env or {})})
        return p.returncode, (p.stdout + p.stderr)
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout}s: {' '.join(cmd)}"


def grid_status(cluster: str) -> dict[str, list[str]]:
    """DDPM grid jobs on this cluster by state (done / blocked / other)."""
    from exp import runs
    from exp.launch import load_cluster, resolve_results_root
    from exp.registry import expand, load_plan
    root = resolve_results_root(load_cluster(cluster), None)
    out: dict[str, list[str]] = {"done": [], "blocked": [], "other": []}
    for j in expand(load_plan()):
        if j.setting != "ddpm" or j.cluster != cluster or j.resolved["job"]["kind"] != "grid":
            continue
        rdir = runs.run_dir(root, j.setting, j.job_id, j.config_hash)
        st = "done" if runs.is_complete(rdir, j.config_hash) else "blocked" if runs.is_blocked(rdir) else "other"
        out[st].append(j.job_id)
    return out


from exp.cleanup import (BACKUP_INCLUDE, IMG_EXT, KEEP_EXT, PRUNED, SAMPLES_PRUNED,  # noqa: F401
                         prune_run)


def prunable(jobs, root: str, is_complete, keep_grid_settings=()) -> list:
    """[(job, full)] of finished runs to prune (see Watchdog.cleanup): full=True when nothing downstream
    needs the run any more, full=False when only its samples can go (checkpoint still needed)."""
    from exp import runs
    rd = {j.job_id: runs.run_dir(root, j.setting, j.job_id, j.config_hash) for j in jobs}
    done = {j.job_id: rd[j.job_id].is_dir() and is_complete(rd[j.job_id], j.config_hash) for j in jobs}
    dependents: dict[str, list[str]] = {}
    for j in jobs:
        for d in j.depends_on:
            dependents.setdefault(d, []).append(j.job_id)
    gated_settings = {j.setting for j in jobs if j.gate}
    out = []
    for j in jobs:
        kind = j.resolved["job"]["kind"]
        if not done[j.job_id] or (rd[j.job_id] / PRUNED).exists() or kind == "analysis":
            continue
        if kind == "ref":
            # paired metrics of every eval of the setting read the base images
            if all(done[k.job_id] for k in jobs if k.setting == j.setting):
                out.append((j, True))
            continue
        full = (all(done.get(d, False) for d in dependents.get(j.job_id, []))   # attack/neighbour/analysis
                and not (kind == "grid" and (j.setting in gated_settings or j.setting in keep_grid_settings)))  # seed-0 rows reuse grid ckpts
        if full or not (rd[j.job_id] / SAMPLES_PRUNED).exists():
            out.append((j, full))
    return out


def _hours(t: str) -> float:
    d = 0
    if "-" in t:
        a, t = t.split("-", 1)
        d = int(a)
    p = [int(x) for x in t.split(":")]
    while len(p) < 3:
        p = [0] + p
    return d * 24 + p[0] + p[1] / 60 + p[2] / 3600


def _mem_mb(m: str) -> float:
    m = m.strip().upper()
    mult = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}
    return float(m[:-1]) * mult[m[-1]] if m and m[-1] in mult else float(m or 0)


def pick_now_candidate(squeue_out: str, ns: dict) -> tuple[str, str, bool] | None:
    """From ``squeue -o %i|%j|%l|%m|%C|%r|%Q|%q`` lines: (task id, name, needs mem lowering) of the
    eligible pending job with the longest limit (then highest priority) that fits the QOS."""
    qos = ns.get("qos", "now")
    best = None
    for ln in squeue_out.splitlines():
        parts = ln.strip().split("|")
        if len(parts) != 8:
            continue
        jid, name, lim, mem, cpus, reason, prio, q = parts
        if q == qos or reason not in ("Priority", "Resources") or not name.startswith("bx."):
            continue
        if name.split(".")[1] not in ns.get("settings", ["sd", "ddpm", "cls"]):
            continue
        try:
            h, mb, c, pr = _hours(lim), _mem_mb(mem), int(cpus), int(prio)
        except (ValueError, KeyError, IndexError):
            continue
        if h > float(ns.get("max_time_h", 12)) or c > int(ns.get("max_cpus", 72)):
            continue
        m = re.match(r"^(\d+)_\[(\d+)", jid)
        tid = f"{m.group(1)}_{m.group(2)}" if m else jid
        key = (h, pr)
        if best is None or key > best[0]:
            best = (key, tid, name, mb > float(ns.get("mem_mb", 120000)))
    return None if best is None else best[1:]


def files_pct(hpc_fs_out: str) -> float | None:
    """Inode usage of $SCRATCH in % from ``hpc-fs`` output (last column of the $SCRATCH line)."""
    for ln in hpc_fs_out.splitlines():
        if ln.strip().startswith("$SCRATCH"):
            try:
                return float(ln.split()[-1].rstrip("%"))
            except ValueError:
                return None
    return None


def gated_jobs(cluster: str) -> list[str]:
    from exp.registry import expand, load_plan
    return [j.job_id for j in expand(load_plan()) if j.cluster == cluster and j.gate]


class Watchdog:
    def __init__(self, cluster: str, cfg: dict, dry_run: bool = False):
        self.cluster, self.cfg, self.dry = cluster, cfg, dry_run
        self.home = Path(_x(cfg.get("home", "$SCRATCH/barrier/watchdog")))
        self.home.mkdir(parents=True, exist_ok=True)
        self.py = sys.executable

    def log(self, msg: str, alert: bool = False) -> None:
        line = f"[{now()}] {'ALERT ' if alert else ''}{msg}"
        print(line, flush=True)
        try:   # a full scratch must not kill the tick (the quota guard below needs to run)
            with open(self.home / f"watchdog-{self.cluster}.log", "a") as f:
                f.write(line + "\n")
            if alert:
                with open(self.home / f"ALERTS-{self.cluster}.txt", "a") as f:
                    f.write(line + "\n")
        except OSError:
            pass

    # -- grid selection
    def maybe_select_grid(self) -> None:
        if not self.cfg.get("select_grid") or not gated_jobs(self.cluster):
            return
        gs = grid_status(self.cluster)
        if not (gs["done"] or gs["blocked"]):
            return
        rc, out = run([self.py, "exp/select_grid.py", "--cluster", self.cluster] + (["--dry-run"] if self.dry else []))
        sel = [ln for ln in out.splitlines() if "select" in ln.lower()][-8:]
        self.log(f"select_grid rc={rc}: " + " | ".join(sel))
        if not gs["other"] and gs["blocked"]:
            flag = self.home / f"grid_incomplete_used-{self.cluster}"
            if not flag.exists():
                rc, out = run([self.py, "exp/select_grid.py", "--cluster", self.cluster, "--allow-incomplete"]
                              + (["--dry-run"] if self.dry else []))
                self.log(f"grid jobs blocked {gs['blocked']}; selected from finished points (--allow-incomplete) "
                         f"rc={rc}", alert=True)
                if not self.dry:
                    flag.write_text(now())

    def maybe_select_t2i(self) -> None:
        """D47: per-method SD/Flux B lambda as soon as that method's proxy grid is complete (exp/select_t2i.py)."""
        if not self.cfg.get("select_t2i"):
            return
        rc, out = run([self.py, "exp/select_t2i.py", "--cluster", self.cluster] + (["--dry-run"] if self.dry else []))
        new = [ln for ln in out.splitlines() if ln.startswith("selected ")]
        if new or rc != 0:
            self.log(f"select_t2i rc={rc}: " + " | ".join(new or out.splitlines()[-3:]), alert=True)

    # -- yield to the user's other work
    def yield_to(self) -> None:
        """While any job of ours matching ``yield_to.pattern`` (e.g. razvan-*) is pending and eligible (waiting
        for a GPU, not for a dependency), campaign jobs carry ``yield_to.nice`` extra niceness: new submissions
        via BARRIER_NICE_BASE, queued bx.* jobs raised in place. Running or dependency-held razvan jobs do not
        need it (nice also ranks us below every other user), so queued bx.* jobs are lowered back at once (D40, D41)."""
        self.nice_base = 0
        y = self.cfg.get("yield_to")
        if not y:
            return
        user, extra = os.environ.get("USER", ""), int(y.get("nice", 3000))
        rc, q = run(["squeue", "-u", user, "-h", "-o", "%i|%j|%y|%T|%r"])
        if rc != 0:
            return
        rows = [ln.split("|")[:4] + [ln.split("|")[4] if ln.count("|") >= 4 else ""]
                for ln in q.splitlines() if ln.count("|") >= 3]
        other = [r for r in rows if fnmatch.fnmatch(r[1], y["pattern"]) and r[3] == "PENDING"
                 and not r[4].startswith("Dependency")]
        state_f = self.home / f"yield-{self.cluster}"
        was = state_f.read_text().strip() == "on" if state_f.exists() else False
        on = bool(other)
        self.nice_base = extra if on else 0
        if on == was:
            return
        delta = extra if on else -extra
        n = 0
        for jid, name, nice, st, _ in rows:
            if st != "PENDING" or not name.startswith("bx."):
                continue
            new = max(0, int(nice or 0) + delta)
            if not self.dry and run(["scontrol", "update", f"JobId={jid.split('_')[0]}", f"Nice={new}"])[0] == 0:
                n += 1
        if not self.dry:
            state_f.write_text("on" if on else "off")
        self.log(f"yield_to {y['pattern']}: {'ON' if on else 'OFF'} ({len(other)} jobs) -> queued campaign jobs "
                 f"nice {'+' if on else '-'}{extra} ({n} updated)", alert=True)

    def ring_nice(self) -> None:
        """Re-apply every queued bx.* job's niceness each tick: nice_base (yield_to) + nice_per_ring x (ring - 1),
        merges nice_base only (as exp/launch.py submits them). Queued jobs were found reset to nice 0, so the
        spiral order is enforced here rather than trusted to the submission (D55)."""
        from exp.launch import load_cluster, parse_job_name
        from exp.registry import expand, load_plan
        ccfg = load_cluster(self.cluster)
        per = int(ccfg.get("nice_per_ring") or 0)
        if not per:
            return
        ring = {j.job_id: int(j.ring.lstrip("R")) for j in expand(load_plan())}
        rc, q = run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-t", "PD", "-o", "%i|%j|%y"])
        if rc != 0:
            return
        base_nice, seen, n = int(getattr(self, "nice_base", 0)), set(), 0
        for ln in q.splitlines():
            if ln.count("|") < 2:
                continue
            jid, name, nice = ln.split("|")[:3]
            base, job_id = jid.split("_")[0], parse_job_name(ccfg, name)
            if base in seen or job_id not in ring:
                continue
            seen.add(base)
            want = base_nice + (0 if name.endswith(".merge") else per * (ring[job_id] - 1))
            if int(nice or 0) != want and not self.dry \
                    and run(["scontrol", "update", f"JobId={base}", f"Nice={want}"])[0] == 0:
                n += 1
        if n:
            self.log(f"ring_nice: {n} queued jobs re-niced to their ring")

    # -- scratch file-quota guard
    def quota_guard(self) -> None:
        """Hold our pending train/eval jobs when $SCRATCH inodes reach ``hold_at`` %, release them
        below ``release_at`` %. Merges keep running (each merge deletes its run's samples), and while
        held only merges are (re)submitted."""
        self.held = False
        qg = self.cfg.get("quota_guard")
        if not qg:
            return
        rc, out = run(["hpc-fs"], timeout=120)
        pct = files_pct(out) if rc == 0 else None
        if pct is None:
            self.log(f"quota guard: cannot read hpc-fs (rc={rc})")
            return
        state = self.home / f"held-{self.cluster}.txt"
        user = os.environ.get("USER", "")
        if pct >= float(qg.get("hold_at", 85)):
            rc, q = run(["squeue", "-u", user, "-h", "-t", "PD", "-o", "%i|%j"])
            ids = sorted({ln.split("|")[0].split("_")[0] for ln in q.splitlines()
                          if "|" in ln and ln.split("|")[1].startswith("bx.") and not ln.endswith(".merge")})
            if ids and not self.dry:
                run(["scontrol", "hold", ",".join(ids)])
                prev = set(state.read_text().split()) if state.exists() else set()
                try:
                    state.write_text("\n".join(sorted(prev | set(ids))) + "\n")
                except OSError:
                    pass
            self.log(f"quota guard: $SCRATCH files at {pct:.1f}% -> held {len(ids)} pending train/eval jobs; "
                     f"no new submissions", alert=True)
            self.held = True
        elif state.exists():
            if pct <= float(qg.get("release_at", 75)):
                ids = state.read_text().split()
                if not self.dry:
                    run(["scontrol", "release", ",".join(ids)])
                    state.unlink()
                self.log(f"quota guard: $SCRATCH files at {pct:.1f}% -> released {len(ids)} jobs", alert=True)
            else:
                self.held = True   # between the thresholds: stay held until merges free enough

    # -- unblock jobs once a prerequisite exists (e.g. an asset built by a separate job)
    def unblock_when(self) -> None:
        for i, u in enumerate(self.cfg.get("unblock_when") or []):
            flag = self.home / f"unblocked-{self.cluster}-{i}"
            if flag.exists() or gate_state(u.get("gate")) != "open":
                continue
            cmd = [self.py, "exp/launch.py", "--cluster", self.cluster]
            for g in u["jobs"]:
                cmd += ["--unblock", g]
            if self.dry:
                self.log(f"would unblock {u['jobs']}")
                continue
            rc, out = run(cmd)
            self.log(f"unblock_when {u['jobs']}: gate open -> rc={rc} {out.strip()[-200:]}", alert=(rc != 0))
            if rc == 0:
                flag.write_text(now())

    # -- launching
    def launch_groups(self) -> None:
        held = getattr(self, "held", False)
        if held:
            self.log("quota guard holding: submitting merges only (they free files)")
        ring = str(self.cfg.get("ring", "R7"))
        for g in self.cfg.get("groups", []):
            name = g.get("name", ",".join(g["only"]))
            st = gate_state(g.get("gate"))
            last = self.home / f"gate-{self.cluster}-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}"
            if not last.exists() or last.read_text().strip() != st:
                self.log(f"gate {name}: {st}", alert=(st == "failed"))
                if not self.dry:
                    last.write_text(st)
            if st != "open":
                continue
            cmd = [self.py, "exp/launch.py", "--cluster", self.cluster, "--ring", str(g.get("ring", ring)),
                   "--max-queued", str(self.cfg.get("max_queued", 400))]
            for o in g["only"]:
                cmd += ["--only", o]
            for x in g.get("exclude") or []:
                cmd += ["--exclude", x]
            if held:
                cmd.append("--merge-only")
            if self.dry:
                cmd.append("--dry-run")
            env = {k: str(v) for k, v in (g.get("env") or {}).items()}
            env["BARRIER_NICE_BASE"] = str(getattr(self, "nice_base", 0))
            rc, out = run(cmd, env=env)
            keep = [ln for ln in out.splitlines() if re.search(r"submit |summary|BLOCK|rror|repair", ln)
                    and not ln.startswith("#")]
            subs = sum(1 for ln in keep if "submit " in ln)
            summ = next((ln for ln in reversed(keep) if "summary" in ln), "")
            self.log(f"launch {name}: rc={rc} submitted={subs} {summ.split('summary:')[-1].strip()}",
                     alert=(rc != 0 or "error=" in summ))
            for ln in keep:
                if "error " in ln:
                    self.log(ln, alert=True)
            if rc != 0:
                self.log("\n".join(out.splitlines()[-15:]))

    # -- immediate-start QOS slot
    def fill_now_slot(self) -> None:
        ns = self.cfg.get("now_slot")
        if not ns:
            return
        user, qos = os.environ.get("USER", ""), ns.get("qos", "now")
        rc, out = run(["squeue", "-u", user, "-h", "-q", qos, "-o", "%i"])
        if rc != 0 or out.strip():
            return  # slot taken (running or starting)
        rc, out = run(["squeue", "-u", user, "-h", "-t", "PD", "-o", "%i|%j|%l|%m|%C|%r|%Q|%q"])
        cand = pick_now_candidate(out, ns) if rc == 0 else None
        if not cand:
            return
        tid, name, lower_mem = cand
        cmd = ["scontrol", "update", f"JobId={tid}", f"QOS={qos}"]
        if lower_mem:
            cmd.append(f"MinMemoryNode={int(ns.get('mem_mb', 120000))}")
        if self.dry:
            self.log(f"now slot: would move {tid} {name}")
            return
        rc, o = run(cmd)
        self.log(f"now slot: {tid} {name} -> qos {qos} rc={rc} {o.strip()[:200]}", alert=(rc != 0))

    # -- disk hygiene
    def cleanup(self) -> None:
        """Delete everything but logs/results of finished runs nothing downstream needs (``prune``).

        Samples (images, eval feature parts) go as soon as a run is merged. The rest (checkpoints,
        masks, caches) goes when every job that depends on the run is merged on this cluster and no
        DDPM main row still awaits grid selection (grid runs). Base refs go only when every job of
        the setting is merged (paired metrics read their images). Analysis runs are never touched."""
        if not self.cfg.get("prune"):
            return
        from exp import runs
        from exp.launch import load_cluster, resolve_results_root
        from exp.registry import expand, load_plan
        root = resolve_results_root(load_cluster(self.cluster), None)
        todo = prunable(expand(load_plan()), root, runs.is_complete, self.cfg.get("keep_grid_ckpt") or ())
        tot_n = tot_b = 0
        for j, full in todo:
            if self.dry:
                self.log(f"would prune {'all' if full else 'samples of'} {j.job_id}")
                continue
            n, b = prune_run(runs.run_dir(root, j.setting, j.job_id, j.config_hash), full=full)
            tot_n, tot_b = tot_n + n, tot_b + b
        if todo and not self.dry:
            self.log(f"pruned {len(todo)} finished runs: {tot_n} files, {tot_b / 2**30:.1f} GiB")

    def backup(self) -> None:
        dest = self.cfg.get("backup")
        if not dest or self.dry:
            return
        from exp.launch import load_cluster, resolve_results_root
        root = resolve_results_root(load_cluster(self.cluster), None)
        dest = Path(_x(dest)) / self.cluster
        dest.mkdir(parents=True, exist_ok=True)
        inc = ["--include=*/"] + [f"--include=*{e}" for e in BACKUP_INCLUDE] + ["--exclude=*"]
        for src, sub in ((root, "results"), (str(self.home), "watchdog")):
            rc, o = run(["rsync", "-a", "--prune-empty-dirs", "--max-size=50m", *inc, f"{src}/", f"{dest / sub}/"],
                        timeout=1800)
            if rc != 0:
                self.log(f"backup {sub} rc={rc}: {o.strip().splitlines()[-1] if o.strip() else ''}", alert=True)

    # -- reporting
    def report(self) -> None:
        rc, out = run([self.py, "exp/status.py", "--cluster", self.cluster, "--only-cluster", "--jobs"])
        (self.home / f"status-{self.cluster}.txt").write_text(f"{now()}\n{out}")
        blocked = sorted({m.group(2) for ln in out.splitlines()
                          if (m := re.match(r"^R\d+\s+P\d\s+(\w+)\s+\S+\s+\S+\s+(\S+)\s*$", ln)) and m.group(1) == "blocked"})
        bf = self.home / f"blocked-{self.cluster}.txt"
        prev = set(bf.read_text().split()) if bf.exists() else set()
        new = [b for b in blocked if b not in prev]
        if new:
            self.log(f"newly BLOCKED (failed twice): {new}", alert=True)
        bf.write_text("\n".join(blocked) + "\n")
        if self.cfg.get("collect", True):
            out_pq = self.home / f"all-{self.cluster}.parquet"
            rc, o = run([self.py, "exp/collect.py", "--cluster", self.cluster, "--out", str(out_pq)], timeout=900)
            if rc != 0:
                self.log(f"collect rc={rc}: {o.splitlines()[-1] if o else ''}")

    def tick(self) -> None:
        self.log(f"tick ({self.cluster})")
        for step in (self.yield_to, self.ring_nice, self.quota_guard, self.cleanup, self.maybe_select_grid, self.maybe_select_t2i, self.unblock_when, self.launch_groups,
                     self.fill_now_slot, self.report, self.backup):
            try:
                step()
            except Exception as e:  # keep the loop alive; surface it
                self.log(f"{step.__name__} raised {type(e).__name__}: {e}", alert=True)

    def loop(self, deadline_s: float) -> None:
        period = int(self.cfg.get("period_s", 900))
        while True:
            if (self.home / f"STOP-{self.cluster}").exists():
                self.log("STOP file present: exiting")
                return
            self.tick()
            if time.time() + period > deadline_s:
                return
            time.sleep(period)


def load_cfg(cluster: str, path: Path | str = DEFAULT_CFG) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    if cluster not in raw:
        raise SystemExit(f"no watchdog config for {cluster}")
    return {**raw.get("defaults", {}), **raw[cluster]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--runtime-s", type=float, default=float(os.environ.get("WATCHDOG_RUNTIME_S", 20 * 3600)))
    a = ap.parse_args(argv)
    w = Watchdog(a.cluster, load_cfg(a.cluster, a.config), dry_run=a.dry_run)
    if a.once:
        w.tick()
    else:
        w.loop(time.time() + a.runtime_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
