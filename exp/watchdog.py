"""Cluster-side watchdog: keeps the campaign moving with no laptop attached.

Runs from cron on the cluster LOGIN node (exp/watchdog_cron.sh, every 15 min, one tick per run):
Slurm accepts submissions only from login nodes. Each tick it

  1. evaluates gates (smoke logs / marker files) -> which job groups may be launched;
  2. runs exp/select_grid.py when DDPM grids are complete (the D15 rule; if every grid job is
     terminal but some are BLOCKED, it selects from the finished points with --allow-incomplete
     and records an ALERT);
  3. runs exp/launch.py for every open group (idempotent: missing stages, one retry, gates);
  4. writes status / alerts / a results snapshot under $SCRATCH/barrier/watchdog/.

    python -m exp.watchdog --cluster helios [--once] [--dry-run]

Config: exp/watchdog.yaml. Stop: touch $SCRATCH/barrier/watchdog/STOP-<cluster>.
"""
from __future__ import annotations

import argparse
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
        with open(self.home / f"watchdog-{self.cluster}.log", "a") as f:
            f.write(line + "\n")
        if alert:
            with open(self.home / f"ALERTS-{self.cluster}.txt", "a") as f:
                f.write(line + "\n")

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

    # -- launching
    def launch_groups(self) -> None:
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
            if self.dry:
                cmd.append("--dry-run")
            rc, out = run(cmd, env={k: str(v) for k, v in (g.get("env") or {}).items()})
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
        for step in (self.maybe_select_grid, self.launch_groups, self.report):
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
