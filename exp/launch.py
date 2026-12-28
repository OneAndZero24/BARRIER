"""Render and submit sbatch scripts for the campaign. Run it ON the cluster login node.

    python exp/launch.py --cluster athena --dry-run                 # print scripts, submit nothing
    python exp/launch.py --cluster athena --max-queued 20 --ring R2
    python exp/launch.py --cluster helios --table i2p_flux_rows
    python exp/launch.py --cluster athena --only 'ddpm.rl.*.s0'
    python exp/launch.py --cluster athena --unblock 'sd.*'           # clear BLOCKED/retries

Each job = train -> eval shards (slurm array, --dependency=afterok:<train>) -> merge
(--dependency=afterok:<eval array>). Stages already done (matching config hash) are not
submitted. Jobs are submitted in registry order (ring, priority, spiral, cost) while the number
of campaign jobs in `squeue -u $USER` stays <= --max-queued. Complete or queued jobs are never
resubmitted. A job that was submitted, left the queue and is not complete gets one automatic
retry (recorded in <run_dir>/retries); the next failure writes <run_dir>/BLOCKED.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import fnmatch
import getpass
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    import _bootstrap  # noqa: F401

import yaml

from exp import runs
from exp.registry import DEFAULT_PLAN, JobSpec, expand, load_plan, select

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
DEFAULT_CLUSTERS = EXP_DIR / "clusters.yaml"
CORE_TEST = "tests/test_core_untouched.py"
STUB_MARKER = "exp.stub"


# ---------------------------------------------------------------- config
def load_cluster(name: str, path: Path | str = DEFAULT_CLUSTERS) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    if name not in raw.get("clusters", {}):
        raise SystemExit(f"unknown cluster {name!r}; known: {sorted(raw.get('clusters', {}))}")
    cfg = dict(raw.get("defaults", {}))
    cfg.update(raw["clusters"][name] or {})
    cfg["name"] = name
    return cfg


def resolve_results_root(cfg: dict, override: str | None) -> str:
    return os.path.expanduser(os.path.expandvars(override or cfg["results_root"]))


def _time_to_s(t: str) -> int:
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = [int(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return days * 86400 + h * 3600 + m * 60 + s


def cap_time(t: str, max_t: str) -> str:
    return max_t if _time_to_s(t) > _time_to_s(max_t) else t


# ---------------------------------------------------------------- rendering
def fill(template: str, **kw) -> str:
    """Replace only known {placeholders}; leaves bash ${VAR} untouched."""
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def job_name(cfg: dict, job_id: str, stage: str) -> str:
    return f"{cfg.get('job_prefix', 'bx')}.{job_id}.{stage}"


def parse_job_name(cfg: dict, name: str) -> str | None:
    prefix = f"{cfg.get('job_prefix', 'bx')}."
    if not name.startswith(prefix) or "." not in name[len(prefix):]:
        return None
    return name[len(prefix):].rsplit(".", 1)[0]


def env_for(cfg: dict, setting: str | None = None) -> dict:
    """The env spec for a job: clusters.yaml `env_by_setting[setting]` if present, else `env`."""
    by = cfg.get("env_by_setting") or {}
    return (by.get(setting) if setting else None) or cfg.get("env") or {}


def mem_for(cfg: dict, setting: str | None = None) -> str:
    """Host RAM for a job: clusters.yaml `mem_by_setting[setting]` if present, else `mem`."""
    return (cfg.get("mem_by_setting") or {}).get(setting) or cfg["mem"]


def _env_block(cfg: dict, setting: str | None = None, repo_dir: str = "") -> list[str]:
    env = env_for(cfg, setting)
    lines = []
    for m in cfg.get("modules") or []:
        lines.append(f"ml {m}")
    if env.get("type") == "conda":
        lines += [f'source "{env["conda_sh"]}"', "set +u  # conda activate scripts reference unset vars",
                  f'conda activate "{env["name"]}"', "set -u"]
    elif env.get("type") == "venv":
        lines += [f'source "{env["path"]}/bin/activate"']
    elif env.get("type") == "script":
        # an envs/activate_<setting>_<cluster>.sh script (modules, venv, caches, asset paths, thread counts)
        path = env["path"].replace("{repo_dir}", repo_dir)
        lines += [f'export BARRIER_ROOT="{repo_dir}"' if repo_dir else ":",
                  "set +u  # activation scripts reference unset vars", f'source "{path}"', "set -u"]
    elif env:
        raise ValueError(f"unknown env type {env.get('type')!r}")
    return lines


def array_spec(idx: list[int]) -> str:
    """[0,1,2,5,7,8] -> '0-2,5,7-8'."""
    idx = sorted(set(idx))
    parts, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        parts.append(str(idx[i]) if i == j else f"{idx[i]}-{idx[j]}")
        i = j + 1
    return ",".join(parts)


def render_sbatch(job: JobSpec, stage: str, cfg: dict, *, run_dir: str, repo_dir: str,
                  dependency: list[str] | None = None, array: list[int] | None = None,
                  keep_samples: bool = False) -> str:
    """Render one stage's sbatch script (as text).

    Merge jobs clean up after themselves: after a successful finalize the run's samples (images,
    eval feature parts, FID link folders) are deleted (exp/cleanup.py), unless ``keep_samples``
    (base refs whose images other jobs read). Merges also skip the per-ring nice, so they run
    ahead of our own train/eval jobs and unmerged sample folders do not pile up."""
    account = cfg.get("account") or "TODO_SET_ACCOUNT_IN_exp/clusters.yaml"
    log = f"{run_dir}/logs/{stage}-%A_%a.out" if stage == "eval" else f"{run_dir}/logs/{stage}-%j.out"
    hdr = [
        "#!/bin/bash -l" if cfg.get("login_shell") else "#!/bin/bash",
        f"#SBATCH --job-name={job_name(cfg, job.job_id, stage)}",
        f"#SBATCH --partition={cfg['partition']}",
        f"#SBATCH --account={account}",
        f"#SBATCH --time={cap_time(job.time.get(stage, cfg['max_time']), cfg['max_time'])}",
        f"#SBATCH --gres={cfg['gres']}",
        f"#SBATCH --cpus-per-task={cfg['cpus_per_task']}",
        f"#SBATCH --mem={mem_for(cfg, job.setting)}",
        f"#SBATCH --output={log}",
    ]
    # nice_base: the whole campaign yields to the cluster user's other work (D40); nice_per_ring:
    # earlier rings first among our own jobs; merges skip the ring offset (they free files, D37)
    nice = int(os.environ.get("BARRIER_NICE_BASE", cfg.get("nice_base") or 0))   # watchdog `yield_to` sets it
    if stage != "merge":
        nice += int(cfg.get("nice_per_ring") or 0) * (int(job.ring.lstrip("R")) - 1)
    if nice > 0:
        hdr.append(f"#SBATCH --nice={nice}")   # earlier rings first among our own jobs
    if cfg.get("qos"):
        hdr.append(f"#SBATCH --qos={cfg['qos']}")
    if stage == "eval":
        idx = array if array is not None else list(range(job.eval_shards))
        hdr.append(f"#SBATCH --array={array_spec(idx)}")
    if dependency:
        hdr.append(f"#SBATCH --dependency=afterok:{':'.join(dependency)}")
        hdr.append("#SBATCH --kill-on-invalid-dep=yes")
    hdr += list(cfg.get("extra_sbatch") or [])

    stage_id = "eval.${SLURM_ARRAY_TASK_ID}" if stage == "eval" else stage
    cmd = fill(job.entrypoint[stage], run_dir='"$RUN_DIR"', seed=job.seed,
               config=f'"$RUN_DIR/{runs.CONFIG_NAME}"', job_id=job.job_id, config_hash='"$CONFIG_HASH"',
               stage=stage, shard='"${SLURM_ARRAY_TASK_ID}"', n_shards=job.eval_shards)
    fallback = cfg.get("scratch_fallback")
    body = [
        "",
        f"# {job.job_id} [{stage}] ring={job.ring} priority={job.priority} cost~{job.cost_gpu_h} GPU-h",
        "# generated by exp/launch.py; do not edit (re-run launch.py instead)",
        "set -euo pipefail",
        "",
        "# ---- environment",
        *_env_block(cfg, job.setting, repo_dir),
        *([f'export SCRATCH="${{SCRATCH:-{fallback}}}"'] if fallback else []),
        ': "${SCRATCH:?SCRATCH is not set}"',
        "export SCRATCH",
        f'if [ "${{USER:-}}" != "{cfg.get("expected_user", "")}" ]; then echo "[barrier] warning: running as ${{USER:-?}}"; fi',
        f'CACHE_BASE="{cfg["cache_base"]}"',
        'export HF_HOME="$CACHE_BASE/huggingface"',
        'export TORCH_HOME="$CACHE_BASE/torch"',
        'export XDG_CACHE_HOME="$CACHE_BASE"',
        f'export TMPDIR="{cfg["tmpdir"]}"',
        'export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"',
        "export WANDB_MODE=disabled",
        'mkdir -p "$HF_HOME" "$TORCH_HOME" "$TMPDIR"',
        *list(cfg.get("extra_setup") or []),
        "",
        "# ---- Hugging Face token (read from file, never printed)",
        f'HF_TOKEN_FILE="{cfg["hf_token_file"]}"',
        'if [ -z "${HUGGINGFACE_HUB_TOKEN:-}" ] && [ -r "$HF_TOKEN_FILE" ]; then',
        '    HUGGINGFACE_HUB_TOKEN="$(tr -d \'\\r\\n\' < "$HF_TOKEN_FILE")"',
        "    export HUGGINGFACE_HUB_TOKEN",
        '    export HF_TOKEN="$HUGGINGFACE_HUB_TOKEN"',
        "fi",
        "",
        "nvidia-smi -L",
        f'cd "{repo_dir}"',
        f'export PYTHONPATH="{repo_dir}:${{PYTHONPATH:-}}"',
        "",
        "# ---- ground rule 1: core must be byte-identical (abort on failure)",
        f'python -m pytest -q {CORE_TEST} || {{ echo "[barrier] core check failed; aborting" >&2; exit 1; }}',
        "",
        "# ---- stage",
        f'export BARRIER_CLUSTER="{cfg["name"]}"',
        f'export BARRIER_JOB_ID="{job.job_id}"',
        f'export BARRIER_STAGE="{stage}"',
        f'RUN_DIR="{run_dir}"',
        f'CONFIG_HASH="{job.config_hash}"',
        f'STAGE_ID="{stage_id}"',
        'export BARRIER_RUN_DIR="$RUN_DIR" BARRIER_CONFIG_HASH="$CONFIG_HASH"',
        'mkdir -p "$RUN_DIR/logs" "$RUN_DIR/samples" "$RUN_DIR/stages"',
        'if python -m exp.runs is-done --run-dir "$RUN_DIR" --stage "$STAGE_ID" --config-hash "$CONFIG_HASH"; then',
        "    exit 0",
        "fi",
        cmd,
    ]
    if stage == "merge":
        body.append('python -m exp.runs finalize --run-dir "$RUN_DIR" --config-hash "$CONFIG_HASH"')
        if not keep_samples:
            body.append('python -m exp.cleanup --run-dir "$RUN_DIR" --samples '
                        '|| echo "[barrier] warning: sample cleanup failed" >&2')
    else:
        body.append('python -m exp.runs mark --run-dir "$RUN_DIR" --stage "$STAGE_ID" --config-hash "$CONFIG_HASH"')
    body.append('echo "[barrier] $BARRIER_JOB_ID $STAGE_ID ok"')
    return "\n".join(hdr + body) + "\n"


INFRA_ERRORS = ("Errno 122", "Disk quota exceeded", "Errno 28", "No space left on device")


def _since_last_submission(rdir) -> float | None:
    subs = runs.read_submissions(rdir)
    if not subs:
        return None
    try:
        return _dt.datetime.fromisoformat(str(subs[-1]["at"])).timestamp()
    except (KeyError, ValueError):
        return None


def quota_failure(rdir) -> bool:
    """True if any stage log written since the run's last submission (or, without a record, the newest
    log) shows a storage error: file quota (Errno 122) or a full filesystem target (Errno 28). Those are
    infrastructure failures and must not use up the job's one automatic retry. All logs since the
    submission are checked, not only the newest: one failed eval shard cancels the merge even when the
    last shard to finish succeeded."""
    logs = sorted((Path(rdir) / "logs").glob("*.out"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return False
    t_sub = _since_last_submission(rdir)
    cand = [p for p in logs if p.stat().st_mtime >= t_sub - 1] if t_sub is not None else logs[-1:]
    for p in cand:
        try:
            with open(p, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 200_000))
                tail = f.read().decode(errors="replace")
        except OSError:
            continue
        if any(e in tail for e in INFRA_ERRORS):
            return True
    return False


def never_started(rdir) -> bool:
    """True if no stage log was written since the run's last submission: the job left the queue without
    running (cancelled, or killed because a dependency failed). Not the job's own failure."""
    subs = runs.read_submissions(rdir)
    if not subs:
        return False
    try:
        t_sub = _dt.datetime.fromisoformat(str(subs[-1]["at"])).timestamp()
    except (KeyError, ValueError):
        return False
    logs = list((Path(rdir) / "logs").glob("*.out"))
    return not any(p.stat().st_mtime >= t_sub - 1 for p in logs)


# ---------------------------------------------------------------- slurm
def squeue_names(user: str | None = None) -> list[str]:
    user = user or os.environ.get("USER") or getpass.getuser()
    out = subprocess.run(["squeue", "-u", user, "-h", "-o", "%j"], capture_output=True, text=True, check=True)
    return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]


def squeue_ids(user: str | None = None) -> set[str]:
    """Base slurm ids of this user's queued/running jobs (array tasks 123_4 / 123_[5-7] -> 123)."""
    user = user or os.environ.get("USER") or getpass.getuser()
    out = subprocess.run(["squeue", "-u", user, "-h", "-o", "%i"], capture_output=True, text=True, check=True)
    return {ln.strip().split("_")[0] for ln in out.stdout.splitlines() if ln.strip()}


def sbatch(script_path: Path) -> str:
    out = subprocess.run(["sbatch", "--parsable", str(script_path)], capture_output=True, text=True, check=True)
    return out.stdout.strip().split(";")[0]


# ---------------------------------------------------------------- planning
@dataclass
class Launcher:
    cfg: dict
    results_root: str
    repo_dir: str
    dry_run: bool = True
    max_queued: int = 20
    allow_stub: bool = False
    queued_names: list[str] = field(default_factory=list)
    live_ids: set[str] | None = None
    merge_only: bool = False              # quota guard: submit only runs whose only missing stage is merge
    eval_after: dict | None = None        # plan eval_after_base_ref: {setting: base ref job_id}      # squeue base ids; None = unknown (tests / dry-run): trust records
    out: list[str] = field(default_factory=list)
    submitted: dict[str, str] = field(default_factory=dict)  # job_id -> final slurm id (this invocation)
    _fake: int = 0

    def log(self, msg: str) -> None:
        self.out.append(msg)
        print(msg)

    def run_dir(self, job: JobSpec) -> Path:
        return runs.run_dir(self.results_root, job.setting, job.job_id, job.config_hash)

    def queued_jobs(self) -> set[str]:
        return {j for j in (parse_job_name(self.cfg, n) for n in self.queued_names) if j}

    def _submit(self, path: Path, text: str) -> str:
        if self.dry_run:
            self._fake += 1
            self.log(f"----- {path}\n{text}----- (dry-run: sbatch --parsable {path})")
            return f"DRY{self._fake}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return sbatch(path)

    def pending_stages(self, job: JobSpec) -> tuple[list[str], list[int]]:
        rdir = self.run_dir(job)
        stages, shards = [], []
        for s in job.stages:
            if s == "eval":
                shards = [i for i in range(job.eval_shards) if not runs.stage_done(rdir, f"eval.{i}", job.config_hash)]
                if shards:
                    stages.append(s)
            elif not runs.stage_done(rdir, s, job.config_hash):
                stages.append(s)
        return stages, shards

    def _live(self, sid: str | None) -> bool:
        return bool(sid) and (self.live_ids is None or str(sid).split("_")[0] in self.live_ids)

    def broken_chain(self, job: JobSpec) -> tuple[list[str], str] | None:
        """Job still queued, but the tail of its last submitted chain left the queue unfinished (e.g. a
        cancelled merge): (stages to resubmit, live slurm id they must wait for). None if the chain is intact."""
        if self.live_ids is None:
            return None
        subs = runs.read_submissions(self.run_dir(job))
        if not subs:
            return None
        ids = subs[-1].get("slurm_ids") or {}
        if self._live(subs[-1].get("final_id")):
            return None
        order = [s for s in job.stages if s in ids]
        live = [s for s in order if self._live(ids[s])]
        if not live:
            return None
        last = live[-1]
        pend, _ = self.pending_stages(job)
        tail = [s for s in job.stages[job.stages.index(last) + 1:] if s in pend]
        return (tail, ids[last]) if tail else None

    def submit_job(self, job: JobSpec, dep_ids: list[str], retry: bool, only_stages: list[str] | None = None,
                   eval_deps: list[str] | None = None) -> str:
        rdir = self.run_dir(job)
        stages, shards = self.pending_stages(job)
        if only_stages is not None:
            stages = [s for s in stages if s in only_stages]
        if not self.dry_run:
            runs.init_run_dir(rdir, job.resolved, job.config_hash)
        else:
            self.log(f"----- {rdir}/{runs.CONFIG_NAME}\n" + yaml.safe_dump(job.resolved, sort_keys=True))
        prev = list(dep_ids) + list(getattr(self, "after", []) or [])   # --after: gate on e.g. a smoke job
        ids = {}
        try:
            for s in stages:
                dep = prev + [d for d in (eval_deps or []) if d not in prev] if s == "eval" else prev
                text = render_sbatch(job, s, self.cfg, run_dir=str(rdir), repo_dir=self.repo_dir,
                                     dependency=dep, array=shards if s == "eval" else None,
                                     keep_samples=(job.job_id in set((self.eval_after or {}).values())
                                                   or job.resolved["job"]["kind"] == "analysis"))
                sid = self._submit(rdir / "slurm" / f"{s}.sbatch", text)
                ids[s] = sid
                prev = [sid]
        finally:   # record even a partial chain, so the next pass can repair it (broken_chain)
            final = prev[0] if (prev and ids) else ""
            if not self.dry_run and ids:
                if only_stages is not None:       # a repair keeps the still-live earlier stage ids
                    old = runs.read_submissions(rdir)
                    ids = {**((old[-1].get("slurm_ids") or {}) if old else {}), **ids}
                runs.append_submission(rdir, {"at": _dt.datetime.now().isoformat(timespec="seconds"),
                                              "slurm_ids": ids, "final_id": final, "retry": retry,
                                              "cluster": self.cfg["name"], "config_hash": job.config_hash})
        return final

    def dep_slurm_id(self, dep: JobSpec, queued: set[str]) -> str | None:
        """'' if dep complete, slurm id if queued (known), None if we must wait."""
        if runs.is_complete(self.run_dir(dep), dep.config_hash):
            return ""
        if dep.job_id in self.submitted:
            return self.submitted[dep.job_id]
        if dep.job_id in queued:
            subs = runs.read_submissions(self.run_dir(dep))
            if subs and self._live(subs[-1].get("final_id")):
                return subs[-1]["final_id"]
        return None                                      # unknown or stale id: wait for the next pass

    def eval_base_ref(self, job: JobSpec, by_id: dict) -> JobSpec | None:
        """Paired metrics (LPIPS / CLIP-I) need the base model's images: the eval stage of a T2I job waits
        for `{setting}.base.ref.s0` (plan `eval_after_base_ref`). Launcher-level, so not in the config hash."""
        ref_id = (self.eval_after or {}).get(job.setting)
        if not ref_id or "eval" not in job.stages or job.job_id.startswith(f"{job.setting}.base"):
            return None
        if job.resolved["job"]["kind"] == "attack" or ref_id not in by_id:
            return None
        return by_id[ref_id]

    def launch(self, jobs: list[JobSpec], all_jobs: list[JobSpec]) -> dict[str, list[str]]:
        by_id = {j.job_id: j for j in all_jobs}
        queued = self.queued_jobs()
        n_queued = len(queued)
        report: dict[str, list[str]] = {k: [] for k in ("submitted", "done", "queued", "blocked", "gated", "waiting",
                                                        "stub", "full")}
        if not self.dry_run and not self.cfg.get("account"):
            raise SystemExit(f"cluster {self.cfg['name']}: `account:` is empty in exp/clusters.yaml")
        refs = set((self.eval_after or {}).values())
        jobs = sorted(jobs, key=lambda j: j.job_id not in refs)     # base refs first: evals can wait on them
        for job in jobs:
            rdir = self.run_dir(job)
            state = runs.job_state(rdir, job.config_hash, job.job_id in queued)
            if state == "done":
                report["done"].append(job.job_id)
                continue
            if state == "running":
                bc = self.broken_chain(job)
                if bc and not self.dry_run:
                    tail, live_id = bc
                    ref = self.eval_base_ref(job, by_id)
                    rid = self.dep_slurm_id(ref, queued) if ref is not None and "eval" in tail else ""
                    self.log(f"[launch] repair {job.job_id}: resubmit {tail} after live {live_id}")
                    try:
                        self.submitted[job.job_id] = self.submit_job(job, [live_id], False, only_stages=tail,
                                                                     eval_deps=[rid] if rid else None)
                    except subprocess.CalledProcessError as e:
                        self.log(f"[launch] error repairing {job.job_id}: {(e.stderr or '').strip()}")
                        report.setdefault("error", []).append(job.job_id)
                report["queued"].append(job.job_id)
                continue
            if state == "blocked":
                report["blocked"].append(job.job_id)
                continue
            if job.gate:
                self.log(f"[launch] skip {job.job_id}: {job.gate}")
                report["gated"].append(job.job_id)
                continue
            if n_queued >= self.max_queued:
                report["full"].append(job.job_id)
                continue
            dep_ids, wait = [], False
            for d in job.depends_on:
                sid = self.dep_slurm_id(by_id[d], queued)
                if sid is None:
                    wait = True
                    break
                if sid:
                    dep_ids.append(sid)
            eval_deps = []
            ref = self.eval_base_ref(job, by_id)
            if ref is not None and not wait:
                rid = self.dep_slurm_id(ref, queued)
                if rid is None:
                    wait = True                    # base ref neither done nor queued yet: next pass
                elif rid:
                    eval_deps.append(rid)
            if wait:
                report["waiting"].append(job.job_id)
                continue
            if not self.dry_run and not self.allow_stub and any(STUB_MARKER in c for c in job.entrypoint.values()):
                report["stub"].append(job.job_id)
                continue
            if self.merge_only and self.pending_stages(job)[0] != ["merge"]:
                report.setdefault("held", []).append(job.job_id)
                continue
            retry = state == "failed"
            if retry and quota_failure(rdir):
                self.log(f"[launch] {job.job_id}: failed on storage (file quota / full filesystem); retry not counted")
                retry = False
            elif retry and never_started(rdir):
                self.log(f"[launch] {job.job_id}: last submission never started (cancelled / dependency "
                         f"failed); retry not counted")
                retry = False
            if retry:
                n = runs.read_retries(rdir)
                if n >= 1:
                    if not self.dry_run:
                        runs.mark_blocked(rdir, "failed twice (1 automatic retry used)")
                    self.log(f"[launch] BLOCKED {job.job_id} (second failure)")
                    report["blocked"].append(job.job_id)
                    continue
                if not self.dry_run:
                    runs.write_retries(rdir, n + 1)
                self.log(f"[launch] retry {n + 1}/1 for {job.job_id}")
            self.log(f"[launch] submit {job.job_id} ring={job.ring} {job.priority} cost={job.cost_gpu_h} hash={job.config_hash}")
            try:
                self.submitted[job.job_id] = self.submit_job(job, dep_ids, retry, eval_deps=eval_deps)
            except subprocess.CalledProcessError as e:      # one bad submission must not stop the pass
                self.log(f"[launch] error submitting {job.job_id}: {(e.stderr or '').strip()}")
                report.setdefault("error", []).append(job.job_id)
                continue
            report["submitted"].append(job.job_id)
            n_queued += 1
        return report


def unblock(jobs: list[JobSpec], results_root: str, globs: list[str]) -> list[str]:
    cleared = []
    for j in jobs:
        if any(fnmatch.fnmatchcase(j.job_id, g) for g in globs):
            rdir = runs.run_dir(results_root, j.setting, j.job_id, j.config_hash)
            for name in (runs.BLOCKED_NAME, runs.RETRIES_NAME):
                p = rdir / name
                if p.exists():
                    p.unlink()
                    cleared.append(j.job_id)
    return sorted(set(cleared))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster", required=True, choices=["athena", "helios"])
    ap.add_argument("--max-queued", type=int, default=20, help="max campaign jobs in the queue (default 20)")
    ap.add_argument("--ring", default="R7", help="launch rings <= this (e.g. R3 or '<=R3')")
    ap.add_argument("--dry-run", action="store_true", help="print scripts; no squeue/sbatch/filesystem writes")
    ap.add_argument("--table", action="append", help="only jobs feeding this table (+ their deps); repeatable")
    ap.add_argument("--only", action="append", help="job_id glob; repeatable")
    ap.add_argument("--exclude", action="append", default=[], help="job_id glob to leave out; repeatable")
    ap.add_argument("--merge-only", action="store_true",
                    help="submit only runs whose one missing stage is merge (watchdog quota guard)")
    ap.add_argument("--results-root", help="override clusters.yaml results_root")
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--clusters", default=str(DEFAULT_CLUSTERS))
    ap.add_argument("--unblock", action="append", metavar="GLOB", help="clear BLOCKED + retries for matching jobs, then exit")
    ap.add_argument("--allow-stub", action="store_true", help="submit jobs whose entrypoint is still exp.stub")
    ap.add_argument("--after", action="append", default=[], metavar="SLURM_ID",
                    help="first stage of every submitted job waits for afterok:<id> (e.g. a smoke-test job); repeatable")
    a = ap.parse_args(argv)

    cfg = load_cluster(a.cluster, a.clusters)
    if not cfg.get("account"):
        print(f"[launch] WARNING: {a.cluster}.account is empty in clusters.yaml (dry-run renders a TODO; real launch refuses)")
    results_root = resolve_results_root(cfg, a.results_root)
    repo_dir = os.path.expandvars(cfg["repo_dir"]) if cfg.get("repo_dir") else str(REPO_ROOT)
    all_jobs = expand(load_plan(a.plan))
    if a.unblock:
        print("\n".join(f"unblocked {j}" for j in unblock(all_jobs, results_root, a.unblock)) or "nothing to unblock")
        return 0
    if "$" in results_root and not a.dry_run:
        raise SystemExit(f"results_root not resolved: {results_root} (set $SCRATCH or pass --results-root)")
    if not a.dry_run:
        if shutil.which("sbatch") is None:
            raise SystemExit("sbatch not found: run launch.py on the cluster login node, or use --dry-run")
        core = subprocess.run([sys.executable, "-m", "pytest", "-q", CORE_TEST], cwd=REPO_ROOT)
        if core.returncode != 0:
            raise SystemExit("core sha256 check failed; refusing to launch")
    jobs = select(all_jobs, cluster=a.cluster, max_ring=a.ring, tables=a.table, only=a.only)
    if a.exclude:
        jobs = [j for j in jobs if not any(fnmatch.fnmatchcase(j.job_id, g) for g in a.exclude)]
    print(f"[launch] cluster={a.cluster} results_root={results_root} selected={len(jobs)} "
          f"max_queued={a.max_queued} dry_run={a.dry_run}")
    queued_names = [] if a.dry_run else squeue_names()
    L = Launcher(cfg=cfg, results_root=results_root, repo_dir=repo_dir, dry_run=a.dry_run,
                 max_queued=a.max_queued, allow_stub=a.allow_stub, queued_names=queued_names,
                 live_ids=None if a.dry_run else squeue_ids(),
                 eval_after=load_plan(a.plan).get("eval_after_base_ref") or {}, merge_only=a.merge_only)
    L.after = list(a.after)
    rep = L.launch(jobs, all_jobs)
    print("[launch] summary: " + ", ".join(f"{k}={len(v)}" for k, v in rep.items()))
    if rep["gated"]:
        print(f"[launch] {len(rep['gated'])} job(s) gated (awaiting DDPM grid selection: python exp/select_grid.py)")
    if rep["stub"]:
        print(f"[launch] {len(rep['stub'])} job(s) skipped: entrypoint still {STUB_MARKER} (wire plan.yaml or --allow-stub)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
