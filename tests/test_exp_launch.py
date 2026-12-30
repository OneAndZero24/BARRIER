import re
import shutil
import subprocess

import pytest

from exp import launch, runs
from exp.registry import expand, load_plan, select

from exp_helpers import write_run


@pytest.fixture(scope="module")
def all_jobs():
    return expand(load_plan())


@pytest.fixture(scope="module")
def by_id(all_jobs):
    return {j.job_id: j for j in all_jobs}


def _check_script(text: str, cfg: dict) -> None:
    assert text.startswith("#!/bin/bash -l\n" if cfg.get("login_shell") else "#!/bin/bash\n")
    assert f"#SBATCH --partition={cfg['partition']}" in text
    assert re.search(r"^#SBATCH --account=\S+$", text, re.M)
    assert "set -euo pipefail" in text
    assert "export WANDB_MODE=disabled" in text
    assert "nvidia-smi -L" in text
    assert "python -m pytest -q tests/test_core_untouched.py" in text
    # the core test must run before the stage command
    m = re.search(r"python -m (settings\.[\w.]+|exp\.stub)", text)
    assert m, "no stage command found"
    assert text.index("tests/test_core_untouched.py") < m.start()
    for var in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        assert f"export {var}=" in text
    assert 'HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"' in text
    # never print the token, never trace
    for line in text.splitlines():
        if re.search(r"\b(echo|printf|cat)\b", line):
            assert "TOKEN" not in line, line
    assert "set -x" not in text and "wandb login" not in text
    assert "plgphelm" not in text
    if shutil.which("bash"):
        subprocess.run(["bash", "-n"], input=text, text=True, check=True)


@pytest.mark.parametrize("cluster,job_id", [("athena", "sd.esdu.R.s2"), ("helios", "flux.eraseanything.B.s0")])
def test_render_both_clusters(cluster, job_id, by_id):
    cfg = launch.load_cluster(cluster)
    job = by_id[job_id]
    for stage in job.stages:
        text = launch.render_sbatch(job, stage, cfg, run_dir="/scratch/r/x", repo_dir="/repo",
                                    dependency=["111"] if stage != "train" else None)
        _check_script(text, cfg)
        assert f"#SBATCH --job-name=bx.{job_id}.{stage}" in text
    athena_or_helios = launch.render_sbatch(job, "eval", cfg, run_dir="/r", repo_dir="/repo", dependency=["7"])
    assert f"#SBATCH --array={launch.array_spec(list(range(job.eval_shards)))}" in athena_or_helios
    assert "#SBATCH --dependency=afterok:7" in athena_or_helios
    if cluster == "athena":
        assert "#SBATCH --account=plgunhype-gpu-a100" in athena_or_helios
        assert "--qos" not in athena_or_helios
        assert 'source "/repo/envs/activate_sd_athena.sh"' in athena_or_helios   # D31: per-setting scripts
    else:
        assert "ml ML-bundle/25.10" in athena_or_helios
        assert '$SCRATCH/envs/flux/bin/activate' in athena_or_helios  # exp/clusters.yaml helios.env.path (4d31cdd)


def test_helios_env_by_setting(all_jobs):
    """Helios: per-setting activation scripts (ddpm, sd), flux keeps the venv; login shell + --export=NONE."""
    cfg = launch.load_cluster("helios")
    first = {}
    for j in all_jobs:
        first.setdefault(j.setting, j)
    for setting in ("ddpm", "sd", "flux"):
        job = first[setting]
        text = launch.render_sbatch(job, job.stages[0], cfg, run_dir="/r", repo_dir="/repo")
        _check_script(text, cfg)
        assert text.startswith("#!/bin/bash -l\n") and "#SBATCH --export=NONE" in text
        env_lines = text[text.index("# ---- environment"):text.index("# ---- Hugging Face token")]
        if setting == "flux":
            assert '$SCRATCH/envs/flux/bin/activate' in env_lines and "activate_" not in env_lines
        else:
            assert f'source "/repo/envs/activate_{setting}_helios.sh"' in env_lines
            assert 'export BARRIER_ROOT="/repo"' in env_lines and "envs/flux" not in env_lines
            # the activation runs with nounset off, and before the stage command
            assert env_lines.index("set +u") < env_lines.index("activate_") < env_lines.rindex("set -u")
    assert launch.env_for(cfg, "cls")["path"].endswith("activate_ddpm_helios.sh")    # cls: torch + torchvision
    assert launch.env_for(cfg, "flux") == cfg["env"]
    athena = launch.load_cluster("athena")
    assert launch.env_for(athena, "ddpm")["path"].endswith("activate_ddpm_athena.sh")
    assert launch.render_sbatch(first["ddpm"], "train", athena, run_dir="/r", repo_dir="/repo").startswith("#!/bin/bash\n")


def test_time_capped_and_array_spec():
    assert launch.cap_time("72:00:00", "48:00:00") == "48:00:00"
    assert launch.cap_time("2-00:00:01", "48:00:00") == "48:00:00"
    assert launch.cap_time("06:00:00", "48:00:00") == "06:00:00"
    assert launch.array_spec([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"


def test_cli_dry_run_both_clusters(capsys):
    ddpm_cluster = load_plan()["settings"]["ddpm"]["cluster"]   # D25: helios until Athena frees up
    assert launch.main(["--cluster", ddpm_cluster, "--dry-run", "--only", "ddpm.repro.B.s0"]) == 0
    out = capsys.readouterr().out
    assert out.count("#!/bin/bash") == 3
    assert "#SBATCH --dependency=afterok:DRY1" in out and "#SBATCH --dependency=afterok:DRY2" in out
    assert launch.main(["--cluster", "helios", "--dry-run", "--ring", "R1"]) == 0
    out = capsys.readouterr().out
    assert "flux.eraseanything.R.s0" in out
    assert "#SBATCH --partition=plgrid-gpu-gh200" in out
    assert launch.main(["--cluster", "athena", "--dry-run", "--only", "sd.esdu.R.s2", "--only", "sd.base.ref.s0"]) == 0
    assert "#SBATCH --partition=plgrid-gpu-a100" in capsys.readouterr().out


def _launcher(tmp_path, cluster="athena", queued=(), max_queued=50):
    cfg = launch.load_cluster(cluster)
    cfg["account"] = cfg.get("account") or "acct"
    return launch.Launcher(cfg=cfg, results_root=str(tmp_path), repo_dir="/repo", dry_run=False,
                           max_queued=max_queued, allow_stub=True, queued_names=list(queued))


@pytest.fixture
def fake_sbatch(monkeypatch):
    calls = []

    def _sbatch(path):
        calls.append(path)
        return str(1000 + len(calls))

    monkeypatch.setattr(launch, "sbatch", _sbatch)
    return calls


def test_launch_queue_limit_and_skips(tmp_path, all_jobs, by_id, fake_sbatch):
    jobs = select(all_jobs, cluster=by_id["ddpm.rl.R.s0"].cluster, max_ring="R2")
    # ddpm.rl.R.s0 complete, ddpm.rl.B.s0 queued
    write_run(tmp_path, by_id["ddpm.rl.R.s0"], {"ua": 1.0})
    L = _launcher(tmp_path, queued=["bx.ddpm.rl.B.s0.eval", "someone-else"], max_queued=3)
    rep = L.launch(jobs, all_jobs)
    assert "ddpm.rl.R.s0" in rep["done"]
    assert "ddpm.rl.B.s0" in rep["queued"]
    assert len(rep["submitted"]) == 2  # 1 already queued + 2 = 3
    assert rep["submitted"] == [j.job_id for j in jobs if j.job_id not in ("ddpm.rl.R.s0", "ddpm.rl.B.s0")
                                and not j.gate and not j.depends_on][:2]   # seed-0 B rows wait on their grid run
    first = by_id[rep["submitted"][0]]
    rdir = runs.run_dir(tmp_path, first.setting, first.job_id, first.config_hash)
    assert (rdir / "config.resolved.yaml").exists()
    assert {p.name for p in (rdir / "slurm").iterdir()} == {"train.sbatch", "eval.sbatch", "merge.sbatch"}
    assert "#SBATCH --dependency=afterok:1001" in (rdir / "slurm" / "eval.sbatch").read_text()
    assert runs.read_submissions(rdir)[-1]["final_id"] == "1003"


def test_retry_once_then_blocked(tmp_path, by_id, fake_sbatch):
    job = by_id["ddpm.salun.B.grid-lambda-2.s0"]
    rdir = runs.run_dir(tmp_path, job.setting, job.job_id, job.config_hash)
    rep = _launcher(tmp_path).launch([job], [job])                 # first submission
    assert rep["submitted"] == [job.job_id] and runs.read_retries(rdir) == 0
    rep = _launcher(tmp_path, queued=[f"bx.{job.job_id}.train"]).launch([job], [job])
    assert rep["queued"] == [job.job_id]                            # still queued: no resubmission
    (rdir / "logs" / "train-1001.out").write_text("Traceback ...\nRuntimeError: boom\n")   # it ran and failed
    rep = _launcher(tmp_path).launch([job], [job])                 # left queue, not done -> retry
    assert rep["submitted"] == [job.job_id] and runs.read_retries(rdir) == 1
    (rdir / "logs" / "train-1004.out").write_text("Traceback ...\nRuntimeError: boom\n")
    rep = _launcher(tmp_path).launch([job], [job])                 # failed again -> blocked
    assert rep["blocked"] == [job.job_id] and runs.is_blocked(rdir)
    rep = _launcher(tmp_path).launch([job], [job])
    assert rep["blocked"] == [job.job_id] and rep["submitted"] == []
    assert launch.unblock([job], str(tmp_path), ["ddpm.salun.*"]) == [job.job_id]
    assert not runs.is_blocked(rdir) and runs.read_retries(rdir) == 0


def test_never_started_job_is_resubmitted_without_retry(tmp_path, by_id, fake_sbatch):
    job = by_id["ddpm.salun.B.grid-lambda-2.s0"]
    rdir = runs.run_dir(tmp_path, job.setting, job.job_id, job.config_hash)
    _launcher(tmp_path).launch([job], [job])
    for _ in range(3):   # cancelled before running (e.g. dependency failed), three times: never blocked
        rep = _launcher(tmp_path).launch([job], [job])
        assert rep["submitted"] == [job.job_id] and runs.read_retries(rdir) == 0 and not runs.is_blocked(rdir)


def test_partial_stages_and_dependencies(tmp_path, by_id, fake_sbatch):
    main, attack = by_id["sd.esdu.R.s0"], by_id["sd.esdu.R.s0.attack"]
    jobs = [main, attack]
    rdir = runs.run_dir(tmp_path, main.setting, main.job_id, main.config_hash)
    runs.init_run_dir(rdir, main.resolved, main.config_hash)
    runs.mark_stage(rdir, "train", main.config_hash)
    for i in (0, 1, 2):
        runs.mark_stage(rdir, f"eval.{i}", main.config_hash)
    L = _launcher(tmp_path)
    rep = L.launch(jobs, jobs)
    assert rep["submitted"] == [main.job_id, attack.job_id]
    subs = runs.read_submissions(rdir)[-1]["slurm_ids"]
    assert set(subs) == {"eval", "merge"}                          # train already done
    assert "#SBATCH --array=3-7" in (rdir / "slurm" / "eval.sbatch").read_text()
    ardir = runs.run_dir(tmp_path, attack.setting, attack.job_id, attack.config_hash)
    assert f"--dependency=afterok:{subs['merge']}" in (ardir / "slurm" / "eval.sbatch").read_text()


def test_dependency_waits_when_missing(tmp_path, by_id, fake_sbatch):
    main, attack = by_id["sd.esdu.R.s1"], by_id["sd.esdu.R.s1.attack"]
    rep = _launcher(tmp_path).launch([attack], [main, attack])
    assert rep["waiting"] == [attack.job_id] and not fake_sbatch


def test_stub_entrypoints_not_submitted(tmp_path, by_id, fake_sbatch):
    import dataclasses
    base = by_id["sd.esdu.R.s1"]   # every plan job is wired now: build a synthetic stub job from a real one
    stub = {k: v.replace("python -m settings.sd.train", "python -m exp.stub train")
                 .replace("python -m settings.sd.eval", "python -m exp.stub eval") for k, v in base.entrypoint.items()}
    job = dataclasses.replace(base, entrypoint=stub)
    assert all("exp.stub" in v for v in job.entrypoint.values())
    L = _launcher(tmp_path)
    L.allow_stub = False
    rep = L.launch([job], [job])
    assert rep["stub"] == [job.job_id] and not fake_sbatch


def test_main_rows_gated_until_grid_selection(tmp_path, by_id, fake_sbatch):
    job = by_id["ddpm.rl.R.s1"]
    assert job.gate and "select_grid" in job.gate
    rep = _launcher(tmp_path).launch([job], [job])
    assert rep["gated"] == [job.job_id] and not fake_sbatch


def test_after_gates_first_stage(tmp_path, by_id, fake_sbatch):
    job = by_id["flux.eraseanything.R.s0"]
    L = _launcher(tmp_path)
    L.after = ["123456"]
    L.launch([job], [job])
    texts = [p.read_text() for p in sorted(tmp_path.rglob("*.sbatch"))]
    assert any("--dependency=afterok:123456" in t for t in texts)


def test_mem_by_setting(by_id):
    cfg = launch.load_cluster("helios")
    text = launch.render_sbatch(by_id["flux.eraseanything.B.s0"], "train", cfg, run_dir="/r", repo_dir="/repo")
    assert f"#SBATCH --mem={cfg['mem_by_setting']['flux']}" in text
    cls = launch.render_sbatch(by_id["cls.rl.B.s0"], "train", cfg, run_dir="/r", repo_dir="/repo")
    assert f"#SBATCH --mem={cfg['mem']}\n" in cls and "cls" not in cfg["mem_by_setting"]


def test_nice_by_ring(by_id):
    cfg = launch.load_cluster("helios")
    base = int(cfg.get("nice_base") or 0)       # D40: watchdog yield_to sets BARRIER_NICE_BASE at run time
    r1 = launch.render_sbatch(by_id["flux.eraseanything.B.s0"], "train", cfg, run_dir="/r", repo_dir="/repo")
    assert (f"#SBATCH --nice={base}" in r1) if base else ("--nice" not in r1)
    later = next(j for j in by_id.values() if j.ring == "R4" and j.cluster == "helios")
    assert f"#SBATCH --nice={base + 3 * cfg['nice_per_ring']}" in launch.render_sbatch(
        later, later.stages[0], cfg, run_dir="/r", repo_dir="/repo")
    athena = launch.load_cluster("athena")       # no base on Athena: per-ring nice only
    s2 = by_id["sd.esdu.R.s2"]
    assert f"#SBATCH --nice={(int(s2.ring.lstrip('R')) - 1) * athena['nice_per_ring']}\n" in launch.render_sbatch(
        s2, "train", athena, run_dir="/r", repo_dir="/repo")


def test_stale_dependency_waits_and_broken_chain_repaired(tmp_path, by_id, fake_sbatch):
    main, attack = by_id["sd.esdu.R.s0"], by_id["sd.esdu.R.s0.attack"]
    rdir = runs.run_dir(tmp_path, main.setting, main.job_id, main.config_hash)
    runs.init_run_dir(rdir, main.resolved, main.config_hash)
    runs.append_submission(rdir, {"slurm_ids": {"train": "500", "eval": "501", "merge": "502"}, "final_id": "502"})
    # train 500 still running, eval/merge were cancelled (not live)
    L = _launcher(tmp_path, queued=[f"bx.{main.job_id}.train"])
    L.live_ids = {"500"}
    rep = L.launch([main, attack], [main, attack])
    assert main.job_id in rep["queued"]
    ardir = runs.run_dir(tmp_path, attack.setting, attack.job_id, attack.config_hash)
    assert rep["submitted"] == [attack.job_id]               # depends on the repaired merge, never on stale 502
    assert "--dependency=afterok:1002" in (ardir / "slurm" / "eval.sbatch").read_text()
    last = runs.read_submissions(rdir)[-1]
    assert last["slurm_ids"]["train"] == "500" and last["final_id"] == "1002"   # eval 1001 -> merge 1002 resubmitted
    assert "#SBATCH --dependency=afterok:500" in (rdir / "slurm" / "eval.sbatch").read_text()
    assert runs.read_retries(rdir) == 0                                     # a repair is not a retry


def test_stale_dependency_waits(tmp_path, by_id, fake_sbatch):
    main, attack = by_id["sd.salun.B.s0"], by_id["sd.salun.B.s0.attack"]
    rdir = runs.run_dir(tmp_path, main.setting, main.job_id, main.config_hash)
    runs.init_run_dir(rdir, main.resolved, main.config_hash)
    runs.append_submission(rdir, {"slurm_ids": {"train": "600", "eval": "601", "merge": "602"}, "final_id": "602"})
    L = _launcher(tmp_path, queued=[f"bx.{main.job_id}.train"])
    L.live_ids = set()                                       # name still listed, ids gone (race): wait
    rep = L.launch([attack], [main, attack])
    assert rep["waiting"] == [attack.job_id] and not fake_sbatch


def test_sbatch_error_does_not_stop_the_pass(tmp_path, by_id, monkeypatch):
    calls = []

    def _sbatch(path):
        calls.append(path)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, ["sbatch"], stderr="Job dependency problem")
        return str(2000 + len(calls))

    monkeypatch.setattr(launch, "sbatch", _sbatch)
    a, b = by_id["sd.esdu.R.s1"], by_id["sd.salun.R.s1"]
    rep = _launcher(tmp_path).launch([a, b], [a, b])
    assert rep["error"] == [a.job_id] and rep["submitted"] == [b.job_id]


def test_eval_waits_for_base_ref(tmp_path, by_id, fake_sbatch):
    main, ref = by_id["sd.esdu.R.s1"], by_id["sd.base.ref.s0"]
    L = _launcher(tmp_path)
    L.eval_after = load_plan()["eval_after_base_ref"]
    rep = L.launch([main], [main, ref])
    assert rep["waiting"] == [main.job_id] and not fake_sbatch          # base ref unknown: wait
    rep = L.launch([ref, main], [main, ref])
    assert rep["submitted"] == [ref.job_id, main.job_id]
    rdir = runs.run_dir(tmp_path, main.setting, main.job_id, main.config_hash)
    ref_final = runs.read_submissions(runs.run_dir(tmp_path, ref.setting, ref.job_id, ref.config_hash))[-1]["final_id"]
    train_id = runs.read_submissions(rdir)[-1]["slurm_ids"]["train"]
    assert "--dependency" not in (rdir / "slurm" / "train.sbatch").read_text()     # training does not wait
    assert f"#SBATCH --dependency=afterok:{train_id}:{ref_final}" in (rdir / "slurm" / "eval.sbatch").read_text()
    att = by_id["sd.esdu.R.s1.attack"]
    assert L.eval_base_ref(att, by_id) is None and L.eval_base_ref(ref, by_id) is None


def test_base_ref_also_on_athena(all_jobs):
    from exp.registry import select
    ath = {j.job_id for j in select(all_jobs, cluster="athena")}
    assert "sd.base.ref.s0" in ath and "sd.esdu.R.s2" in ath and "sd.esdu.R.s1" not in ath and "sd.esdu.B.s2" not in ath   # D45
    assert "sd.base.ref.s0" in {j.job_id for j in select(all_jobs, cluster="helios")}


def test_merge_cleans_up_after_itself_and_runs_first():
    from exp import launch
    from exp.registry import expand, load_plan
    cfg = launch.load_cluster("helios")
    by_id = {j.job_id: j for j in expand(load_plan())}
    later = by_id["sd.esdu.R.s1"]
    merge = launch.render_sbatch(later, "merge", cfg, run_dir="/r", repo_dir="/repo")
    assert "python -m exp.cleanup --run-dir \"$RUN_DIR\" --samples" in merge
    assert merge.index("exp.runs finalize") < merge.index("exp.cleanup")
    base = int(cfg.get("nice_base") or 0)
    assert (f"#SBATCH --nice={base}" in merge) if base else ("--nice" not in merge)
    ev = launch.render_sbatch(later, "eval", cfg, run_dir="/r", repo_dir="/repo")
    assert f"#SBATCH --nice={base + (int(later.ring.lstrip('R')) - 1) * cfg['nice_per_ring']}" in ev
    ref = launch.render_sbatch(by_id["sd.base.ref.s0"], "merge", cfg, run_dir="/r", repo_dir="/repo",
                               keep_samples=True)
    assert "exp.cleanup" not in ref


def test_quota_failure_detection(tmp_path):
    from exp.launch import quota_failure
    (tmp_path / "logs").mkdir()
    assert not quota_failure(tmp_path)
    (tmp_path / "logs" / "merge-1.out").write_text("Traceback\nOSError: [Errno 122] Disk quota exceeded: x\n")
    assert quota_failure(tmp_path)
    import os, time
    (tmp_path / "logs" / "merge-2.out").write_text("RuntimeError: real bug\n")
    t = time.time() + 5
    os.utime(tmp_path / "logs" / "merge-2.out", (t, t))
    assert not quota_failure(tmp_path)


def test_fid_sample_dirs_match_link_folder_order():
    """Reading the per-class dirs in fid_sample_dirs order == reading the old flat link folder."""
    from types import SimpleNamespace
    from settings.ddpm.run import fid_sample_dirs
    o = SimpleNamespace(run_dir="/r", cond_scale=2.0)
    for retained in ([1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 2, 10, 11, 1]):
        files = {c: ["0.png", "1.png", "10.png", "2.png"] for c in retained}
        links = sorted(f"c{c}_{f}" for c in retained for f in files[c])
        dirs = fid_sample_dirs(o, retained)
        order = [f"c{d.split('/')[-2]}_{f}" for d in dirs for f in sorted(files[int(d.split('/')[-2])])]
        assert order == links


def test_never_started(tmp_path):
    import json, os, time
    from exp.launch import never_started
    (tmp_path / "logs").mkdir()
    assert not never_started(tmp_path)                    # no submission recorded
    (tmp_path / "logs" / "merge-1.out").write_text("old run\n")
    old = time.time() - 3600
    os.utime(tmp_path / "logs" / "merge-1.out", (old, old))
    import datetime as dt
    at = dt.datetime.fromtimestamp(time.time() - 60).isoformat()
    (tmp_path / "submissions.jsonl").write_text(json.dumps({"at": at, "slurm_ids": {"merge": "9"}}) + "\n")
    assert never_started(tmp_path)                        # only a log from before the submission
    (tmp_path / "logs" / "merge-9.out").write_text("ran\n")
    assert not never_started(tmp_path)


def test_quota_failure_any_log_since_submission(tmp_path):
    import json, os, time, datetime as dt
    from exp.launch import quota_failure
    (tmp_path / "logs").mkdir()
    at = dt.datetime.fromtimestamp(time.time() - 600).isoformat()
    (tmp_path / "submissions.jsonl").write_text(json.dumps({"at": at, "slurm_ids": {"eval": "5"}}) + "\n")
    (tmp_path / "logs" / "eval-5_0.out").write_text("OSError: [Errno 28] No space left on device\n")
    (tmp_path / "logs" / "eval-5_7.out").write_text("[barrier] eval.7 ok\n")   # newest, fine
    t = time.time()
    os.utime(tmp_path / "logs" / "eval-5_7.out", (t, t))
    assert quota_failure(tmp_path)
    old = time.time() - 7200          # a storage error from BEFORE the submission does not count
    os.utime(tmp_path / "logs" / "eval-5_0.out", (old, old))
    assert not quota_failure(tmp_path)


def test_nice_base_env_override(by_id, monkeypatch):
    cfg = launch.load_cluster("helios")
    job = by_id["flux.eraseanything.B.s0"]          # R1
    monkeypatch.setenv("BARRIER_NICE_BASE", "3000")
    assert "#SBATCH --nice=3000\n" in launch.render_sbatch(job, "train", cfg, run_dir="/r", repo_dir="/repo")
    monkeypatch.setenv("BARRIER_NICE_BASE", "0")
    assert "--nice" not in launch.render_sbatch(job, "train", cfg, run_dir="/r", repo_dir="/repo")
