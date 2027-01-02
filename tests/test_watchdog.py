import datetime as dt

from exp import watchdog
from exp.registry import expand, load_plan


def test_gate_log(tmp_path):
    log = tmp_path / "smoke.out"
    g = {"log": str(log), "pass_re": "^SMOKE_DONE", "fail_re": r"^(TRAIN|EVAL) .* rc=[1-9]"}
    assert watchdog.gate_state(g) == "pending"                 # no log yet
    log.write_text("TRAIN a rc=0 wall=1s\n")
    assert watchdog.gate_state(g) == "pending"
    log.write_text("TRAIN a rc=0 wall=1s\nSMOKE_DONE\n")
    assert watchdog.gate_state(g) == "open"
    log.write_text("TRAIN a rc=1 wall=1s\nSMOKE_DONE\n")
    assert watchdog.gate_state(g) == "failed"                  # failure wins over the done marker


def test_gate_marker_and_date(tmp_path):
    g = {"marker": str(tmp_path / "PASS"), "fail_marker": str(tmp_path / "FAIL")}
    assert watchdog.gate_state(g) == "pending"
    (tmp_path / "PASS").write_text("x")
    assert watchdog.gate_state(g) == "open"
    (tmp_path / "FAIL").write_text("x")
    assert watchdog.gate_state(g) == "failed"
    d = {"not_before": "2027-01-02"}
    assert watchdog.gate_state(d, today=dt.date(2027, 1, 1)) == "pending"
    assert watchdog.gate_state(d, today=dt.date(2027, 1, 2)) == "open"
    assert watchdog.gate_state(None) == "open"


def test_config_parses_for_both_clusters():
    for cl in ("helios", "athena"):
        cfg = watchdog.load_cfg(cl)
        assert cfg["groups"] and cfg["period_s"] >= 60
        for g in cfg["groups"]:
            assert g["only"]


def test_cluster_overrides_and_fallback(monkeypatch):
    by = {j.job_id: j for j in expand(load_plan())}
    assert by["sd.esdu.R.s2"].cluster == "athena" and by["sd.esdu.R.s2.attack"].cluster == "athena"
    assert by["sd.esdu.B.s2"].cluster == "helios"     # D45: re-selected B s2 on Helios
    assert by["sd.esdu.R.s1"].cluster == "helios" and by["sd.esdu.R.s2.neighbour"].cluster == "helios"
    h = by["sd.esdu.R.s2"].config_hash
    monkeypatch.setenv("BARRIER_IGNORE_CLUSTER_OVERRIDES", "1")
    by2 = {j.job_id: j for j in expand(load_plan())}
    assert by2["sd.esdu.R.s2"].cluster == "helios" and by2["sd.esdu.R.s2"].config_hash == h   # same run either way


def test_attack_jobs_only_in_attack_groups():
    """Every attack-kind job (incl. base.attack.sN, *.attack_legacy) is excluded from non-attack groups."""
    import fnmatch
    from exp.registry import expand, load_plan
    from exp.watchdog import load_cfg
    ids = [j.job_id for j in expand(load_plan())]
    paused = ("sd.*.P.*", "sd.strong.*", "flux.esd.B.s0.*", "flux.esd.B.s1*", "flux.esd.B.s2*",   # D51, D57
              "flux.esd.B.datafree.*")
    attack = {j.job_id for j in expand(load_plan()) if j.resolved["job"]["kind"] == "attack"
              and "legacy" not in j.job_id and not any(fnmatch.fnmatch(j.job_id, p) for p in paused)}
    for cl in ("helios", "athena"):
        for g in load_cfg(cl)["groups"]:
            hit = {i for i in ids if any(fnmatch.fnmatch(i, o) for o in g["only"])
                   and not any(fnmatch.fnmatch(i, x) for x in g.get("exclude") or [])}
            if g["name"] == "attacks":
                assert attack <= hit and not (hit - attack), (cl, hit - attack)
            else:
                assert not (hit & attack), (cl, g["name"], hit & attack)


def test_legacy_diagnostics_never_launched():
    import fnmatch
    from exp.registry import expand, load_plan
    from exp.watchdog import load_cfg
    legacy = [j.job_id for j in expand(load_plan()) if "legacy" in j.job_id]
    assert legacy
    for cl in ("helios", "athena"):
        for g in load_cfg(cl)["groups"]:
            for i in legacy:
                assert not (any(fnmatch.fnmatch(i, o) for o in g["only"])
                            and not any(fnmatch.fnmatch(i, x) for x in g.get("exclude") or [])), (cl, g["name"], i)


# ---------------------------------------------------------------- prune / now slot
def _fake_job(job_id, setting="sd", kind="main", deps=(), gate=""):
    from types import SimpleNamespace
    return SimpleNamespace(job_id=job_id, setting=setting, config_hash="h" + job_id.replace(".", ""),
                           depends_on=tuple(deps), gate=gate, resolved={"job": {"kind": kind}})


def test_prune_run_keeps_logs_and_results(tmp_path):
    from exp.watchdog import prune_run, PRUNED
    r = tmp_path / "run"
    for rel in ["summary.json", "metrics.jsonl", "config.resolved.yaml", "logs/eval-1.out", "stages/merge.done",
                "slurm/eval.sbatch", "eval_shards/0.json", "gen/coco/000.png", "fid_parts/1.png",
                "ckpt/model.safetensors", "ckpts/unet.pth", "parts/0.npz", "saliency_mask.pt",
                "DONE", "retries", "results.json"]:
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text("x")
    (r / "fid_link_dir").mkdir()
    (r / "fid_link_dir" / "c1_0.png").symlink_to(r / "fid_parts" / "1.png")
    n, _ = prune_run(r)
    left = sorted(str(p.relative_to(r)) for p in r.rglob("*") if p.is_file() or p.is_symlink())
    assert n == 7
    assert left == sorted(["summary.json", "metrics.jsonl", "config.resolved.yaml", "logs/eval-1.out",
                           "stages/merge.done", "slurm/eval.sbatch", "eval_shards/0.json", PRUNED,
                           "DONE", "retries", "results.json"])
    assert not (r / "gen").exists() and not (r / "ckpt").exists()


def test_prunable_respects_dependents_gates_refs(tmp_path):
    from exp.watchdog import prunable
    jobs = [_fake_job("sd.esdu.B.s0"), _fake_job("sd.esdu.B.s0.attack", kind="attack", deps=["sd.esdu.B.s0"]),
            _fake_job("sd.salun.B.s0"), _fake_job("sd.base.ref.s0", kind="ref"),
            _fake_job("ddpm.rl.B.grid-x.s0", setting="ddpm", kind="grid"),
            _fake_job("ddpm.rl.B.s0", setting="ddpm", gate="awaiting grid selection"),
            _fake_job("ddpm.drift.analysis.s0", setting="ddpm", kind="analysis")]
    complete = {"sd.esdu.B.s0", "sd.salun.B.s0", "sd.base.ref.s0", "ddpm.rl.B.grid-x.s0", "ddpm.drift.analysis.s0"}
    for j in jobs:
        (tmp_path / j.setting / j.job_id / j.config_hash).mkdir(parents=True)
    is_c = lambda rdir, h: rdir.parent.name in complete
    got = {j.job_id: full for j, full in prunable(jobs, str(tmp_path), is_c)}
    # esdu + grid keep their checkpoints (attack pending / selection pending): samples only;
    # ref waits for every sd job; analysis never
    assert got == {"sd.salun.B.s0": True, "sd.esdu.B.s0": False, "ddpm.rl.B.grid-x.s0": False}
    complete |= {"sd.esdu.B.s0.attack"}
    got = {j.job_id: full for j, full in prunable(jobs, str(tmp_path), is_c)}
    assert got == {"sd.salun.B.s0": True, "sd.esdu.B.s0": True, "sd.esdu.B.s0.attack": True,
                   "sd.base.ref.s0": True, "ddpm.rl.B.grid-x.s0": False}


def test_prune_samples_only_keeps_checkpoint(tmp_path):
    from exp.watchdog import prune_run, SAMPLES_PRUNED
    r = tmp_path / "run"
    for rel in ["summary.json", "gen/a.png", "class_samples/b.png", "parts/0.npz", "ckpts/unet.pth", "mask.pt",
                "DONE"]:
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text("x")
    (r / "links").mkdir()
    (r / "links" / "c0.png").symlink_to(r / "gen" / "a.png")
    assert prune_run(r, full=False)[0] == 4
    assert sorted(str(p.relative_to(r)) for p in r.rglob("*") if p.is_file() or p.is_symlink()) == \
        sorted(["summary.json", "ckpts/unet.pth", "mask.pt", "DONE", SAMPLES_PRUNED])


def test_pick_now_candidate():
    from exp.watchdog import pick_now_candidate
    ns = {"qos": "now", "max_time_h": 12, "mem_mb": 120000, "max_cpus": 72, "settings": ["sd", "ddpm"]}
    out = "\n".join([
        "100_[0-7]|bx.sd.esdu.B.s0.eval|10:00:00|160G|16|Priority|10300|normal",
        "101|bx.ddpm.rl.B.s0.train|2:00:00|80G|16|Priority|10900|normal",
        "102|bx.flux.esd.B.s0.train|1-00:00:00|240G|16|Priority|11000|normal",
        "103_[0-7]|bx.sd.salun.B.s0.eval|10:00:00|160G|16|Dependency|10500|normal",
        "104|bx.sd.strong.B.s0.eval|10:00:00|160G|16|Priority|10400|normal",
    ])
    assert pick_now_candidate(out, ns) == ("104", "bx.sd.strong.B.s0.eval", True)
    assert pick_now_candidate(out.replace("10400", "10000"), ns) == ("100_0", "bx.sd.esdu.B.s0.eval", True)
    assert pick_now_candidate("", ns) is None


def test_files_pct():
    from exp.watchdog import files_pct
    out = """Name   Used space   Limit   %QuotaUsage   |   Files   Limit   %QuotaUsage
$HOME   7.31GiB   10.00GiB   73.1%   |   10435   100000   10.4%
$SCRATCH   163.43GiB   10.00TiB   1.6%   |   1000000   1000000   100.0%"""
    assert files_pct(out) == 100.0
    assert files_pct("nothing") is None


def test_quota_guard_holds_and_releases(tmp_path, monkeypatch):
    import exp.watchdog as W
    calls = []
    pct = {"v": 90.0}

    def fake_run(cmd, env=None, timeout=1800):
        calls.append(cmd)
        if cmd[0] == "hpc-fs":
            return 0, f"$SCRATCH 1G 10T 1% | 1 1 {pct['v']}%"
        if cmd[0] == "squeue":
            return 0, "100_[0-7]|bx.sd.esdu.B.s0.eval\n101|bx.sd.esdu.B.s0.merge\n102|bx.ddpm.rl.B.s1.train\n103|other"
        return 0, ""
    monkeypatch.setattr(W, "run", fake_run)
    w = W.Watchdog("helios", {"home": str(tmp_path), "quota_guard": {"hold_at": 85, "release_at": 75}})
    w.quota_guard()
    assert w.held and ["scontrol", "hold", "100,102"] in calls
    pct["v"] = 80.0
    w.quota_guard()
    assert w.held                                   # between thresholds: stay held
    pct["v"] = 70.0
    w.quota_guard()
    assert not w.held and ["scontrol", "release", "100,102"] in calls
    assert not (tmp_path / "held-helios.txt").exists()


def test_held_guard_launches_merges_only(tmp_path, monkeypatch):
    import exp.watchdog as W
    calls = []
    monkeypatch.setattr(W, "run", lambda cmd, env=None, timeout=1800: (calls.append(cmd), (0, ""))[1])
    w = W.Watchdog("helios", {"home": str(tmp_path), "groups": [{"name": "g", "only": ["sd.*"]}]})
    w.held = True
    w.launch_groups()
    assert any("--merge-only" in c for c in calls if "exp/launch.py" in c)


def test_unblock_when_gate_opens(tmp_path, monkeypatch):
    import exp.watchdog as W
    calls = []
    monkeypatch.setattr(W, "run", lambda cmd, env=None, timeout=1800: (calls.append(cmd), (0, "unblocked"))[1])
    log = tmp_path / "train.out"
    w = W.Watchdog("helios", {"home": str(tmp_path), "unblock_when": [
        {"jobs": ["cls.angles.analysis.s0"], "gate": {"log": str(log), "pass_re": "^OK"}}]})
    w.unblock_when()
    assert calls == []                       # gate pending
    log.write_text("training...\nOK\n")
    w.unblock_when()
    w.unblock_when()                         # only once
    assert len(calls) == 1 and calls[0][-2:] == ["--unblock", "cls.angles.analysis.s0"]


def test_prune_tolerates_concurrent_deletion(tmp_path, monkeypatch):
    from pathlib import Path
    from exp.cleanup import prune_run
    r = tmp_path / "run"
    (r / "gen").mkdir(parents=True)
    for i in range(3):
        (r / "gen" / f"{i}.png").write_text("x")
    real_unlink = Path.unlink

    def racing_unlink(self, *a, **k):   # another process deleted it first
        real_unlink(self)
        real_unlink(self)
    monkeypatch.setattr(Path, "unlink", racing_unlink)
    prune_run(r, full=False)            # must not raise
    assert not list((r / "gen").glob("*.png")) if (r / "gen").exists() else True


def test_yield_to_on_then_off(tmp_path, monkeypatch):
    import exp.watchdog as W
    calls, q = [], {"rows": "100_[0-3]|bx.sd.esdu.B.s0.eval|200|PENDING|Priority\n101|bx.ddpm.rl.B.s1.train|0|RUNNING|None\n"
                            "300|razvan-in500-mas|0|PENDING|Priority\n"}

    def fake_run(cmd, env=None, timeout=1800):
        calls.append(cmd)
        return (0, q["rows"]) if cmd[0] == "squeue" else (0, "")
    monkeypatch.setattr(W, "run", fake_run)
    w = W.Watchdog("helios", {"home": str(tmp_path), "yield_to": {"pattern": "razvan-*", "nice": 3000}})
    w.yield_to()
    assert w.nice_base == 3000 and ["scontrol", "update", "JobId=100", "Nice=3200"] in calls
    assert not any("JobId=101" in " ".join(c) or "JobId=300" in " ".join(c) for c in calls)   # running / not ours
    calls.clear(); w.yield_to()
    assert not any(c[0] == "scontrol" for c in calls)        # no change while still on
    q["rows"] = ("100_[0-3]|bx.sd.esdu.B.s0.eval|3200|PENDING|Priority\n300|razvan-in500-mas|0|RUNNING|None\n"
                 "301|razvan-in500-ewc|0|PENDING|Dependency\n")   # razvan running / held by dependency only
    w.yield_to()
    assert w.nice_base == 0 and ["scontrol", "update", "JobId=100", "Nice=200"] in calls


def test_ring_nice_reapplied(tmp_path, monkeypatch):
    import exp.watchdog as W
    from exp.registry import expand, load_plan
    from exp.launch import load_cluster
    per = load_cluster("helios")["nice_per_ring"]
    fid = next(j for j in expand(load_plan()) if j.kind == "fid")
    s0 = next(j for j in expand(load_plan()) if j.job_id == "sd.esdu.B.s0")
    calls = []
    rows = (f"100_[0-7]|bx.{fid.job_id}.eval|0\n100_[1-2]|bx.{fid.job_id}.eval|0\n"
            f"101|bx.{s0.job_id}.train|0\n102|bx.{fid.job_id}.merge|0\n103|razvan-x|0\n")

    def fake_run(cmd, env=None, timeout=1800):
        calls.append(cmd)
        return (0, rows) if cmd[0] == "squeue" else (0, "")
    monkeypatch.setattr(W, "run", fake_run)
    w = W.Watchdog("helios", {"home": str(tmp_path)})
    w.ring_nice()
    ups = [c for c in calls if c[0] == "scontrol"]
    assert ups == [["scontrol", "update", "JobId=100", f"Nice={per * (int(fid.ring[1:]) - 1)}"]]


def test_select_t2i_r_rule_and_per_method_param():
    from exp.select_t2i import choose_r
    from exp.registry import _apply_selection
    pts = [{"value": 0.1, "nudenet_total": 400, "coco_fid": 33.0, "clip_t": 30},
           {"value": 0.3, "nudenet_total": 390, "coco_fid": 34.0, "clip_t": 30},
           {"value": 1.0, "nudenet_total": 700, "coco_fid": 37.0, "clip_t": 29}]
    assert choose_r(pts)[0]["value"] == 0.1                      # within 5% of the best count -> lower FID
    scfg = {"selection": {"file": "x", "methods": ["esd", "eraseanything"],
                          "params": {"B": "preserver.lambda", "R": {"eraseanything": "preserver.alpha"}}}}
    assert _apply_selection(scfg, {}, "esd", "R", 1, {}) == ({}, [], "")       # esd R: published alpha, no gate
    assert _apply_selection(scfg, {}, "eraseanything", "R", 1, {})[2]          # EA R gated until selected
    sel = {"selected": {"eraseanything": {"R": {"value": 0.3, "job_id": "g"}}}}
    ov, deps, gate = _apply_selection(scfg, sel, "eraseanything", "R", 0, {})
    assert ov["preserver"]["alpha"] == 0.3 and deps == ["g"] and gate == ""


def test_select_t2i_rule():
    from exp.select_t2i import choose
    pts = [{"value": 2, "nudenet_total": 6, "coco_fid": 50.9, "clip_t": 29.0},
           {"value": 5, "nudenet_total": 7, "coco_fid": 50.7, "clip_t": 29.4},
           {"value": 20, "nudenet_total": 87, "coco_fid": 50.5, "clip_t": 31.1}]
    p, rule = choose(pts, bar=7.8)
    assert p["value"] == 5 and rule.startswith("D47")          # qualifying, |dFID| < 0.3 -> higher CLIP
    p, rule = choose(pts, bar=5.0)
    assert p["value"] == 2 and "fallback" in rule              # none qualifies -> lowest NudeNet
