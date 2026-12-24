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
    assert by["sd.esdu.B.s2"].cluster == "athena" and by["sd.esdu.B.s2.attack"].cluster == "athena"
    assert by["sd.esdu.B.s1"].cluster == "helios" and by["sd.esdu.B.s2.neighbour"].cluster == "helios"
    h = by["sd.esdu.B.s2"].config_hash
    monkeypatch.setenv("BARRIER_IGNORE_CLUSTER_OVERRIDES", "1")
    by2 = {j.job_id: j for j in expand(load_plan())}
    assert by2["sd.esdu.B.s2"].cluster == "helios" and by2["sd.esdu.B.s2"].config_hash == h   # same run either way


def test_attack_jobs_only_in_attack_groups():
    """Every attack-kind job (incl. base.attack.sN, *.attack_legacy) is excluded from non-attack groups."""
    import fnmatch
    from exp.registry import expand, load_plan
    from exp.watchdog import load_cfg
    ids = [j.job_id for j in expand(load_plan())]
    attack = {j.job_id for j in expand(load_plan()) if j.resolved["job"]["kind"] == "attack"
              and "legacy" not in j.job_id}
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
