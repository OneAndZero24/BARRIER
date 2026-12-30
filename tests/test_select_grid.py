"""exp/select_grid.py: the D15 selection rule on synthetic grid results, and the registry hand-off."""
import csv

import pytest
import yaml

from exp import runs, select_grid
from exp.registry import expand, load_plan
from exp.results_io import write_results

from exp_helpers import make_record


def _pt(value, ua, ra, fid):
    return {"value": value, "ua": ua, "ra": ra, "fid": fid}


def test_rule_lowest_fid_within_ua_tolerance():
    pts = [_pt(1, 99.0, 90.0, 30.0), _pt(2, 97.5, 95.0, 20.0), _pt(3, 96.0, 99.0, 10.0)]
    # UA_ref 99 -> tolerance 97: point 3 (UA 96) is excluded despite the best FID
    assert select_grid.select_point(pts, ua_ref=99.0)["value"] == 2


def test_rule_fid_ties_go_to_higher_ra():
    pts = [_pt(1, 99.0, 95.0, 15.0), _pt(2, 98.0, 97.0, 15.25), _pt(3, 98.0, 99.0, 15.31)]
    assert select_grid.select_point(pts, ua_ref=99.0)["value"] == 2   # 15.31 is not within 0.3 of 15.0


def test_rule_fallback_highest_ua():
    pts = [_pt(1, 80.0, 99.0, 10.0), _pt(2, 90.0, 90.0, 30.0)]
    assert select_grid.select_point(pts, ua_ref=99.0)["value"] == 2


def _write_grid_run(root, job, ua, ra, fid, value):
    rec = make_record(job, {"ua": ua, "ra": ra, "fid": fid, "fid_n_per_class": 100}, proxy=True)
    leaf = {"R": "alpha", "P": "mu"}.get(job.variant)
    rec["train"]["preserver"] = ({leaf: value} if leaf else {"core_kw": {"lambda_interval": value}})
    rdir = runs.run_dir(root, job.setting, job.job_id, job.config_hash)
    runs.init_run_dir(rdir, job.resolved, job.config_hash)
    write_results(rdir, rec)
    runs.finalize(rdir, job.config_hash)


@pytest.fixture
def plan():
    return load_plan()


def test_end_to_end_selection_and_registry(tmp_path, plan):
    jobs = expand(plan, selection={})
    grid = [j for j in jobs if j.kind == "grid" and j.method == "rl"]
    mu_cal = 0.5
    for j in grid:
        v = j.config["preserver"][{"R": "alpha", "B": "lambda", "P": "mu_scale"}[j.variant]]
        if j.variant == "R":     # UA rises with alpha, FID too; best UA 99 at alpha 1
            ua, ra, fid = 95.0 + 4.0 * (v >= 0.1) + 0.0 * v, 98.0, 15.0 + 10 * v
        elif j.variant == "B":   # lambda 2 and 5 qualify (UA >= 97), lambda 5 lowest FID
            ua, ra, fid = {0.1: 99.5, 0.3: 99.0, 1.0: 96.0, 2.0: 97.5, 5.0: 97.2, 10.0: 90.0, 30.0: 80.0}[v], 99.0, 20.0 - v
            if v == 10.0:
                fid = 1.0        # best FID but UA too low
        else:                    # P: nothing qualifies -> highest UA (scale 0.3)
            ua, ra, fid = {0.1: 90.0, 0.3: 95.0, 1.0: 94.0, 3.0: 93.0, 10.0: 92.0}[v], 98.0, 18.0
            v = mu_cal * v
        _write_grid_run(tmp_path, j, ua, ra, fid, v)
    out, csv_path = tmp_path / "sel.yaml", tmp_path / "fig" / "ddpm_grids.csv"
    selected, points, notes = select_grid.run([tmp_path], plan=plan, out=out, csv_path=csv_path)
    assert len(points) == 17
    assert selected["rl"]["R"]["value"] == 0.1          # lowest FID among UA >= 97 (alpha 0.1, 1)
    assert selected["rl"]["B"]["value"] == 5.0
    assert selected["rl"]["P"]["value"] == pytest.approx(mu_cal * 0.3)
    assert "salun" not in selected and any("salun/B" in n for n in notes)
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 17 and sum(r["selected"] == "True" for r in rows) == 3

    doc = yaml.safe_load(out.read_text())
    jobs2 = {j.job_id: j for j in expand(plan, selection={"ddpm": doc})}
    b0, b1 = jobs2["ddpm.rl.B.s0"], jobs2["ddpm.rl.B.s1"]
    assert not b0.gate and not b1.gate and jobs2["ddpm.salun.B.s0"].gate
    assert b0.config["preserver"]["lambda"] == 5.0 and b1.config["preserver"]["lambda"] == 5.0
    sel_job = selected["rl"]["B"]["job_id"]
    assert b0.config["reuse_ckpt_from"] == {"job_id": sel_job} and b0.depends_on == (sel_job,)
    assert b0.resolved["upstream"][sel_job] == selected["rl"]["B"]["config_hash"]
    assert "reuse_ckpt_from" not in b1.config and b1.depends_on == ()
    assert jobs2["ddpm.rl.P.s2"].config["preserver"]["mu"] == pytest.approx(0.15)
    # the selection changes the hash of the main rows (and of their downstream neighbour evals) only
    before = {j.job_id: j.config_hash for j in jobs}
    changed = {k for k, j in jobs2.items() if j.config_hash != before[k]}
    assert changed == ({f"ddpm.rl.{v}.s{s}" for v in "RPB" for s in range(3)}
                       | {f"ddpm.rl.B.datafree.s{s}" for s in range(3)}   # D48: data-free takes the selected lambda
)  # DDPM neighbour = per-class metrics of the main runs (no jobs)
