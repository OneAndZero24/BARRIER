"""CPU tests for analysis/: principal angles on synthetic subspaces, drift discovery/aggregation,
DDPM nearest classes + near/far table, overhead summary."""
import hashlib
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

from analysis import ddpm_nearest_classes as NC  # noqa: E402
from analysis import drift as DR  # noqa: E402
from analysis import principal_angles as PA  # noqa: E402
from exp.results_io import write_results  # noqa: E402


def _rec(root, job_id, setting="ddpm", method="rl", variant="B", seed=0, kind="main", row=None, metrics=None,
         proxy=False, train=None, finished="2027-01-02T00:00:00+00:00"):
    h = hashlib.sha256(job_id.encode()).hexdigest()[:12]
    rec = {"schema": 1, "run_id": f"{job_id}@{h}#1", "job_id": job_id, "setting": setting, "method": method,
           "variant": variant, "seed": seed, "table_tags": [], "proxy": proxy, "config_hash": h,
           "resolved_config": {}, "git_sha": "x", "git_dirty": False, "core_sha256": {}, "cluster": "", "node": "",
           "gpu": "", "slurm_job_id": None, "started_at": "2027-01-01T00:00:00+00:00", "finished_at": finished,
           "train": train, "eval": {"wall_s": 1.0, "n_samples": {}, "prompt_list_sha": None, "eval_seed": None},
           "metrics": metrics or {}, "status": "complete", "kind": kind, "row": row}
    d = root / setting / job_id / h
    write_results(d, rec)
    return d


# --------------------------------------------------------------------------- principal angles
def _rot_basis(d, angles):
    """U = [e_1..e_k], V_i = cos a_i e_i + sin a_i e_{k+i}: principal angles are exactly ``angles``."""
    k = len(angles)
    U = torch.zeros(k, d, dtype=torch.float64)
    V = torch.zeros(k, d, dtype=torch.float64)
    for i, a in enumerate(angles):
        U[i, i] = 1
        V[i, i], V[i, k + i] = math.cos(a), math.sin(a)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(3), dtype=torch.float64))
    return U @ Q, V @ Q   # common random rotation


def test_principal_angles_known():
    angles = [0.1, 0.5, 1.0, 1.4]
    U, V = _rot_basis(12, angles)
    th = PA.principal_angles(U, V)
    assert torch.allclose(th, torch.tensor(sorted(angles), dtype=torch.float64), atol=1e-10)
    st = PA.angle_stats(th)
    assert st["grassmann"] == pytest.approx(math.sqrt(sum(a * a for a in angles)))
    assert st["chordal"] == pytest.approx(math.sqrt(sum(math.sin(a) ** 2 for a in angles)))
    assert PA.angle_stats(PA.principal_angles(U, U))["grassmann"] == pytest.approx(0, abs=1e-6)
    W = torch.eye(12, dtype=torch.float64)[8:12]
    assert torch.allclose(PA.principal_angles(torch.eye(12, dtype=torch.float64)[:4], W),
                          torch.full((4,), math.pi / 2, dtype=torch.float64))


def test_subspace_rows_recovers_angles_from_data():
    d, k = 20, 3
    angles = [0.2, 0.7, 1.2]
    U, V = _rot_basis(d, angles)
    g = torch.Generator().manual_seed(0)
    scales = torch.tensor([10.0, 6.0, 4.0], dtype=torch.float64)
    A_f = (torch.randn(4000, k, generator=g, dtype=torch.float64) * scales) @ U + \
        0.01 * torch.randn(4000, d, generator=g, dtype=torch.float64) + 5.0
    A_r = (torch.randn(4000, k, generator=g, dtype=torch.float64) * scales) @ V + \
        0.01 * torch.randn(4000, d, generator=g, dtype=torch.float64) - 3.0
    rows = PA.subspace_rows(A_f, A_r, [k, 64], {"setting": "t", "layer": "x"}, n_rand=5)
    assert [r["k"] for r in rows] == [k]               # k = 64 > d skipped
    r = rows[0]
    assert r["angle_mean_deg"] == pytest.approx(math.degrees(np.mean(angles)), abs=0.2)
    assert r["grassmann"] == pytest.approx(math.sqrt(sum(a * a for a in angles)), abs=0.01)
    assert 0 < r["mean_cos2_rand"] < 0.5 and r["grassmann_rand"] > r["grassmann"]


def test_summarise_and_plot(tmp_path):
    rows = [{"setting": "cls", "input": "fc", "prompt_mode": "", "k": k, "angle_mean_deg": 30 + k,
             "angle_mean_deg_rand": 85} for k in PA.KS]
    rows += [{"setting": "sd", "input": inp, "prompt_mode": m, "k": 4, "angle_mean_deg": 10,
              "angle_mean_deg_rand": 80} for inp in ("to_q", "to_k") for m in ("paper", "paired")]
    s = PA.summarise(rows)
    assert set(s) == {"ResNet-18 fc (CIFAR-10)", "SD to_q", "SD to_k/to_v (paired prompts)"}
    assert PA.plot(rows, tmp_path / "a.png").exists()


# --------------------------------------------------------------------------- drift
def test_drift_discover_and_aggregate(tmp_path):
    for row, jid in (("abl:lam0", "ddpm.rl.abl-lam0"), ("abl:lam2", "ddpm.rl.abl-lam2")):
        for s in (0, 1, 2):
            d = _rec(tmp_path, f"{jid}.s{s}", seed=s, kind="ablation", row=row, metrics={"ua": 90.0})
            if not (row == "abl:lam2" and s == 2):
                (d / "ckpts").mkdir()
                (d / "ckpts" / "ckpt.pth").write_bytes(b"x")
    _rec(tmp_path, "ddpm.rl.abl-lam1.s0", kind="ablation", row="abl:lam1")
    _rec(tmp_path, "ddpm.rl.B.s0", kind="main")
    runs, skipped = DR.discover([str(tmp_path)])
    assert [(r["row"], r["seed"]) for r in runs] == [("abl:lam0", 0), ("abl:lam0", 1), ("abl:lam0", 2),
                                                     ("abl:lam2", 0), ("abl:lam2", 1)]
    assert skipped == [{"job_id": "ddpm.rl.abl-lam2.s2", "reason": "no ckpts/ckpt.pth"}]

    per_layer = []
    for r in runs:
        lam0 = r["row"] == "abl:lam0"
        for li, layer in enumerate(["a.q", "a.k"]):
            per_layer.append({"row": r["row"], "seed": r["seed"], "layer": layer,
                              "retain_drift": (0.5 if lam0 else 0.1) + 0.01 * r["seed"] + li,
                              "forget_drift": 1.0})
    agg = DR.aggregate(per_layer)
    by = {(a["row"], a["layer"]): a for a in agg}
    a = by[("abl:lam0", "a.q")]
    assert a["n_seeds"] == 3 and a["retain_drift_mean"] == pytest.approx(0.51)
    assert a["retain_drift_std"] == pytest.approx(0.01) and a["condition"] == "lambda=0"
    m = by[("abl:lam2", "mean")]
    assert m["n_seeds"] == 2 and m["retain_drift_mean"] == pytest.approx(0.605) and m["lambda"] == 2.0
    assert [x["layer"] for x in agg if x["row"] == "abl:lam0"] == ["a.q", "a.k", "mean"]


def test_drift_from_csv(tmp_path):
    from analysis._common import read_csv, write_csv
    p = write_csv(tmp_path / "pl.csv", [{"row": "abl:lam0", "seed": s, "layer": "x", "retain_drift": s,
                                         "forget_drift": 1} for s in (0, 1, 2)], DR.RUN_FIELDS)
    out = tmp_path / "agg.csv"
    assert DR.main(["--from_csv", str(p), "--out", str(out)]) == 0
    rows = read_csv(out)
    assert rows[0]["layer"] == "x" and float(rows[0]["retain_drift_mean"]) == 1.0


# --------------------------------------------------------------------------- nearest classes
def test_nearest_classes_confusion_mass():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(10), 100)
    preds = labels.copy()
    a = labels == 0
    preds[np.flatnonzero(a)[:12]] = 8          # airplane -> ship
    preds[np.flatnonzero(a)[12:17]] = 2        # airplane -> bird
    preds[np.flatnonzero(labels == 2)[:6]] = 0  # bird -> airplane (bird total 11)
    preds[np.flatnonzero(labels == 9)[:9]] = 0  # truck -> airplane (9 < 11)
    rng.shuffle(preds[labels == 5])
    C = NC.confusion_matrix(preds, labels)
    assert C.sum() == 1000 and C[0, 8] == 12
    assert [NC.CIFAR10_CLASSES[i] for i in NC.nearest(C, 0, 2)] == ["ship", "bird"]
    mass = NC.confusion_mass(C, 0)
    assert mass[2] == pytest.approx(0.11) and mass[0] == -np.inf


def test_preregistered_neighbours_file():
    rec = json.loads(NC.NEIGHBOURS_JSON.read_text())
    assert rec["expected"] == ["bird", "ship"] and rec["forget_class"] == "airplane"
    assert "confusion mass" in rec["rule"]


def test_near_far_rows(tmp_path):
    near = ["bird", "ship"]
    far = [c for c in NC.CIFAR10_CLASSES if c not in near + ["airplane"]]
    for s in (0, 1):
        m = {f"ra/{c}": 90.0 + s for c in near} | {f"ra/{c}": 99.0 for c in far} | {"ua": 99.0}
        m |= {f"fid/{c}": 20.0 for c in near + far}
        _rec(tmp_path, f"ddpm.rl.R.s{s}", variant="R", seed=s, metrics=m)
    _rec(tmp_path, "ddpm.rl.B.s0", metrics={f"ra/{c}": 95.0 for c in near + far})
    _rec(tmp_path, "ddpm.rl.B.s1", metrics={f"ra/{c}": 1.0 for c in near + far}, proxy=True)
    from analysis._common import iter_results
    rows = {(r["method"], r["variant"]): r for r in NC.near_far_rows(iter_results([str(tmp_path)]), near)}
    r = rows[("rl", "R")]
    assert r["ra_near_mean"] == pytest.approx(90.5) and r["ra_near_n"] == 2 and r["ra_gap_mean"] == pytest.approx(8.5)
    assert r["fid_far_mean"] == 20.0
    b = rows[("rl", "B")]
    assert b["ra_near_n"] == 1 and b["fid_near_n"] == 0 and math.isnan(b["fid_near_mean"])
    assert set(NC.load_neighbours()["neighbours"]) == {"ship", "bird"}   # measured, committed (6316399)
    unmeasured = tmp_path / "unmeasured.json"
    unmeasured.write_text(json.dumps({"status": "pre-registered", "neighbours": []}))
    with pytest.raises(SystemExit):
        NC.load_neighbours(unmeasured)


def test_measure_refuses_after_results(tmp_path):
    _rec(tmp_path, "ddpm.rl.B.s0")
    assert NC.unlearning_results_exist([str(tmp_path)]) == ["ddpm.rl.B.s0"]
    with pytest.raises(SystemExit, match="already exist"):
        NC.main(["measure", "--classifier_ckpt", "x", "--data_path", "y", "--results_root", str(tmp_path),
                 "--out", str(tmp_path / "n.json")])


# --------------------------------------------------------------------------- overhead
def test_overhead_summary(tmp_path):
    from exp.collect import collect
    from exp.tables import overhead_summary
    for setting in ("ddpm", "cls"):
        for v, sps in (("R", 1.0), ("B", 1.5)):
            for s in (0, 1):
                _rec(tmp_path, f"{setting}.rl.{v}.s{s}", setting=setting, variant=v, seed=s, metrics={"ua": 1.0},
                     train={"steps": 10, "wall_s": 10.0, "s_per_step": sps + 0.1 * s, "peak_mem_gb": 2.0 * (v == "B") + 1,
                            "trainable_params": 1, "trainable_param_names_sha": "x", "setup_wall_s": 3.0})
    _rec(tmp_path, "ddpm.rl.B.s2", variant="B", seed=2, proxy=True,
         train={"steps": 1, "wall_s": 1.0, "s_per_step": 100.0, "peak_mem_gb": 99.0, "trainable_params": 1,
                "trainable_param_names_sha": "x"})
    _rec(tmp_path, "ddpm.base.ref.s0", method="base", variant="none", kind="ref")
    out = overhead_summary(collect([str(tmp_path)])).set_index(["setting", "variant"])
    b = out.loc[("ddpm", "B")]
    assert b["n_runs"] == 2 and b["s_per_step_mean"] == pytest.approx(1.55)
    assert b["s_per_step_vs_R"] == pytest.approx(1.55 / 1.05) and b["peak_mem_gb_vs_R"] == pytest.approx(3.0)
    assert out.loc[("cls", "R")]["setup_wall_s_mean"] == 3.0
    from analysis import overhead
    assert overhead.main(["--results_root", str(tmp_path), "--out", str(tmp_path / "o.csv")]) == 0
    assert len(pd.read_csv(tmp_path / "o.csv")) == 4
