import copy

import pytest

from exp.registry import assign_ring, expand, load_plan, ring_num, select


@pytest.fixture(scope="module")
def jobs():
    return expand(load_plan())


@pytest.fixture(scope="module")
def by_id(jobs):
    return {j.job_id: j for j in jobs}


def test_main_grid_expanded(jobs, by_id):
    plan = load_plan()
    n_rb = sum(len(s["methods"]) for s in plan["settings"].values()) * 2 * 3
    n_p = len(plan["p_ablation_scope"]) * 3  # D19: P only as an ablation on DDPM + SD
    assert sum(j.kind == "main" for j in jobs) == n_rb + n_p
    assert not any(j.variant == "P" and j.setting == "flux" for j in jobs)
    for j in jobs:
        if j.kind == "main" and j.variant == "P":
            assert (j.priority, j.ring, list(j.table_tags)) == ("P2", "R6", ["pointwise_ablation"])
    j = by_id["ddpm.rl.B.s0"]
    assert (j.setting, j.method, j.variant, j.seed) == ("ddpm", "rl", "B", 0)
    assert j.cluster == plan["settings"]["ddpm"]["cluster"]
    assert j.stages == ("train", "eval", "merge") and j.eval_shards == 9
    assert j.config["preserver"]["lambda"] == 2.0
    assert "ablation_ddpm" not in j.table_tags  # ablation rows use the paper recipe (own jobs)
    assert j.config["train"]["grad_mode"] == "clean" and j.config["train"]["steps"] == 1000
    assert "{run_dir}" in j.entrypoint["train"] and "{config}" in j.entrypoint["train"] and "{seed}" in j.entrypoint["train"]
    assert by_id["flux.eraseanything.B.s0"].cluster == "helios"
    assert len(j.config_hash) == 12


def test_job_ids_unique_and_deps_exist(jobs, by_id):
    assert len(by_id) == len(jobs)
    for j in jobs:
        for d in j.depends_on:
            assert d in by_id
    assert by_id["sd.esdu.B.s1.attack"].depends_on == ("sd.esdu.B.s1",)
    abl = by_id["ddpm.rl.abl-lam0.s0"]
    assert abl.row == "abl:lam0" and abl.kind == "ablation"
    assert abl.config["preserver"]["lambda"] == 0.0 and abl.config["preserver"]["k"] == 32


def test_spiral_rings(jobs, by_id):
    r1 = {j.job_id for j in jobs if j.ring == "R1"}
    # explicit rings: D11 reproduction (R1), D15 mu calibration (R1); D18: R/B grids R1, P grid R6
    explicit_r1 = {"ddpm.repro.B.s0", "ddpm.repro_legacy.B.s0"} | {f"ddpm.{m}.calib.s0" for m in ("rl", "salun", "semu")} | {j.job_id for j in jobs if j.kind in ("repro", "ref")}  # base refs in R1 (paired metrics)
    grid_r1 = {j.job_id for j in jobs if j.kind == "grid" and j.variant in ("R", "B")}  # D18
    grid_r1 |= {j.job_id for j in jobs if ".datafree.s0" in j.job_id}                   # D48: data-free seed 0 in R1
    assert r1 == {f"{m}.{v}.s0" for m in ("ddpm.rl", "sd.esdu", "flux.eraseanything") for v in "RB"} | explicit_r1 | grid_r1
    grid = [j for j in jobs if j.kind == "grid"]   # D15 ddpm grids + D43 sd (9) / flux (7) lambda grids (+2 D45 refine, +3 D54 salun refine, +4 D51 sfron, +2 D56 EA R alpha, +3 D57 sfron refine) + ddpm tune (30)
    assert len(grid) == 3 * (5 + 7 + 5) + 9 + 2 + 3 + 4 + 3 + 7 + 3 + 2 + 30 and all(j.ring == ("R6" if j.variant == "P" else "R1") and j.priority == "P0" for j in grid)
    for j in jobs:
        if j.job_id in explicit_r1 or j.kind in ("grid", "fid") or ".datafree." in j.job_id:
            continue
        if j.kind == "main" and j.variant == "P":
            assert j.ring == "R6"
        elif j.priority == "P2":
            assert j.ring == "R6"
        elif j.kind == "main" and j.seed == 0 and j.job_id not in r1:
            assert j.ring == "R2"
        elif j.kind != "main" and j.seed == 0:
            assert j.ring == "R3"
        elif j.seed == 1:
            assert j.ring == "R4"
        elif j.seed == 2:
            assert j.ring == "R5"
    assert not any(j.ring == "R7" and j.kind != "fid" for j in jobs)  # R7 only by explicit ring (D47 FID curve)
    assert assign_ring("main", "sd", "esdu", "B", 0, "P0", ["sd.esdu"]) == "R1"


def test_ordering_key(jobs):
    keys = [j.sort_key for j in jobs]
    assert keys == sorted(keys)
    rings = [ring_num(j.ring) for j in jobs]
    assert rings == sorted(rings)


def test_r4_order_main_attack_neighbour_ablation(jobs):
    r4 = [j for j in jobs if j.ring == "R4" and j.priority == "P0"]
    kinds = [j.kind for j in r4]
    assert kinds.index("attack") > max(i for i, k in enumerate(kinds) if k == "main")
    r4_p1 = [j.kind for j in jobs if j.ring == "R4" and j.priority == "P1"]
    assert r4_p1.index("ablation") > max(i for i, k in enumerate(r4_p1) if k == "neighbour")


def test_r6_seed_spiral_then_p2(jobs):
    r6 = [j for j in jobs if j.ring == "R6"]
    p_rows = [j for j in r6 if j.kind == "main" and j.variant == "P"]
    assert p_rows and all(j.priority == "P2" for j in p_rows)  # D19
    seeds = [j.seed for j in p_rows]
    assert seeds == sorted(seeds)
    s0 = [j.setting for j in p_rows if j.seed == 0]
    order = ["ddpm", "sd", "flux", "cls"]
    assert [order.index(s) for s in s0] == sorted(order.index(s) for s in s0)


def test_select_table_pulls_dependencies(jobs):
    sel = {j.job_id for j in select(jobs, tables=["robustness"])}
    assert "sd.esdu.B.s0.attack" in sel and "sd.esdu.B.s0" in sel
    assert not any(j.startswith("ddpm.") for j in sel)
    assert {j.job_id for j in select(jobs, only=["ddpm.rl.?.s0"])} == {"ddpm.rl.R.s0", "ddpm.rl.P.s0", "ddpm.rl.B.s0"}  # rl is in the P ablation scope
    assert all(ring_num(j.ring) <= 2 for j in select(jobs, max_ring="<=R2"))
    assert all(j.cluster == "helios" or "helios" in j.also_clusters for j in select(jobs, cluster="helios"))   # D50: cluster_also


def test_upstream_hash_propagates():
    plan = load_plan()
    a = {j.job_id: j for j in expand(plan)}
    plan2 = copy.deepcopy(plan)
    plan2["settings"]["sd"]["methods"]["esdu"]["overrides"]["method"]["extra"] = 1
    b = {j.job_id: j for j in expand(plan2)}
    assert a["sd.esdu.B.s0"].config_hash != b["sd.esdu.B.s0"].config_hash
    assert a["sd.esdu.B.s0.attack"].config_hash != b["sd.esdu.B.s0.attack"].config_hash
    assert a["ddpm.rl.B.s0"].config_hash == b["ddpm.rl.B.s0"].config_hash
