"""Shared helpers for tests/test_exp_*.py: synthetic results.json records."""
from __future__ import annotations

from pathlib import Path

from exp import runs
from exp.registry import JobSpec
from exp.results_io import write_results


def make_record(job: JobSpec, metrics: dict, *, proxy: bool = False, train_wall_s: float = 3600.0,
                eval_wall_s: float = 7200.0, tags=None, finished_at: str = "2027-01-02T00:00:00+00:00",
                s_per_step: float = 1.0, peak_mem_gb: float = 10.0) -> dict:
    return {
        "schema": 1,
        "run_id": f"{job.job_id}@{job.config_hash}#1",
        "job_id": job.job_id, "setting": job.setting, "method": job.method, "variant": job.variant,
        "seed": job.seed, "table_tags": list(job.table_tags if tags is None else tags), "proxy": proxy,
        "config_hash": job.config_hash, "resolved_config": job.resolved,
        "git_sha": "deadbeef", "git_dirty": False, "core_sha256": {"InTAct/intact.py": "a7ec"},
        "cluster": job.cluster, "node": "n1", "gpu": "A100", "slurm_job_id": "1",
        "started_at": "2027-01-01T00:00:00+00:00", "finished_at": finished_at,
        "train": {"steps": 10, "wall_s": train_wall_s, "s_per_step": s_per_step, "peak_mem_gb": peak_mem_gb,
                  "trainable_params": 100, "trainable_param_names_sha": "x"},
        "eval": {"wall_s": eval_wall_s, "n_samples": {"fid": 45000}, "prompt_list_sha": None, "eval_seed": 1234},
        "metrics": metrics, "status": "complete", "kind": job.kind, "row": job.row,
    }


def write_run(root: Path, job: JobSpec, metrics: dict, finalize: bool = True, **kw) -> Path:
    rdir = runs.run_dir(root, job.setting, job.job_id, job.config_hash)
    runs.init_run_dir(rdir, job.resolved, job.config_hash)
    write_results(rdir, make_record(job, metrics, **kw))
    if finalize:
        runs.finalize(rdir, job.config_hash)
    return rdir
