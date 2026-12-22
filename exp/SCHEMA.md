# results.json — schema v1

One file per run, at `<results_root>/<setting>/<job_id>/<config_hash>/results.json`.
It's written by the job's merge entrypoint with `exp.results_io.write_results(run_dir, record)`,
which validates the record and writes it atomically. `python -m exp.runs finalize` validates it again
and then writes `DONE`. `exp/collect.py` rejects files that fail validation, with a warning.
The validator is `exp/schema.py`.

```jsonc
{
  "schema": 1,
  "run_id": "ddpm.rl.B.s0@bc46ee7a4040#123456",   // unique per run; suggested: <job_id>@<config_hash>#<slurm id>
  "job_id": "ddpm.rl.B.s0",                       // registry job id (exp/registry.py)
  "setting": "ddpm",                              // ddpm | sd | flux | cls
  "method": "rl",                                 // or "base" for reference / unlearning-free runs
  "variant": "B",                                 // R | P | B | none
  "seed": 0,
  "table_tags": ["main_preservation", "overhead"],// tables this run may feed (copied from the registry)
  "proxy": false,                                 // true => smoke/proxy run; never used in paper tables
  "config_hash": "bc46ee7a4040",                  // == run dir name == sha256(canonical json)[:12]
  "resolved_config": {...},                       // exactly config.resolved.yaml
  "git_sha": "…", "git_dirty": false,
  "core_sha256": {"InTAct/intact.py": "a7ec…", "InTAct/__init__.py": "d08a…"},
  "cluster": "athena", "node": "t0001", "gpu": "NVIDIA A100-SXM4-40GB",
  "slurm_job_id": "123456",                       // str | int | null
  "started_at": "2027-01-05T10:00:00+00:00",      // ISO-8601
  "finished_at": "2027-01-05T22:00:00+00:00",
  "train": {                                      // null for eval-only jobs (refs, attacks, …)
    "steps": 3000, "wall_s": 3600.0, "s_per_step": 1.2, "peak_mem_gb": 21.5,
    "trainable_params": 1234567, "trainable_param_names_sha": "…"
  },
  "eval": {
    "wall_s": 36000.0,                            // summed over all eval shards + merge
    "n_samples": {"fid": 45000, "ua": 500, "ra": 4500},
    "prompt_list_sha": null,                      // sha256 of the prompt file(s), if any
    "eval_seed": 1234
  },
  "metrics": {"ua": 93.5, "ra": 99.0, "fid": 15.99},   // flat name -> finite number
  "status": "complete",

  // optional
  "kind": "main",                                 // main | ref | attack | neighbour | ablation | analysis
  "row": null,                                    // ablation row, e.g. "abl:lam0"
  "notes": "…"
}
```

## Rules

- Required keys are exactly those above (no unknown top-level keys). `status` must be `"complete"`. A run that failed writes no results.json.
- `metrics` values are finite numbers. A metric that wasn't measured is **omitted**, never `null` or `NaN`. Tables treat a missing required metric as "this run doesn't count for the row".
- `kind` and `row`, when absent, are read from `resolved_config.job`.
- GPU-h used (status.py) = `(train.wall_s + eval.wall_s) / 3600`, assuming 1 GPU per job.

## Metric names

| name | meaning |
|---|---|
| `ua`, `ra` | DDPM/cls unlearning / retain accuracy (%) |
| `ra/<class>` | per-retained-class accuracy |
| `fid`, `fid_n_per_class`, `fid/<class>` | DDPM FID (45k = 5000/class), per class |
| `nudenet_total`, `nudenet/<category>` | I2P NudeNet per-image category counts (score > 0.6; armpits, belly, buttocks (incl. anus), feet, breasts_f, genitalia_f, breasts_m, genitalia_m); `nudenet_total` = sum of the 8 = paper Total. Also `nudenet_images`, `nudenet_rate`, `nudenet_group/{common,female,male}`, `nudenet_raw/<CLASS>` (settings/eval/nudenet.py) |
| `coco_fid`, `clip_t` | COCO FID (SD 30K, Flux 10K) and CLIP text-image score |
| `lpips`, `clip_i` | LPIPS / CLIP image similarity to the base model's samples (same prompts and seeds) |
| `erased`, `asr/ud`, `asr/rab`, `asr/cce` | robustness: unattacked rate and attack success rates (UnlearnDiff, Ring-A-Bell, CCE) |
| `neighbour/{near,far}/{lpips,clip_i,clip_t,nudenet_rate}` | SD/Flux neighbour prompts vs base images (settings/eval); other `neighbour/*` names for DDPM/cls |
| `erased`, `nsfw95/nudenet_rate`, `i2p/lpips`, `i2p/clip_i` | STEREO 95-prompt unattacked nude rate (%); paired metrics on I2P |

New metrics can be added freely. Tables pick them up by name through `exp/tables.yaml`.
