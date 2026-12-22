# On-disk run logging (wandb is optional)

The campaign's training and eval code no longer needs wandb. All logging goes
to files in the run's output directory through `barrier_plugin/runlog.py`.

- **Running without wandb.** Set `WANDB_MODE=disabled` (or `WANDB_DISABLED=1` or
  `BARRIER_NO_WANDB=1`), uninstall wandb, or pass `--no-wandb` (SD and Flux).
  In each of these cases, `get_wandb()` returns an on-disk **shim** in place of
  the wandb module. The shim provides `init`, `log`, `summary`, `config`,
  `finish`, `Image`, `Table`, `Artifact`, `log_artifact` and `run.id`. Any other
  attribute is a no-op. The shim ignores unknown kwargs and never raises.
- **Running with wandb.** If wandb is installed and enabled, the pipelines use
  it as before. They also still write `metrics.jsonl`, `summary.json`,
  `runlog_config.json` and `run_info.json` to disk.
- **No effect on results.** Logging only writes host-side values that the code
  already computes, at the points where it already logs. It adds no GPU syncs
  outside those points, uses no RNG, and does not touch tensors, the optimiser
  or the dataloader. `tests/test_runlog_invariance.py` checks that
  `rl_unlearn_steps` produces bit-identical parameters with and without a
  RunLogger.

## Files in one run directory

| file | content |
|---|---|
| `metrics.jsonl` | One JSON object per line: `{"step", "t" (unix time), ...}`. Training rows hold the losses (incl. `protection_loss`), `lr`, `step_time_s` and `peak_mem_gb` (`torch.cuda.max_memory_allocated()/1e9`, or null without CUDA). Rows from a shimmed `wandb.log(...)` keep their original keys. An image or table value is replaced by `{"_type": "images"/"table", "path", ...}`. The file is appended and flushed on every call. |
| `summary.json` | Final metrics (UA/TA/FID/CLIP/score/…). Each update merges into the existing file and rewrites it atomically (tmp file + `os.replace`). If the file already exists when a run dir is reopened, its contents are kept. |
| `runlog_config.json` | The config dict (pipeline YAML after sweep merge, or the CLI args). |
| `run_info.json` | `id`, `name`, `group`, `project`, `tags`, `state` (`running`/`finished`/`failed`), `started_at`, `finished_at`, `pid`, and `wandb_run_id` when real wandb was used. |
| `samples/<key>.png` | Small image grids (the shim keeps at most 16 images per key). `/` in a key becomes `__`, so `samples/0_airplane` is written as `samples/samples__0_airplane.png`. |
| `tables/<key>.csv` | `wandb.Table` equivalents. Image cells hold the image's file path. |
| `artifacts.jsonl` | Artifact records: name, type, file paths and metadata. No files are copied. |

## Where the run directory is

| entry point | run dir | other outputs (unchanged) |
|---|---|---|
| `DDPM/ablation_regions.py` | `<results_dir>/runs/<run_suffix>/` | `rows.json`, `run_meta.json`, `pca_info.pth`, `ckpts/`, `class_samples/`, … |
| `DDPM/pipeline.py` (+ `runners/diffusion.py`) | `<paths.output_dir>/<run_id>/` | `metrics.json` (written twice, as before), `ckpts/`, `class_samples/`, … |
| `SD/pipeline.py` + `SD/train-scripts/intact_unlearn.py` | `<paths.logs_dir>/<model_name>/` (the same dir as `loss.txt`/`loss.png`) | `--metrics-out` JSON, model `.pt` |
| `SD/scripts/run_class_fulleval_sweep.py` | `<paths.output_dir>/sweep_<trial_key>/run_<id>/` | `resume/class_<i>/metrics.json` |
| `Flux/intact_pipeline.py` + `Flux/intact_train.py` | `<paths.logs_dir>/<model_name>/` | `<name>_loss.txt/png`, `.safetensors` |
| `Classification/pipeline.py` | `<save_dir>/run_<run id>/` | `<save_dir>/<run id>_model.pth` |

Stdout and `logging` output are unchanged.

## Reading runs back (replaces `wandb.Api`)

`barrier_plugin.runlog.iter_local_runs(root, group=None, states=None)` walks
`root` and returns a `LocalRun` for each directory that contains a
`summary.json`. Each `LocalRun` has `.id .name .state .group .config .summary
.path`. The analysis scripts now take local directories:

- `DDPM/scripts/average_remain_fraction_metrics.py --results_dir DIR [--group G]`
- `SD/scripts/select_best_class_runs_from_sweeps.py SWEEP_DIR_A SWEEP_DIR_B`
- `SD/scripts/all_runs_imagenette.py SWEEP_DIR [SWEEP_DIR ...] [--output CSV]`
- `SD/scripts/wandb_grid_audit.py --results_dir DIR [--group-prefix grid-]`

The `--entity`/`--project` flags are gone.

## Files changed

- `barrier_plugin/__init__.py`: new; minimal package marker.
- `barrier_plugin/runlog.py`: new; `RunLogger`, `get_run_logger`, `wandb_shim`/`get_wandb`/`bind_run_dir` and the local run reader.
- `tests/test_runlog.py`: new; CPU unit tests for the logger, the shim (with wandb absent) and the reader.
- `tests/test_runlog_invariance.py`: new; checks that DDPM `rl_unlearn_steps` gives bit-identical parameters with and without the logger, with wandb unimportable.
- `DDPM/ablation_regions.py`: logs per-step losses, lr, step time and peak memory at the existing `log_freq` points; writes `summary.json` (= the `rows.json` run row) and per-class sample grids.
- `DDPM/pipeline.py`: `import wandb` becomes `get_wandb()`; binds the run dir; always writes `summary.json`. `metrics.json` is untouched.
- `DDPM/runners/diffusion.py`: every training loop (`train`, `train_forget`, `retrain`, `saliency_unlearn`, `intact_unlearn`) writes per-step records at its existing `log_freq` points.
- `SD/pipeline.py`: `import wandb` becomes `get_wandb()`; `summary.json` and the sample/probe grids and comparison tables always go to disk.
- `SD/train-scripts/intact_unlearn.py`: class, NSFW and ESD loops write per-step records (base, forget, remain, protection and total loss, lr, step time, peak memory) and a summary.
- `SD/scripts/run_class_fulleval_sweep.py`: `wandb` is now optional; per-class metrics and averages go to the trial run dir.
- `SD/scripts/select_best_class_runs_from_sweeps.py`, `SD/scripts/all_runs_imagenette.py`, `SD/scripts/wandb_grid_audit.py`: read local dirs, not `wandb.Api`.
- `Flux/intact_pipeline.py`: `import wandb` becomes `get_wandb()`; `summary.json` and the grids and tables always go to disk. The early NSFW check (it generates images) is still gated on the original `use_wandb` condition.
- `Flux/intact_train.py`: ESD, RL, EA and NSFW loops write per-step records and a summary.
- `Classification/pipeline.py`: `import wandb` becomes `get_wandb()`; the every-20-steps train record (+ lr, step time, peak memory) and the final metrics go to `<save_dir>/run_<id>/`.
- `DDPM/scripts/average_remain_fraction_metrics.py`: reads local dirs, not `wandb.Api`.

## Still importing wandb (not ported, outside the requested scope)

- `DDPM/scripts/fid_eval_only.py`: imports wandb lazily unless `--no_wandb`.
- `SD/scripts/lpips_eval_pipeline.py`: imports wandb at the top.
- `SD/scripts/check_environment.py`: only reports the wandb version.
- `Classification/ESC/unlearn_intact.py`: imports wandb lazily, only with `--wandb`.
- `Flux/train_flux_lora.py`: not imported by the Flux InTAct path.
- The vendored trees (`Flux/diffusers`, `Flux/peft`, …) only probe wandb as an optional dependency. The campaign path imports the installed `diffusers`, not `Flux/diffusers`.
- The core (`InTAct/intact.py`, `InTAct/__init__.py`) does not import wandb.
