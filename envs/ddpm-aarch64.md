# `ddpm` env — Helios (Cyfronet, GH200, aarch64)

For `settings.ddpm.run` (train, sampling, classifier eval, merge) and the guided-diffusion TF evaluator
(`DDPM/evaluator.py` through `DDPM/pipeline.py::compute_fid_reference` and `settings/eval/fid_backend.py`).
The x86_64 twin is `ddpm-x86_64.md` (Athena, TF 2.12 GPU).

- Location: `$SCRATCH/envs/ddpm` (`$SCRATCH=/net/scratch/hscra/plgrid/plgmiksa`), venv on `ML-bundle/25.10` +
  `Python/3.13.5` with system site packages (same recipe as `$SCRATCH/envs/flux`; the flux env has no TensorFlow
  and we keep its protobuf 7 untouched, so DDPM gets its own venv).
- Build: `sbatch envs/helios_build/build_ddpm_sd.sbatch ddpm` (must run in a GH200 job: the login node is x86_64 and
  ML-bundle/25.10 is aarch64-only; job scripts need `#!/bin/bash -l` + `#SBATCH --export=NONE`). Constraints:
  `envs/helios_build/ddpm.constraints`.
- Activate: `source $SCRATCH/BARRIER/envs/activate_ddpm_helios.sh` (caches -> `$SCRATCH/.cache`, `WANDB_MODE=disabled`,
  `PYTHONPATH=$BARRIER_ROOT:$BARRIER_ROOT/DDPM`, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, `BARRIER_TF_INCEPTION_PB`,
  `BARRIER_TF_THREADS`, `BARRIER_DDPM_{CLASSIFIER,REF_DIR,DATA,CKPT}` -> `$SCRATCH/assets/ddpm/...`).
  `exp/launch.py` sources it for `ddpm` jobs on Helios (`exp/clusters.yaml` `env_by_setting`).
- Exact package list: `ddpm-aarch64.freeze.txt`.

## Key versions
| pkg | version | note |
|---|---|---|
| python | 3.13.5 (EasyBuild module) | Athena: 3.10 |
| torch / torchvision | 2.9.1+cu129 (bundle wheelhouse `$PIP_FIND_LINKS`) / 0.24.1 (download.pytorch.org cu129, `--no-deps`) | Athena: 2.1.2+cu118 |
| tensorflow | **2.20.0, CPU** (PyPI manylinux aarch64 wheel) | no TF GPU wheels exist for aarch64 (NGC TF containers ended in 25.02); FID equivalence vs Athena TF 2.12 GPU: `docs/icml2027/FID_EQUIVALENCE.md` |
| protobuf | 5.29.x | pinned `<6` for TF 2.20 (the flux env has 7.x) |
| scipy | **1.15.3** | `DDPM/evaluator.py` calls `linalg.sqrtm(..., disp=False)`; `disp` was removed in scipy 1.18 (first smoke failed with `TypeError`). 1.15.3 = Athena, same sqrtm |
| numpy / opencv-python-headless | 2.4.6 (<2.5 for scipy 1.15) / 5.1.0 | |
| torchmetrics / torch-fidelity, timm, scikit-learn, lmdb, datasets, pandas, pytest | latest compatible | see freeze |

## Assets (`$SCRATCH/assets/`, copied byte-identical from Athena `/net/tscratch/people/plgmiksa/assets/`)
- `ddpm/data/{cifar-10-batches-py,cifar-100-python}`, `ddpm/cifar10_without_label_0/` (FID reference, 4500 PNG),
  `ddpm/cifar10_resnet34.pth`, `tf_fid/classify_image_graph_def.pb` (Inception graph; the evaluator would otherwise
  download it into the CWD).
- `DDPM.pth` at the repo root (`$SCRATCH/BARRIER/DDPM.pth`, rsynced from the Mac, 618,538,022 bytes).
- Copy route: `ssh -A athena` then `rsync`/`tar | ssh helios` directly between the clusters (~85 MB/s; 7.7 GB in 91 s).
  Relaying through the Mac ran at ~2.5 MB/s.

## Pitfalls
- torch >= 2.6 defaults `torch.load(weights_only=True)`; the DDPM code calls `torch.load` without the argument
  (DDPM.pth, classifier, run ckpts). The activate script sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (a UserWarning per load is expected).
- TF is CPU-only here: `compute_fid_reference` (the paper path: FID + IS + sFID + precision/recall) runs on the
  Grace CPU inside the GPU job. Set the thread count (`BARRIER_TF_THREADS`, default `$SLURM_CPUS_PER_TASK`; used by
  `settings/eval/fid_backend.py`). See FID_EQUIVALENCE.md for timings.
- `evaluator.py` prepends `/usr/local/cuda-11.8` to PATH/LD_LIBRARY_PATH (does not exist; harmless).
- Helios QOS: `--qos=now` on `plgrid-gpu-gh200` starts at once but allows 1 submitted job per user, ≤ 72 CPUs,
  ≤ 122400M memory, 1 GPU, 12 h. `normal` jobs queue behind the reservation.

- The paper path (`compute_fid_reference`) resolves `classify_image_graph_def.pb` against the CWD and downloads it
  there on first use (the repo root in `settings.ddpm.run`). `settings/eval/fid_backend.py` uses `BARRIER_TF_INCEPTION_PB`.

## Smoke (2026-12-22, GH200, jobs 28531718 + 28532808)
- `python -m settings.ddpm.run --method rl --variant B --seed 0 --n_iters 10 --eval_n_clf 8 --eval_n_fid 8`: train
  (17 modules, 0.135 s/step at batch 128), sampling, classifier UA/RA, TF-CPU FID and merge all complete; `results.json`
  written (`cluster: helios`, `gpu: NVIDIA GH200 120GB`). Merge 101 s. `tests/test_core_untouched.py tests/test_preservers.py` pass.
- Sampling throughput, same bench as Athena 3653625 (base, 1000-step sampler, 50 images per class call):
  32.4 s per call on GH200 vs 41.0 s on A100 (1.54 vs 1.22 img/s, ×1.27). 45k FID samples ≈ 8.1 h GH200 vs 10.2 h A100.
- The base-model bench images match Athena's within 2/255 per pixel.
- FID: TF-CPU, 32 threads, ≈ 69 img/s; 45k samples vs the cached reference stats in 672 s. Equivalence with Athena:
  `docs/icml2027/FID_EQUIVALENCE.md` (|ΔFID| ≤ 2e-5 vs Athena fp32; 0.0015 vs the TF32 default at 45k).
- Note: `git_sha` is empty in Helios results because the repo copy is rsynced without `.git`.
