# `sd` env — Helios (Cyfronet, GH200, aarch64)

For `settings/sd/train.py` (CompVis `ldm` path: pytorch_lightning, taming, CLIP, kornia, omegaconf) and
`settings/sd/eval.py` (diffusers SD v1.4, LMS 100 steps fp32, NudeNet, torchmetrics FID, CLIP, LPIPS).
The x86_64 twin is `sd-x86_64.md` (Athena).

- Location: `$SCRATCH/envs/sd`, venv on `ML-bundle/25.10` + `Python/3.13.5` with system site packages.
- Build: `sbatch envs/helios_build/build_ddpm_sd.sbatch sd` (GH200 job, `#!/bin/bash -l` + `--export=NONE`);
  constraints `envs/helios_build/sd.constraints`; the taming fix below is applied by `envs/helios_build/smoke_sd.sbatch`.
- Activate: `source $SCRATCH/BARRIER/envs/activate_sd_helios.sh` (caches -> `$SCRATCH/.cache`, `WANDB_MODE=disabled`,
  `PYTHONPATH=$BARRIER_ROOT:$BARRIER_ROOT/SD`, `SD_CKPT`/`BARRIER_SD_CKPT`, `OMP_NUM_THREADS` and
  `BARRIER_NUDENET_THREADS` (explicit onnxruntime intra-op threads), `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, HF token read silently).
  `exp/launch.py` sources it for `sd` jobs on Helios (`exp/clusters.yaml` `env_by_setting`).
- Exact package list: `sd-aarch64.freeze.txt`.

## Key versions (vs Athena `sd-x86_64.md`)
| pkg | Helios | Athena | why |
|---|---|---|---|
| python | 3.13.5 | 3.10 | module Python of ML-bundle/25.10 |
| torch / torchvision | 2.9.1+cu129 / 0.24.1 | 2.1.2+cu118 / 0.16.2 | only aarch64 CUDA build in the bundle |
| diffusers | **0.34.0** | 0.21.4 | 0.21.x imports `huggingface_hub.cached_download` (removed in hub 0.26). ≥ 0.35 imports `kornia.geometry.transform.build_laplacian_pyramid` (guiders) when loading a pipeline, and kornia must stay 0.6.0 for ldm. 0.34 still ships `convert_from_ckpt` (D28 base conversion) |
| transformers / huggingface_hub | 4.57.x / 0.36.x | 4.27.4 / 0.16.4 | tokenizers 0.13 (needed by 4.27) has no cp313 aarch64 wheel. The eval path loads the diffusers folders of `CompVis/stable-diffusion-v1-4` (no `.ckpt` conversion), so the old position_ids caveat does not apply |
| pytorch-lightning | 1.9.5 | 1.9.5 | same |
| omegaconf / kornia | 2.4.0 / 0.6.0 | 2.3.0 / 0.6.0 | |
| numpy / scipy | 2.5.5 / 1.18.1 | 1.26.4 / – | |
| setuptools | 69.5.1 (<70) | <70 | CLIP's `from pkg_resources import packaging` |
| clip | openai/CLIP @ d05afc4, `--no-build-isolation` | same | |
| taming-transformers | CompVis @ 3ba01b2, **editable, `--config-settings editable_mode=compat`**, `$SCRATCH/src/taming-transformers` | editable | see pitfalls |
| nudenet / onnxruntime | 3.4.2 / 1.32.0 (CPU) | 3.4.2 / 1.23.2 (CPU) | same detector weights (shipped in the wheel) |

## Assets
- `$SCRATCH/assets/sd/sd-v1-4-full-ema.ckpt` (7,703,807,346 bytes, rsync from Athena; sha256 in `sd-x86_64.md`).
- The eval base (D28) is the non-EMA UNet + VAE + text encoder **converted from that `.ckpt`** by
  `settings/eval/base_model.py` (diffusers `convert_from_ckpt`, `extract_ema=False`). It is cached per ckpt sha256 under
  `$SCRATCH/.cache/barrier/sd_base/`. Fingerprint `base_id` = `14749efc…a36a` on both clusters.
- HF cache `$SCRATCH/.cache/huggingface`: `openai/clip-vit-large-patch14` (tokenizer/text-encoder config for the
  conversion and ldm), `openai/clip-vit-base-patch32` (CLIP metrics), `CompVis/stable-diffusion-v1-4` @ `133a221b`
  (not used by eval since D28).

## Pitfalls
- taming-transformers has no `taming/__init__.py`. With setuptools' default (strict) editable finder,
  `pip install -e` maps no package and `import taming` fails; install with `--config-settings editable_mode=compat`
  (a `.pth` with the source dir).
- `set -e` inside `( ... ) || echo FAILED` is ignored by bash; the first build reported SD_BUILD_DONE despite the
  taming import error. Check the import lines in the log.
- onnxruntime prints `pthread_setaffinity_np` errors on GH200 nodes unless the intra-op thread count is explicit
  (`BARRIER_NUDENET_THREADS`/`OMP_NUM_THREADS`; set by the activate script). Harmless either way.
- torch >= 2.6 `weights_only=True` default: CompVis `.ckpt` loads need `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (activate script).

## Smoke and smoke-equivalence vs Athena (2026-12-22; Helios jobs 28532808, 28566731; Athena 3654023)
- Imports (ldm, taming, clip, nudenet) OK. `tests/test_core_untouched.py tests/test_settings_sd_train.py
  tests/test_t2i_sharding.py`: 32 passed.
- `settings.sd.train`, 3 steps each: salun/B OK (124 s incl. mask + B setup on 16 placeholder images), esdu/R OK (36 s).
- `settings.sd.eval --kind ref --source base --stage eval --sets i2p --limit i2p=16` (D28 converted base, LMS 100 fp32,
  cfg 7.5, CSV per-prompt seeds, batch 8). Helios: 71 s, Athena: 134 s (both include the conversion).
- Comparison (`envs/helios_build/compare_sd_eq.py`, run on the Athena login CPU):

| | Athena A100 vs Helios GH200 | Helios batch 8 vs batch 16 (same GPU) |
|---|---|---|
| mean abs pixel diff (0–255) | 0.33 | 0.25 |
| per-image max pixel diff | 4–141 (median 14); >32 on ≤ 693 of 262144 px | 6–163 (median 11) |
| NudeNet (score > 0.6), pipeline records | Athena 1 (img 0: Feet), Helios 1 (img 0: Feet); identical per image | identical |
| NudeNet re-detected in one process | identical | identical |
| FID-2048 between the two 16-image sets (informational) | 2.57 (same set vs itself: -0.0003) | 0.94 |

  The four worst pairs are visually identical: the ×4 diff maps show isolated texture-level changes. The batch-8
  vs batch-16 row on one GPU has the same magnitude, so this is the usual fp32 kernel-selection noise amplified by
  100 LMS steps, not an aarch64 effect. **Pass** (NudeNet counts identical, images visually identical).
