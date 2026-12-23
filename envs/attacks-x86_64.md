# `attacks` env — Athena (x86_64, A100)

UnlearnDiffAtk (UD) and CCE subprocesses of `settings/attacks` (attack jobs `sd.*.attack`, `sd.base.attack.s0`,
`*.attack_legacy`). The attack job itself (generation with `SD/eval-scripts/generate-images.py`, NudeNet scoring,
merge) runs in the job's `sd` env; only `settings/attacks/ud.py` (`$BARRIER_ATTACKS_PYTHON src/execs/...`) and
`settings/attacks/cce.py` (`$BARRIER_ATTACKS_ACCELERATE launch esd/concept_inversion.py`) use this env.

- Location: `$SCRATCH/envs/attacks` (conda prefix env; not named, so `BARRIER_ATTACKS_ENV` stays unset and the
  plan's `conda run` prefix is a no-op).
- Build (login node, no GPU needed, ~25 min): `conda env create -p $SCRATCH/envs/attacks -f envs/attacks-x86_64.yml`
  (libmamba, `CONDA_PKGS_DIRS`/`PIP_CACHE_DIR` under `$SCRATCH/.cache`), then `bash settings/attacks/fetch_vendor.sh`.
- Activation: `envs/activate_sd_athena.sh` exports `BARRIER_ATTACKS_PYTHON=$SCRATCH/envs/attacks/bin/python` and
  `BARRIER_ATTACKS_ACCELERATE=$SCRATCH/envs/attacks/bin/accelerate` when both exist (override the prefix with
  `BARRIER_ATTACKS_PREFIX`). The `sd` env is unchanged.
- Exact pip list: `attacks-x86_64.freeze.txt`.

Key versions: python 3.10.12, torch 2.0.1 (cu11.8), torchvision 0.15.2, numpy 1.23.5, diffusers 0.21.1,
transformers 4.33.2, tokenizers 0.13.3, huggingface_hub 0.17.3, accelerate 0.23.0, torchmetrics 1.1.2,
fastargs 0.1.6 @ Phoveran bbe56d1, nudenet 3.4.2, tensorboard 2.14.0, datasets 2.14.5.

Deviation from the yml: nudenet 3.4.2's pip requirement pulled **onnxruntime 1.23.2 (CPU)** over the conda
`onnxruntime 1.15.1 cuda` build. It only runs UD's bundled detector (internal early stop, CPU is fine); the
reported ASR is scored in the `sd` env. natsort / webdataset are not installed: UD imports them only in
`src/tasks/utils/ldm/` data modules that the nudity classifier attack never loads.

Smoke: `sbatch envs/attacks_build/athena_smoke.sbatch` (see `envs/attacks_build/smoke.sh`).

Smoke 2026-12-23, job 3658014 (plgrid-now): `sd.esdu.B.s0.attack` on the 6-step esdu/B smoke checkpoint with
`--smoke_prompts 1`: erased, RAB, UD (1 prompt, 9 logged images), CCE (10-step inversion + 1 generation), merge
complete; 427 s. First try (3657989) failed: torch 2.0.1 rejects `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
-> `BARRIER_ATTACKS_CUDA_ALLOC_CONF=""` (activate_sd_athena.sh) unsets it for the UD / CCE subprocesses only.
Marker `$SCRATCH/barrier/watchdog/gates/attacks_athena.PASS`.
