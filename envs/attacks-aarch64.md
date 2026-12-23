# `attacks` env — Helios (aarch64, GH200)

Same role as `attacks-x86_64.md` (UD / CCE subprocesses of SD attack jobs). The x86 yml cannot be built on
aarch64 (torch 2.0.1 + cu11.8, tokenizers 0.13 have no aarch64 / cp313 wheels), so Helios uses an **overlay venv**
on the frozen `sd` venv:

- Location: `$SCRATCH/envs/attacks`: `venv --system-site-packages --without-pip` on the sd venv's base python
  (ML-bundle/25.10, Python 3.13.5) + `_barrier_sd_overlay.pth` = `site.addsitedir(<sd venv site-packages>)`.
  sys.path order: overlay, sd venv, ML-bundle — so torch 2.9.1+cu129, diffusers 0.34.0, transformers 4.57.x,
  accelerate 1.16.0, onnxruntime 1.32.0 are exactly the sd venv's (`sd-aarch64.freeze.txt`); nothing in the sd
  venv is installed, upgraded or downgraded.
- Added (overlay only, `--no-deps`, offline from `$SCRATCH/envbuild/attacks_wheels`, pip-downloaded on the login node):
  fastargs 0.1.6 @ Phoveran `bbe56d147d71b7736b55e4f514249376c461ff67` (sdist sha256 40c6a4e4…), natsort 8.4.0,
  webdataset 0.2.100, braceexpand 0.1.7, terminaltables 3.1.10. `bin/accelerate` = this python
  `-m accelerate.commands.accelerate_cli` (so `accelerate launch` spawns the overlay python).
- Build: `envs/attacks_build/build_attacks_helios.sh` (inside a GH200 job after sourcing `activate_sd_helios.sh`);
  `sbatch envs/attacks_build/helios_build_smoke.sbatch [sd|flux|all]` builds it if missing and runs the smokes.
  Overlay package list: `$SCRATCH/envs/attacks/overlay.freeze.txt`.
- Activation: `envs/activate_sd_helios.sh` exports `BARRIER_ATTACKS_PYTHON` / `BARRIER_ATTACKS_ACCELERATE` to the
  overlay's `bin/python` / `bin/accelerate` when both exist (`BARRIER_ATTACKS_VENV` overrides the location).
- Vendored UD patch `0004` (CLIPEncoder without `return_dict`, transformers >= 4.5x) is needed here.

Flux attack jobs (`flux.*.attack`, prompt transfer: erased / RAB / I2P-hard / MMA) do not run UD or CCE: they need
only the Flux venv (`$SCRATCH/envs/flux`: diffusers vendored, nudenet 3.4.2, datasets for MMA), no attacks env.

## Smoke (2026-12-23, job 28574502, `helios_build_smoke.sbatch all`, `--qos=now --mem=120000`)
- Build: overlay in seconds; `fastargs` imports as the pinned git commit (its `__version__` says 1.1.1, the sdist
  metadata 0.1.6).
- SD `sd.esdu.B.s0.attack` on the 6-step smoke checkpoint, `--smoke_prompts 1`: erased, RAB, UD (x0 dataset +
  attack.py; UD's own detector stopped it after the first timestep), CCE (10-step inversion against the target UNet
  with `accelerate launch`, 1 generation), merge `status complete`; 121 s.
- Flux `flux.eraseanything.B.s0.attack` (upstream linked to the finished `flux.repro.B.s0` checkpoint): erased, RAB,
  I2P-hard, merge complete; 130 s. MMA-Diffusion skipped: the gated HF dataset is not accessible with our token
  (accept its terms on HF or pass `--mma_csv`), so `asr/mma` is absent from Flux attack results until then.
- Marker `$SCRATCH/barrier/watchdog/gates/attacks_helios.PASS`.
