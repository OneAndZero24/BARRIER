# Flux env (Helios, GH200, aarch64)

- Build: `sbatch envs/build_flux_helios.sbatch` (must run in a job: the login node is x86_64, ML-bundle/25.10 is aarch64-only; job scripts need `#!/bin/bash -l` + `#SBATCH --export=NONE`).
- Base: `ml ML-bundle/25.10` + Python/3.13.5 venv at `$SCRATCH/envs/flux` (system site packages).
- torch 2.9.1+cu129 from the bundle wheelhouse (`$PIP_FIND_LINKS`); torchvision 0.24.1 from download.pytorch.org/whl/cu129 with `--no-deps`, so numpy and pillow are installed explicitly (the first build failed without numpy).
- Vendored `Flux/diffusers` (0.32.0.dev0 fork with `return_attn_maps`) and `Flux/peft` (0.13.2), installed editable with `--no-deps`. Constraints: transformers<5, huggingface_hub<1.0.
- Smoke (job 28526051, 2026-12-22): torch_cuda, bf16/SDPA, vendored Flux classes, repo imports, NudeNet (CPU onnxruntime 1.32), torchmetrics FID on GPU, CLIP ViT-B/32, LPIPS all OK. FLUX.1-dev (diffusers folders only) downloaded to `$SCRATCH/.cache/huggingface` (32 GB).
- Pitfall: onnxruntime prints pthread_setaffinity errors on GH200 nodes (harmless); set `OMP_NUM_THREADS`/an explicit intra-op thread count in NudeNet sessions.
- Activate: `source envs/activate_flux_helios.sh`.
- Exact package list: `flux-aarch64.freeze.txt`.
