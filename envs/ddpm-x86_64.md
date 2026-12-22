# `ddpm` env — Athena (Cyfronet, A100, x86_64)

For `DDPM/` (conditional CIFAR-10 DDPM, BARRIER pipeline, ablations), the guided-diffusion
TF evaluator (`DDPM/evaluator.py`, `DDPM/compute_fid_full.py`), `Classification/` (ResNet-18/34) and
the repo tests. One env: torch-CUDA and TF-GPU coexist (both CUDA 11.8).

- Location: `$SCRATCH/envs/ddpm` (`$SCRATCH=/net/tscratch/people/plgmiksa`), conda prefix env
  created with the project miniconda (`/net/pr2/projects/plgrid/plggtriplane/miksa/miniconda3`, conda 26.5.3),
  `--override-channels -c conda-forge` (avoids the `defaults` ToS prompt).
- Activate: `source $SCRATCH/BARRIER/envs/activate_ddpm_athena.sh` (caches -> `$SCRATCH/.cache`,
  `WANDB_MODE=disabled`, `PYTHONPATH=$BARRIER_ROOT:$BARRIER_ROOT/DDPM`, HF token read silently).
- Exports: `ddpm-x86_64.yml` (`conda env export --no-builds`), `ddpm-x86_64.freeze.txt` (`pip freeze`).

## Key versions
| pkg | version | note |
|---|---|---|
| python | 3.10 (conda-forge) | upstream README said 3.8; TF 2.12 supports 3.8–3.11 |
| torch / torchvision | 2.1.2+cu118 / 0.16.2+cu118 | `--index-url https://download.pytorch.org/whl/cu118` (upstream pin 2.0.1/0.15.2) |
| tensorflow | 2.12.0 (+keras 2.12.0) | exact upstream pin; GPU via pip CUDA 11.8 libs below |
| CUDA libs for TF | nvidia-cuda-runtime-cu11 11.8.89, cublas-cu11 11.11.3.6, cufft-cu11 10.9.0.58, curand-cu11 10.3.0.86, cusolver-cu11 11.4.1.48, cusparse-cu11 11.7.5.86, cuda-cupti-cu11 11.8.87, cudnn-cu11 8.7.0.84, cuda-nvcc-cu11 11.8.89 (ptxas for XLA), cuda-nvrtc-cu11 11.8.89 (+ `libnvrtc.so` symlink) | TF 2.12 tested config = CUDA 11.8 / cuDNN 8.6; 8.7 required by torch (see pitfalls) |
| numpy | 1.23.5 | TF 2.12 needs `<1.24`; pinned via constraints |
| protobuf | 4.25.x | TF 2.12 needs `<5` |
| torchmetrics / torch-fidelity | 1.9.0 / 0.4.0 | `torchmetrics[image]` |
| timm, scikit-learn, lmdb, datasets, opencv-python-headless, pandas, scipy, wandb, pytest | latest compatible | see freeze |

## Recreate
```bash
source /net/tscratch/people/plgmiksa/envbuild/common.sh   # cache dirs + conda.sh
conda create -y -p $SCRATCH/envs/ddpm --override-channels -c conda-forge python=3.10 pip
conda activate $SCRATCH/envs/ddpm
pip install -U "pip<25" "setuptools<70" wheel
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r envs/ddpm-x86_64.freeze.txt --extra-index-url https://download.pytorch.org/whl/cu118
NV=$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib; ln -s libnvrtc.so.11.2 $NV/libnvrtc.so
# activate.d hook: prepend site-packages/nvidia/*/lib to LD_LIBRARY_PATH and nvidia/cuda_nvcc/bin to PATH
cp envs/athena_build/nvlibs_hook.sh   $CONDA_PREFIX/etc/conda/activate.d/barrier_nvlibs.sh
cp envs/athena_build/nvlibs_unhook.sh $CONDA_PREFIX/etc/conda/deactivate.d/barrier_nvlibs.sh
```
The activate.d hook also prepends `nvidia/cuda_nvcc/bin` to PATH (ptxas; otherwise TF logs `Failed to launch ptxas`).
Build scripts used: `envs/athena_build/` (mirrors `$SCRATCH/envbuild/`): `{common.sh,build_ddpm.sh,ddpm_tf_cudalibs.sh,nvlibs_hook.sh}`; smoke tests `smoke_*.{py,sbatch}`, assets job `ddpm_assets.sbatch`.

## Pitfalls
- The cu118 torch wheels from download.pytorch.org **bundle** CUDA/cuDNN inside `torch/lib` (hash-renamed
  sonames) and pull no `nvidia-*-cu11` packages, so TF 2.12 finds no `libcudart.so.11.0`/`libcudnn.so.8`
  and silently falls back to CPU. Fix = install the `nvidia-*-cu11` wheels above and put their `lib/` dirs
  on `LD_LIBRARY_PATH` (done by the env's `etc/conda/activate.d/barrier_nvlibs.sh`; only effective when
  the env is activated via `conda activate`, not by calling `$SCRATCH/envs/ddpm/bin/python` directly).
- cuDNN must be **8.7.0.84**, not TF's documented 8.6.0.163: once `nvidia/cudnn/lib` is on `LD_LIBRARY_PATH`,
  torch also dlopens that `libcudnn.so.8` and aborts with `cuDNN version incompatibility: PyTorch was compiled
  against (8, 7, 0) but found runtime version (8, 6, 0)`. TF 2.12 runs fine on 8.7.
- cuDNN 8.7's `libcudnn_cnn_infer.so.8` dlopens the **unversioned** `libnvrtc.so`; without it a TF-only process
  (e.g. `compute_fid_full.py`) aborts (SIGABRT) on the first Inception conv: `Could not load library
  libcudnn_cnn_infer.so.8. Error: libnvrtc.so: cannot open shared object file`. (In a process that imported
  torch first it works, which masks the bug.) Fix: `nvidia-cuda-nvrtc-cu11==11.8.89` + symlink
  `nvidia/cuda_nvrtc/lib/libnvrtc.so -> libnvrtc.so.11.2` (done in `ddpm_tf_cudalibs.sh`; pip does not create it).
- `DDPM/evaluator.py` prepends `/usr/local/cuda-11.8/{bin,lib64}` to PATH/LD_LIBRARY_PATH — that dir does
  not exist on Athena; harmless.
- `evaluator.py` downloads `classify_image_graph_def.pb` into the **CWD**; run from a fixed dir
  (cached copy: `$SCRATCH/assets/tf_fid/classify_image_graph_def.pb`). Its `main()` also writes
  `results/cifar10/forget/result.csv` relative to CWD; `compute_fid_full.py` does not.
- Two parallel `conda create` runs sharing `CONDA_PKGS_DIRS` race (InvalidArchiveError); create sequentially.
- `opencv-python-headless` instead of `opencv-python` (no libGL on compute nodes).

## Assets staged on Athena (`$SCRATCH/assets/ddpm/`)
- `data/cifar-10-batches-py`, `data/cifar-100-python` (torchvision layout; use `--data_path $SCRATCH/assets/ddpm/data`).
- `cifar10_without_label_0/` — FID reference, 4500 PNGs (`save_base_dataset.py --dataset cifar10 --label_to_forget 0`, default 500/class).
- `cifar10_resnet34.pth` — `train_classifier.py --dataset cifar10 --img_size 224` (repo defaults: 10 ep, Adam lr 1e-5, bs 128);
  test acc 95 % (script prints integer %), job 3653593, 16.6 min on 1 A100.
- `$SCRATCH/assets/tf_fid/classify_image_graph_def.pb` — Inception graph cached for `evaluator.py`.

## Smoke test (job 3653593 / 3653541)
DDPM.pth (list of 4, `states[0]` DataParallel keys) loads strict into `Conditional_Model` (cifar10_intact.yml);
16 samples with 20-step generalized sampler in 1.2 s; TF sees `/physical_device:GPU:0`; `compute_fid_full.py` on
64 vs 64 random PNGs: FID 21.36 (matches in-process); `tests/test_core_untouched.py tests/test_preservers.py`: 5 passed.
