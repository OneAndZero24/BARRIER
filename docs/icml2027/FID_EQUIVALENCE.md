# DDPM FID on Helios (aarch64): equivalence with the Athena TF-GPU evaluator

**Decision: option (a).** DDPM FID on Helios runs the unchanged guided-diffusion evaluator (`DDPM/evaluator.py`,
same `classify_image_graph_def.pb`, sha256 in each result json) on **TensorFlow 2.20 CPU** (PyPI manylinux aarch64
wheel; no TF-GPU wheels exist for aarch64), inside the GH200 job. No relay to Athena is needed.
`settings/eval/fid_backend.py` now forces **fp32** on every device (TF32 off; `BARRIER_TF_ALLOW_TF32=1` restores the
TF default).

Brief's acceptance bar: |ΔFID| ≤ 0.005 and identical at 2 decimals, on ≥ 3 folders vs the reference set
(`cifar10_without_label_0`, 4500 PNG). Test: `tests/test_fid_equivalence.py` (`BARRIER_FID_EQ_DIR=<artifacts>`;
skipped on machines without them). Measured 2026-12-22/23. GPU used for this study and the env smokes: Helios 1.26 GPU-h, Athena 0.38 GPU-h.

## Folders
| name | n | content |
|---|---|---|
| `bench` | 450 | base DDPM samples of Athena job 3653625 (50/class × 9 retained classes, guidance 2.0, 1000-step sampler) |
| `real_test_c123` | 3000 | CIFAR-10 test, classes 1–3 (automobile, bird, cat) |
| `real_test_c789` | 3000 | CIFAR-10 test, classes 7–9 (horse, ship, truck) |
| `train45k` | 45000 | CIFAR-10 train, classes 1–9 × 5000 (the paper's FID sample count) |

The real folders come from `envs/helios_build/make_fid_eq_folders.py`. They were built once on Athena and copied
byte-identical to Helios.

## Result 1: Helios TF-CPU vs Athena TF-GPU in fp32 (passes, ~250× margin)
Athena A100, TF 2.12, `NVIDIA_TF32_OVERRIDE=0` (job 3653991) vs Helios GH200 Grace CPU, TF 2.20, 32 threads (jobs 28531718/28532808):

| folder | max abs pool3 diff | mean abs pool3 diff | FID Athena fp32 | FID Athena fp32, paper path (`compute_fid_reference`) | FID Helios | abs ΔFID | equal at 2 dp |
|---|---|---|---|---|---|---|---|
| ref (4500) | 1.92e-05 | 6.9e-07 | | | | | |
| bench | 1.74e-05 | 6.6e-07 | 68.017468 | 68.017470 | 68.017455 | 1.3e-05 | yes |
| real_test_c123 | 1.86e-05 | 6.8e-07 | 29.166124 | 29.166125 | 29.166114 | 1.0e-05 | yes |
| real_test_c789 | 1.81e-05 | 6.4e-07 | 44.959652 | 44.959656 | 44.959631 | 2.1e-05 | yes |
| train45k | | | 5.632478 | | 5.632477 | 1.1e-06 | yes |

pool3 activations average 0.33, so the feature differences are float32 accumulation-order rounding.
The in-code switch (`tf.config.experimental.enable_tensor_float_32_execution(False)` in `fid_backend`, no env var) was
verified on the A100 in job 3657322: real_test_c789 44.959649, bench 68.017469.

## Result 2: the Athena default (TF32 on) is the noisy side
TF ≥ 2.4 runs convolutions and matmuls in TF32 on Ampere GPUs by default. The published DDPM numbers and the
unmodified `compute_fid_reference` on Athena use that default. Same folders (job 3653955, reruns in 3653991 and 3657313):

| folder | max abs pool3 diff vs Helios | FID Athena TF32 (FID-only) | same, rerun | FID Athena TF32, paper path | FID Helios | abs ΔFID vs Helios |
|---|---|---|---|---|---|---|
| bench | 1.37e-02 | 68.037504 | 68.040100, 68.035879 | 68.037555 | 68.017455 | 0.020 |
| real_test_c123 | 2.83e-02 | 29.174184 | | 29.174346 | 29.166114 | 0.008 |
| real_test_c789 | 2.90e-02 | 44.979344 | 44.973363, 44.973453 | 44.972022 | 44.959631 | 0.020 |
| train45k | | 5.633956 | 5.633946 | 5.633841 | 5.632477 | **0.0015** (equal at 2 dp) |

- The median relative pool3 error from TF32 is 0.26 % (p99 4.4 %).
- With TF32, Athena does not reproduce itself within the bar at n ≤ 3000. A rerun moves the FID by up to 0.006, and
  a different batch composition (sorted vs `os.listdir` order) by up to 0.007.
- At the protocol size (45k samples) every TF32 run lies within 0.0015 of the fp32 value, so tables computed either
  way agree at 2 decimals.
- FID itself is well conditioned here. Gaussian noise of 1e-5 on the features moves the FID by ≤ 1.1e-5, even at n = 450 < 2048.

So the Helios path is the exact fp32 evaluator. Option (b) (relaying samples to Athena) would only reproduce TF32
noise.

**Recommendation (not applied; `settings/ddpm/run.py` is not this agent's file):** have the merge stage call
`settings.eval.fid_backend.compute_fid` (fp32, cached reference stats, FID only) instead of
`pipeline.compute_fid_reference`. Then both clusters produce bit-comparable FIDs (|Δ| ~ 1e-5), and run-to-run TF32
noise disappears on Athena. Cost on the A100: 45k features take 48 s in fp32 vs 28 s in TF32.

## Profile: 45k samples vs the 4500 reference (Athena A100, job 3653955)
| step | time |
|---|---|
| sample generation (1000-step sampler, guidance 2.0) | A100: 1.22 img/s, so **≈ 10.2 h** for 45k. GH200: 1.54 img/s, **≈ 8.1 h** (same bench, 50 imgs per class call: 41.0 s vs 32.4 s) |
| read 45k PNG (`read_images_folder`) | 33 s (5.6 s in `fid_backend`'s sorted read) |
| Inception pool3 + spatial (paper path), 45k | 26 s (pool3 only: 27 s; the spatial head is free) |
| Inception, 4500 ref | 4.6 s |
| statistics (mean, cov), pool + spatial | 2.4 s |
| FID (sqrtm) | 3.4 s |
| sFID | 2.2 s |
| precision/recall | 6.2 s |
| Inception score | 0.4 s |
| **FID-only, ref stats cached** (`fid_backend fid`) | **39 s** TF32 / 89 s fp32 (incl. 36 s cold file read) |
| same on Helios TF-CPU (32 Grace cores) | **672 s** (653 s features ≈ 69 img/s); ≈ 2 % of a 45k sampling job |

Only FID enters the paper. `fid_backend` skips sFID/IS/P/R and caches the reference statistics in
`<cache>/tf_fid_ref/<key>.npz`. The key is a sha256 over the reference folder (sorted names + file bytes), the
graph's sha256 and the feature name.

## Cross-cluster DDPM sampling (bonus)
For the same 450 bench samples (eval seeds 1234 + 100 + class), Athena A100 vs Helios GH200 images differ by at most
2/255 per pixel (mean 0.006/255).

## Reproduce
Athena: `envs/helios_build/athena_fid_eq.sbatch` (TF32 default + profile) and `athena_fid_tf32.sbatch` (rerun +
`NVIDIA_TF32_OVERRIDE=0`). Helios: `envs/helios_build/smoke_ddpm_fid.sbatch fid`, then `ddpm_fix_merge.sh`.
Table: `python envs/helios_build/compare_fid_eq.py <dir>` with `<dir>/{athena,helios}`.
