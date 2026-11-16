# Table 11 "SVD only" rerun (DDPM, CIFAR-10, forget "airplane")

## What this runs

"SVD only" is the projection terms L_mean + L_res with the interval terms
(L_low, L_high) switched off:

    python ablation_regions.py --interval_mode off ...

Everything else is the lambda trade-off recipe (`scripts/slurm_ddpm_lambda_sweep.sh`,
`lambda_sweep/plots/summary.csv`), so the result is directly comparable to the
full method at every lambda:

| Setting | Value |
|---|---|
| Code | `DDPM/ablation_regions.py` (this branch = `main`, no code changes) |
| Protected / trained layers | 17: self-attention QKV projections + class-embedding MLP |
| Objective | Random-Label (RL), no remain-set loss |
| Optimiser | Adam, lr 1e-4, 3000 steps |
| Subspace | k = 32, actual-bounds envelope |
| Penalty | L_mean + L_res on, interval terms off |
| Evaluation | same as the sweep: UA / RA from the ResNet-34 (224) on 500 samples per class, FID on 45k samples (guidance 2.0, forget class excluded) |
| Grid | lambda in {0.01, 0.1, 1, 10, 30, 50, 100} x seeds {0, 1, 2} = 21 runs |

### Why not the original hyperparameters

The original Table 11 checkpoints are deleted, and the only record of an
"SVD only" search is the wandb sweep `oneandzero24/intact-ddpm/hm6plmca`
(`svd-noia-bayes-50`, from `configs/sweep_svd_noia.yaml`). That sweep used the
older `pipeline.py` with a gradient-ascent objective, tuned lr / n_iters /
batch size / k / bounds, and a quick evaluation whose FIDs are 44-400. None of its
31 finished runs matches the table row (UA 99.0, RA 99.4, FID 17.76), and its FID
scale cannot be compared with the paper's. So the rerun uses the trade-off recipe
above instead.

## Running it

All commands are on the HPC (`ssh miksa@gw.gmum`).

1. Get the branch onto the server. Either push it from the laptop
   (`git push -u origin t11-svd-only`) and then:

   ```bash
   cd /shared/results/common/miksa/InTAct-Unl
   git fetch origin
   git worktree add --detach $HOME/InTAct-Unl-t11 origin/t11-svd-only
   ```

   or, without pushing, rsync the laptop checkout:
   `rsync -a --exclude .git /Users/mikser/BARRIER-t11/ miksa@gw.gmum:~/InTAct-Unl-t11/`

2. Link the data folders (untracked; the code expects them inside the repo):

   ```bash
   R=/shared/results/common/miksa/InTAct-Unl
   ln -s $R/DDPM/data  $HOME/InTAct-Unl-t11/DDPM/data
   ln -s $R/data       $HOME/InTAct-Unl-t11/data
   ```

3. Submit the 21-job array (default QOS `batch` on `rtx4090_batch`):

   ```bash
   cd $HOME/InTAct-Unl-t11/DDPM
   sbatch scripts/slurm_t11_svd_only.sh
   ```

   To jump the queue, add `-q priority` (max 1 day per job, enough for one run),
   or spread over more partitions:
   `sbatch -q priority -p rtx4090_batch,rtx4090,dgxh100,dgxa100 scripts/slurm_t11_svd_only.sh`.
   Do not use `dgx` (V100): the env's torch 2.7.1 needs compute capability >= 7.5.
   The script checks this anyway and requeues itself from an unusable GPU.

   Overrides, exported at submit time: `REPO`, `RESULTS_DIR`, `LAMBDAS`, `SEEDS`.
   If you change the grid, also set `--array=0-<n_lambdas * n_seeds - 1>`.
   Example, three extra lambdas only:
   `LAMBDAS="2 5 20" sbatch --array=0-8 scripts/slurm_t11_svd_only.sh`.

4. Monitor:

   ```bash
   squeue -u miksa -n t11-svd-only
   tail -f /shared/results/common/miksa/intact/DDPM/slurm_logs/t11_svd_only.<jobid>_<task>.out
   grep -h "run complete" /shared/results/common/miksa/intact/DDPM/slurm_logs/t11_svd_only.*.out
   ```

   Each run takes about 12 h on an RTX 4090: about 20 min of setup and training,
   then the rest is sampling 5k classifier images and 45k FID images. A healthy
   log shows `SMOKE OK`, then `step: ... forget_loss ... protection_loss`, and
   ends with `run complete: ... UA=... TA=... FID=...`.

## Results

Each run writes `/shared/results/common/miksa/intact/DDPM/t11_svd_only/runs/<run>/`
(`rows.json`, `run_meta.json`, `pca_info.pth`, `ckpts/ckpt.pth`, samples).
In `rows.json` the RA is stored as `ta`.

Summary, with the full method from the trade-off sweep alongside:

```bash
cd $HOME/InTAct-Unl-t11/DDPM
/shared/results/common/miksa/envs/salun-ddpm2/bin/python scripts/summarize_t11.py \
    --results_dir /shared/results/common/miksa/intact/DDPM/t11_svd_only \
    --compare_dir /shared/results/common/miksa/intact/DDPM/lambda_sweep \
    --fid_max 18.14 \
    --out /shared/results/common/miksa/intact/DDPM/t11_svd_only/summary.csv
```

This prints mean ± std over seeds 0, 1, 2 per lambda for both variants and selects
one lambda per variant with the same rule: best mean UA·RA subject to mean
FID <= `--fid_max`. 18.14 is the unchanged pretrained model's FID under this
protocol (15.14, rebuttal A3) + 3. Without `--fid_max` it picks the best UA·RA.

Comparability: the full-method numbers in `lambda_sweep` are this same code and
protocol, but the paper's Table 11 / Table 9 values (e.g. FID 12.02) come from the
older `pipeline.py` protocol. Compare the rerun with the sweep, not with the
printed table.
