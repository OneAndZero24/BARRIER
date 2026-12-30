# Vendored: SFR-on (Unified Unlearning with Remain Geometry)

- Upstream: https://github.com/K1nght/Unified-Unlearning-w-Remain-Geometry
- Commit: `36bb7f6f897a2db751877f00071042c44709a89c` (2025-10-17). The repository declares no licence (GitHub API: null); vendored for reference and reproducibility by the user's decision (DECISIONS D51).
- Paper: Huang et al., "Unified Gradient-Based Machine Unlearning with Remain Geometry Enhancement", NeurIPS 2024 (spotlight).
- Used by: `settings/sd/train.py` method `sfron` (a port; these scripts are not imported or run).

## What is vendored (unmodified)

| path | role |
|---|---|
| `SD/train-scripts/nsfw_removal.py` | training loop: per iteration a forget step (alpha_f * MSE(e(x_t, "nude"), sg e(x_t, "wearing clothes")), grads x Fisher mask) then a separate remain step (alpha_r * shared_step on not-nsfw), each its own Adam step |
| `SD/train-scripts/generate_fisher.py` | forget / remain Fisher: mean over batches of grad^2 of -MSE(noise, (1+c) e_c - c e_null), c = 7.5 |
| `SD/train-scripts/generate_fisher_mask.py` | mask = (F_forget + 1e-15) / (F_remain + 1e-15) >= threshold (default 1.0) |
| `SD/train-scripts/dataset.py` | nsfw / not-nsfw loaders (unshuffled) |
| `SD/README.md` | upstream commands: fisher batch 2, nsfw_removal --train_method full --batch_size 2 --n_iters 1000 --forget_alpha 1 --remain_alpha 1, lr 1e-5 |

Not vendored: `ldm/` (the repo's `SD/ldm` is used), `eval-scripts/`, prompts, the DDPM half.
