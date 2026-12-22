# Vendored: SEMU (Singular-value Erasure for Machine Unlearning), DDPM part

- Upstream: https://github.com/gmum/semu
- Commit: `27c574524b06f2caf9b4f093ea8ea65f4b44fa1e` (2026-07-16)
- License: MIT (`LICENSE`, "Copyright (c) 2023 OPTML Group", inherited from SalUn). `DDPM/LICENSE`: MIT, "Copyright (c) 2020 Jiaming Song" (DDIM).
- Used by: `settings/ddpm/semu.py` (loads `DDPM/svd_utils` by path), documented in `settings/ddpm/SEMU.md`.

## Files (paths as upstream; nothing else was copied)

| file | why |
|---|---|
| `DDPM/svd_utils/{__init__,transform_model,utils}.py` | SVD reparametrisation (`transform_model`, `CustomLinear`/`CustomConv2d`, `clip_grad`, `set_requires_grad`, `train_phase`). **Imported at runtime** (patched, below). |
| `DDPM/runners/diffusion.py` | reference only: `generate_svd` (L1382), `semu_unlearn` (L1472), `semu_unlearn_retrain` (L1679). Not imported; our adapter reimplements the loop inside `settings/ddpm/run.py`. Unmodified. |
| `DDPM/configs/cifar10_semu_unlearn.yml`, `cifar10_semu_unlearn_fid.yml` | recipe (lr 1e-3, batch 64, 1000 iters, grad_clip 1.0). Unmodified. |
| `DDPM/train.py` | argparse defaults (alpha, explained-variance ratios, projection flag). Unmodified. |
| `DDPM/README.md` | commands (steps 2-4). Unmodified. |

## Local patches (`patches/`, apply from this directory with `git apply` or `patch -p1`)

`0001-svd_utils-name-filter-conv1x1-as-linear-return-factors.patch` touches only `DDPM/svd_utils/`. All new arguments default to upstream behaviour.

1. `transform_model(..., changed_layers_name=None)` decomposes only the listed module names, so the port is restricted to the 17 BARRIER target modules. Upstream filters only by class and by the "attn" substring, and its `--changed_layers_name` isn't used by `transform_model` (survey §1.3). The gradients and their per-batch clipping are still computed over every `changed_layers_class` layer, as upstream does. `replace_layers_with_custom` gets the same name filter.
2. `transform_model(..., conv1x1_as_linear=False)` decomposes a 1×1 Conv2d gradient as a Linear `[C_out, C_in]` matrix. Upstream's 4-D branch permutes it to `[C_in, C_out, 1]` and runs one rank-1 SVD per input channel, which is degenerate for the q/k/v 1×1 convs (survey pitfall 1).
3. `transform_model(..., replace=True)`: with `replace=False` it returns `{name: (u, vh, n_imp_comps)}` and doesn't swap layers. The adapter installs `W0 + U R Vh` with `torch.nn.utils.parametrize` instead, so `module.weight` stays the effective weight for the BARRIER / point-wise preservers.

Upstream quirks kept on purpose. They're reproduced by the port and listed in `settings/ddpm/SEMU.md`:

- The rank is `searchsorted(cumvar, γ, side="right")`, which excludes the component that crosses γ (rank-1 gradients give r = 0).
- The "projection" is `G − (⟨G,W⟩/‖W‖)·W`, not `/‖W‖²`.
- README step 4 names a non-existent config and the wrong `--mode`.
