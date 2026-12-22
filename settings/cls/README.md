# settings/cls: CIFAR-100 ResNet-18 neighbour experiment

`python -m settings.cls.run`; see the module docstring for the command lines and
`PREREGISTERED.md` for the forget class, neighbours and metrics. Paths: `--base_ckpt` /
`BARRIER_CLS_BASE_CKPT`, `--data_path` / `BARRIER_CLS_DATA` (CIFAR-100, torchvision layout).

## Base model (`--stage base`, run once)

This is the recipe of `Classification/main_train.py` with its `arg_parser` defaults, as launched by
`Classification/scripts/slurm_train_base_cls.sh` (the SalUn protocol), applied to CIFAR-100:

- ResNet-18 from `Classification/models/ResNet.py` (CIFAR stem: 3x3 conv1, no max-pool) with the CIFAR-100
  normalisation layer of `utils.setup_model_dataset`.
- Data: `Classification/dataset.cifar100_dataloaders`, 45k train / 5k val (10% per class, `RandomState(1)`),
  RandomCrop(32, pad 4) + horizontal flip, 10k test.
- SGD lr 0.1, momentum 0.9, wd 5e-4, batch 256, 182 epochs, MultiStepLR at 91/136 (×0.1), seed 1.
- Output: `{state_dict, recipe, test_acc, history}` at `--base_ckpt`, plus `<base_ckpt>.json`. The run resumes
  from `<base_ckpt>.partial` after preemption.

## Unlearning runs

Every run uses split seed 1, so forget and retain are exactly the base model's training images.
Classification's pipeline re-split with the unlearning seed, so its "retain" set overlapped the base
model's validation images. Methods: `rl` (cross-entropy to uniform random labels on the forget batch,
as in `Classification/pipeline.run_intact_unlearn`) and `salun` (rl plus the `generate_mask` saliency mask,
global ratio 0.5, restricted to the trainable set). Variants: R (α · CE on a retain batch), B (core
`UnlearnIntervalProtection` with the kwargs of `run_intact_unlearn`), P, none.

The paired invariants are tested in `tests/test_settings_cls.py`: with zero weight, R, B and none are
bit-identical.
- Same trainable set: `fc`, resolved by the core matcher.
- RE-SEED after the preserver setup and the mask.
- A retain batch is drawn at every step in every variant.
- R's forward runs in `fork_rng`.
- `grad_mode: clean`: all grads cleared every step. Classification does no clipping.
- **`bn_mode: eval`**: the backbone is frozen, so BatchNorm uses its running stats during unlearning. Classification
  used `model.train()`. Under that setting the BN buffers drift with the forget batches, and R's extra retain forward
  would change the model through BN alone, which breaks the pairing. `--bn_mode train` restores the old behaviour for
  diagnostics.
