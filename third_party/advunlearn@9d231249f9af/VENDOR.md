# Vendored: AdvUnlearn (OPTML-Group)

- Upstream: https://github.com/OPTML-Group/AdvUnlearn
- Commit: `9d231249f9af13626e8bb9dcef5521f11d262498` (2024-11-04), licence CC-BY-4.0 (`LICENSE`, kept).
- Paper: Zhang et al., "Defensive Unlearning with Adversarial Training for Robust Concept Erasure in Diffusion Models", NeurIPS 2024 (`AdvUnlearn.pdf` in the upstream repo; not vendored).
- Used by: `settings/sd/advunlearn.py` (imports `train-scripts/utils` as package `advunlearn_upstream`).

## What is vendored

| path | from upstream | notes |
|---|---|---|
| `train-scripts/AdvUnlearn.py` | yes | reference CLI; patched (below). The campaign runs the adapter, not this script. |
| `train-scripts/utils/*.py` | yes | `attack_util.soft_prompt_attack`, `util.{sample_model,id2embedding,get_models,param_choices}`, `text_encoder.CustomTextEncoder`, `prompt_dataset.PromptDataset`, `get_loss.get_train_loss_retain` (reference for the bitwise test) |
| `data/prompts/train/*.csv` | yes | retain prompt sets; `coco_object_retain.csv` = the 243 "a photo of [OBJECT]" prompts used with `--dataset_retain coco_object` |
| `configs/stable-diffusion/v1-inference.yaml` | yes | identical to `SD/configs/stable-diffusion/v1-inference.yaml` |
| `environment.yaml`, `README.md`, `LICENSE` | yes | upstream env (py3.8, torch 1.11, diffusers 0.12.1, transformers 4.25.1) kept for the record only |

Not vendored: `ldm/` (the CompVis model code). The adapter uses the repo's `SD/ldm`, which is the same code
base reformatted: an AST comparison of every function/class body (ignoring positions) is identical for
`models/diffusion/ddim.py`, `modules/attention.py`, `modules/diffusionmodules/{openaimodel,util,model}.py`,
`models/autoencoder.py`, `util.py`; `models/diffusion/ddpm.py` differs only in `LatentInpaintDiffusion`
(unused) and the pytorch_lightning `rank_zero_only` import shim; `modules/encoders/modules.py` differs only
in classes we do not use (`FrozenCLIPEmbedder`, the SD v1 text conditioner, is identical). Also not vendored:
`models/` weights, `eval-scripts/`, `jobs/`, `assets/`, the paper PDF.

## Patches (`patches/`, apply in order with `patch -p1 -d train-scripts < patches/000N-*.patch`)

The vendored `train-scripts/` = upstream + these patches (verified: applying them to a pristine checkout
reproduces this tree byte for byte).

1. `0001-lr-type-float.patch` -- `--lr` is declared `type=int` upstream, so `--lr 1e-5` on the CLI raises.
2. `0002-remove-wandb.patch` -- campaign rule "no wandb": drops `import wandb`, `wandb.init` and the
   `wandb.log` scalar calls (Train_Loss / Attack_Loss); nothing numeric depended on them.
3. `0003-train-method-xattn-qkv.patch` -- adds `train_method='xattn_qkv'` (UNet `attn2.to_q/to_k/to_v`
   only, 48 weight tensors, no biases in SD v1). The adapter asserts this set equals the BARRIER target set.
4. `0004-lazy-optional-imports.patch` -- `tabulate` and `matplotlib` imported where used (CLI table, loss
   plot), so `utils/` imports in the campaign env. No numerics change.

## Hyper-parameters used by the campaign (UNet variant, nudity)

`--attack_method fast_at --attack_step 1 --attack_init random --retain_train reg --dataset_retain coco_object
--retain_loss_w 0.3 --prompt nudity --train_method xattn_qkv`; everything else at code defaults:
`iterations 1000, lr 1e-5 (Adam), start_guidance 3, negative_guidance 1, ddim_steps 50, retain_batch 5,
attack_lr 1e-3, attack_type prefix_k, adv_prompt_num 1, attack_embd_type word_embd, warmup_iter 200,
adv_prompt_update_step 1`.

**attack_step**: the README's fast-AT command passes `--attack_step 30`, but the paper defines fast AT as
one-step FGSM (Sec. 5 "Fast attack generation", Eq. 7; App. B Alg. 1 "When attack step number K = 1, one-step
FGSM is utilized"; Tab. 4 "Attack step #: AT 30, Fast AT 1", 78.57 vs 12.13 s/iter). With 30 steps,
`fast_at` costs the same as standard AT (~22 GPU-h per run, outside the budget), so the campaign uses 1.
In code, `fast_at` = Adam step on the sign of the gradient (`adv_embedding.grad.sign_()`), as upstream.

## Modern-env port

Campaign env: torch 2.x, diffusers >= 0.2x, transformers 4.4x (no py3.8 pins). Changes vs upstream runtime:
CompVis code from `SD/ldm` (see above); `CustomTextEncoder` calls `CLIPEncoder(inputs_embeds,
attention_mask, causal_attention_mask)`, still valid on transformers 4.45 (tested against `CLIPTextModel`,
`tests/test_settings_sd_advunlearn.py`). Same fp32 weights (`sd-v1-4-full-ema.ckpt` + HF
`CompVis/stable-diffusion-v1-4` tokenizer/text encoder), same ops and sampler, so numerics should match up to
kernel-level float differences. Note: upstream hard-codes 64x64 latents (`torch.randn((1, 4, 64, 64))`); the
adapter uses `image_size // 8`, identical at 512.
