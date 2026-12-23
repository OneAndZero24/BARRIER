# Pinned, not redistributed: CCE (NYU-DICE-Lab/circumventing-concept-erasure)

- Upstream: https://github.com/NYU-DICE-Lab/circumventing-concept-erasure
- Commit: `bb7034b7dfe30beeee73b5a61f50ed6938a4daf1` (2023-09-29).
- Licence: **none declared** (GitHub API licence: null). The code is therefore not committed here; only
  our patches are. `settings/attacks/fetch_vendor.sh` clones the pinned commit into `checkout/`
  (git-ignored) and applies `patches/`.
- Used by: `settings/attacks/cce.py` -> `accelerate launch checkout/esd/concept_inversion.py ...`
  (attacks env, `envs/attacks-x86_64.yml`: diffusers 0.21.1 >= the script's `check_min_version("0.17.0.dev0")`,
  accelerate 0.23.0 accepts its `project_dir=`; the paper run needed two shims only because it ran in the old
  `ldm` env with diffusers 0.14 / accelerate 0.18).

## Patches

1. `0001-remove-wandb.patch` -- campaign rule: no wandb (drops the optional import and validation logging;
   `--report_to wandb` raises). We pass `--report_to tensorboard`, as the paper run did.

## SD base (D28): no patch needed

`esd/concept_inversion.py` loads the text encoder, VAE, UNet and noise scheduler only from
`--pretrained_model_name_or_path` (and the saved full pipeline from the same path); `settings/attacks/cce.py`
passes the converted `sd-v1-4-full-ema.ckpt` dir (non-EMA UNet, settings/eval/base_model.py; also exported as
`BARRIER_SD_BASE_DIR`), never the HF `CompVis/stable-diffusion-v1-4` id. Checked at bb7034b7: the only other
`from_pretrained` is `CLIPTokenizer.from_pretrained(--tokenizer_name)` = `openai/clip-vit-large-patch14` (no
weights; the same tokenizer the converted dir holds).

## Why `esd/` and not `uce/`

The two `concept_inversion.py` files differ only in the name of the UNet-checkpoint flag (`--esd_checkpoint`
vs `--ac_checkpoint`, both `unet.load_state_dict(torch.load(path))`). The paper's Table 3 run used `uce/`
**without** a checkpoint flag, i.e. it inverted and generated with the base SD v1.4 UNet (see
settings/attacks/README.md). We use `esd/` with `--esd_checkpoint <target full diffusers UNet>` for the
`stereo` protocol and without it for `paper_legacy`.
