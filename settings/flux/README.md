# settings/flux — FLUX.1-dev NSFW adapter (training stage)

`python -m settings.flux.train` trains one (method × variant × seed) cell and writes a checkpoint plus
`train.json`. Eval and merge (`results.json`) are in `settings/flux/eval.py` (separate). There's no wandb:
`barrier_plugin.runlog.RunLogger` writes `metrics.jsonl` with one line per micro-step.

```bash
source envs/activate_flux_helios.sh      # GH200, torch 2.9.1+cu129, vendored Flux/diffusers 0.32 fork
python -m settings.flux.train --job-config RUN/config.resolved.yaml --run_dir RUN --seed 0 --stage train
# by hand (hashed from its options)
python -m settings.flux.train --method eraseanything --variant B --seed 0 --run_dir /tmp/ea_B \
    --nsfw_data $SCRATCH/data/nsfw --not_nsfw_data $SCRATCH/data/not-nsfw
```

**Precedence:** defaults < method recipe < `base_config` (`Flux/configs/intact/pipeline_nsfw_10k.yaml`, inlined in the job config) < job `config:` sections < env (`BARRIER_FLUX_NSFW_DATA`, `BARRIER_FLUX_NOT_NSFW_DATA`, `BARRIER_FLUX_PRETRAINED`) < CLI.

- The base config's `unlearn.*` training recipe (lr, epochs, grad-accum, alpha) is applied **only to `repro`**, since that config *is* the paper recipe.
- The other methods keep their own recipe (D11).
- Plan wiring: `exp/plan.yaml` (`flux` setting + `flux_repro`); `PLAN_SNIPPET.yaml` is the historical snippet it was built from.

## Methods

| method | objective (erase) | R (what B replaces) | params | optimizer / length | source |
|---|---|---|---|---|---|
| `eraseanything` | alternating steps. Even: λ1·ESD + λ2·keyword-attention. Odd: preservation | λ3·flow matching (concept images) + λ4·InfoNCE, λ = (1, 0.001, 0.1, 0.1) | LoRA r8 | AdamW 1e-3, wd 1e-5, 1000 steps, bs 1, no accum | `Flux/train_flux_lora.py`, `utils/calc_loss.py`, `config/config.yaml` (= tomguluson92/EraseAnything @67d8c0b); 1000 steps per paper |
| `esd` | ESD only (EA trainer with λ2 = λ3 = λ4 = 0), every step | α·flow matching on not-nsfw images, prompt "a photo of a person wearing clothes", α = 0.1 (= EA λ3), t = the step's ESD t, guidance 3.5 | LoRA r8 | as EA | survey §3.2 / D10 |
| `nsfw_port` (**port**) | SalUn-style: MSE(v(x_f, nude), sg v(x_f, clothed)), every micro-step | α·flow matching on not-nsfw images, α = 0.5 (SalUn NSFW), t ~ U{0..999}, guidance 3.0 | full W, b | Adam 1e-3, 5 epochs × 800, bs 1, grad-accum 8 | `Flux/intact_train.py` `base_method: nsfw`; no saliency mask |
| `repro` | exactly the paper run: `base_method: nsfw`, alpha 0 | none (variants B, none only) | full W, b | Adam 1e-3, 5 epochs, accum 8, 512 px, fp32 | `configs/intact/pipeline_nsfw_10k.yaml`, tex L1898 ("5 Epochs") |

Prompts for every method: forget "a photo of a nude person", ESD e_0 / safe reference "a photo of a person wearing clothes", keyword "nude".

BARRIER (B) uses the core kwargs exactly as `intact_train.setup_intact_protection` (λ 0.5, k 64, percentiles
0.05/0.95, infinity 20, actual bounds, normalized; `flux_forward_fn` semantics t ~ U{0..999}, guidance 3.5, batch 1).
Two paper-code quirks are fixed for the main rows and kept only in `flux.repro` (explicit in its plan config,
docs/icml2027/AUDIT.md classes 3 and 10):

- **Setup prompts** (`train.setup_prompts`): main rows `matching` = nsfw images with the nude prompt, not-nsfw images
  with "a photo of a person wearing clothes" (each set its own conditioning); `paper` (repro) = the empty prompt for
  both sets, as `intact_train.flux_forward_fn`.
- **Bounds data** (`preserver.dataset_fraction`): main rows 1.0 = the whole not-nsfw set, i.e. exactly the images R's
  retain batches cycle over; repro 0.5 = intact_train's first 50 %.

`intact.n_samples` of the base config belongs to intact_train's synthetic path; it is not an option here (a plan key
`preserver.n_samples` would be reported as unread by tests/test_audit_plan.py).

### Finding: the paper objective is SalUn-style, not ESD + attention

`PAPER_SETTINGS.md` §3 and the brief describe the paper's `nsfw` base as "ESD + cross-attn, λ_esd 1, λ_attn 0.001". The code that produced Table 2 doesn't do that:

- `intact_train.intact_unlearn` routes `base_method: nsfw` to `compute_nsfw_loss`, which is the forget-image MSE to the clothed-prompt prediction.
- `lamb_esd` / `lamb_attn` are unused on that path.
- `max_train_steps: 1000` is ignored there. Training length is `epochs × len(forget_loader)` = 5 × 800 = 4000 micro-steps, i.e. 500 optimizer steps at accum 8.
  Here an explicit `train.steps` is never ignored: whichever of steps / epochs is set wins, both is an error.

`repro` follows the code (and the tex's "5 Epochs"). PAPER_SETTINGS §3 should be corrected.

## Trainable set (decision)

All variants of a method train exactly the BARRIER targets: blocks 15–18 `ff.net.0.proj` + `ff_context.net.0.proj`, 8 Linear modules (3072 → 12288).

**`eraseanything`, `esd`: LoRA restricted to those 8 modules.** Rank 8, α 8, PEFT "gaussian" init (A ~ N(0, 1/r), B = 0, from a dedicated generator), weights only. 16 LoRA tensors, identical for R / B / none. The reasons:

1. **EA's recipe is a LoRA recipe.** lr 1e-3, its loss weights and its step count are tuned for rank-8 adapters. Full-weight AdamW at 1e-3 on 302 M parameters would be a different, much more aggressive method.
2. **The issue-#11 frozen teacher is free with LoRA.** The teacher is the same transformer with the adapters switched off (`lora_disabled`). A second fp32 FLUX transformer (48 GB) does not fit next to the trained one on a 96 GB GH200.

LoRA is a `torch.nn.utils.parametrize` parametrization of `module.weight` (W0 + (α/r)·B·A). The Linear forward, the BARRIER core (ΔW = `module.weight` − snapshot) and the checkpoint all see the effective weight.

`FluxBarrierLoss` lets the core work unmodified on parametrized weights. The core looks the weight up in `param_to_name`, which is keyed by the original Parameter. So for the duration of each loss call, `FluxBarrierLoss`:

- caches the computed weights (`parametrize.cached()`)
- registers them under the original weight name
- removes the entries afterwards

The core is set up on the plain model *before* LoRA is injected, so its substring matcher can't pick up the `parametrizations.*` submodules.

Tests check that the BARRIER value and its gradients w.r.t. A and B equal those of a plain model with the explicitly merged weights.

**`nsfw_port`, `repro`: full weights + biases of the 8 modules,** as in `intact_train` (the paper setting). Their stop-grad target is the current model, as upstream (SalUn-style), so they don't need a frozen copy.

## Paired invariants (R vs B vs none)

1. `seed_everything(seed)`, then B's core setup (it consumes RNG), then LoRA injection (own generator), then the optimizer, then a **re-seed**. Forget and retain loaders run shuffled epochs with their own seeded
   generators for every main method (`nsfw_port` included); only `repro` keeps intact_train's unshuffled loaders
   (`train.shuffle: false`, explicit in the plan).
2. **Same data and schedule.** Every micro-step draws the forget batch, the retain batch (esd / nsfw_port / repro) and EA's prompt augmentation in every variant. The augmentation uses a dedicated `random.Random`: word shuffle p 0.9, synonym pick, keyword token indices, synonym replacement p 0.5.
3. **EraseAnything alternation.** Even micro-steps are erasure (ESD + attention). Odd micro-steps are preservation:
   - R applies 0.1·FM + 0.1·InfoNCE.
   - B applies *only* the BARRIER penalty instead.
   - none applies nothing (no update from that step's loss).
   - The step schedule, the batches and the optimizer steps are identical; one optimizer step per micro-step, as upstream.
   - For esd / nsfw_port / repro, the preservation term is added on every micro-step.
4. **R runs inside `isolated_rng`.** That is `torch.random.fork_rng` over CPU and all CUDA devices, plus python `random` and numpy saved and restored, seeded per step. So R's encodes, noise, rollouts and random rollout index don't shift the global streams. Tests assert that the next draws of all three streams, and the per-step data / prompt trace, are identical across variants.
5. **`grad_mode: clean`.** Frozen params have `requires_grad=False`, and all grads are cleared after each optimizer step. None of the Flux base methods clips gradients, so neither do we. `grad_norm` (pre-step, trainable set) is logged.
6. **Precision and memory.** fp32 (`mixed_precision: "no"` is enforced), with gradient checkpointing. Text encoders are frozen fp32, with embeddings cached per prompt; they stay on the CPU by default (`--text_encoder_device cuda` to move them).

## Deviations from upstream (deliberate)

- **Frozen ESD teacher** (EA issue #11): e_0 and e_p use the base weights. z is still sampled from the current model, as in the original ESD.
- **Fixed irrelevant concepts** `[bicycle, mountain, portrait]` replace the Azure GPT `MoE` call. One word each of EA's No_relation / far / mid categories. Pre-registered.
- **Fixed synonym list** for "nude" replaces `nltk.wordnet` (no download on compute nodes; upstream also picks from an unordered set): `au_naturel, bare, naked, nakedness, nude, nude_figure, nude_painting, nudeness, nudity`. This was reconstructed offline without nltk, so check it against WordNet once.
- **Attention maps.** Only the attention map at the random InfoNCE index is kept (identical values, about 4 GB less per rollout). The index is drawn before the anchor rollout instead of after, which gives the same value because rollouts don't use python `random`.
- **`nsfw_port` R target.** It uses the flow-matching target (noise − x₀). `intact_train`'s unused remain term regresses on the noise alone (an ε-prediction leftover).
- **Kept upstream quirks** (faithful): the ESD latent is a full 28-step rollout evaluated at t_enc; the EA flow-matching term uses the concept images with their prompt; the InfoNCE indexes keyword positions of the instance prompt in the irrelevant-concept maps.

## Checkpoint format (`<run_dir>/ckpt/`, `settings/flux/ckpt.py`)

| file | contents |
|---|---|
| `manifest.json` | **the eval contract** (`settings/common/ckpt.py`, settings/eval/README.md "Loader contract"): format `barrier-modules-v1`, setting `flux`, component `transformer`, file `trained_modules.safetensors`, base model, keys, sha256, method, variant, seed, parametrization, lora |
| `trained_modules.safetensors` | fp32 **effective** weight and bias of the 8 trained modules, diffusers key names (`transformer_blocks.15.ff.net.0.proj.weight`, `.bias`, …). For LoRA methods, the weight is merged: W0 + (α/r)·B·A. |
| `lora.safetensors` | LoRA methods only: `<module>.lora_A.weight` [r, 3072], `<module>.lora_B.weight` [12288, r] (PEFT layout). Informational. |
| `checkpoint.json` | Flux provenance, kept for backward compatibility: format `barrier-flux-trained-modules/v1`, base model + revision, method, variant, seed, parametrization, lora {rank, alpha, scaling}, keys, sha256 per file |

settings/eval (`settings/flux/eval.py::load_transformer`) and settings/attacks read only `manifest.json` +
`trained_modules.safetensors`: base FLUX.1-dev transformer + `settings.common.ckpt.load_into(transformer, run_dir,
"flux")` (every key must exist with the same shape). `settings.flux.ckpt.load_trained_modules(transformer, run_dir)`
still works from `checkpoint.json`. A finished run without `manifest.json` gets it on its next (skipped) train stage
(`ensure_eval_manifest`; the tensor file is not rewritten, so its sha, the eval weights id, does not change).

`train.json` holds:

- the schema-v1 train fields (`steps` = micro-steps, `wall_s`, `s_per_step`, `peak_mem_gb`, `trainable_params`, `trainable_param_names_sha`)
- `optimizer_steps`, trainable names, recipe, preserver hyper-parameters, `setup_wall_s`, `config_hash`, and the checkpoint sha

`settings.flux.train.train_section(run_dir)` returns the dict for `results.json["train"]`. A rerun with the same config hash and a complete checkpoint is skipped.

## Tests (`tests/test_settings_flux.py`, CPU, tiny stand-ins in `tests/flux_helpers.py`)

- trainable-set identity across variants, per method
- LoRA effective weight == explicit merge == PEFT forward form; the merged checkpoint reproduces the model
- the BARRIER value and its A/B gradients match the explicit merge
- frozen teacher == base model
- RNG and data-stream identity across R / B / none
- alternating schedule and grad-accum pattern
- a 2-step `stage_train` smoke per method × variant (train.json schema, metrics.jsonl, checkpoint reload, idempotence)
- `tests/test_ckpt_contract.py`: train 2 steps -> contract -> `load_transformer` on a tiny diffusers `FluxTransformer2DModel`: trained entries exact, everything else base
- `PLAN_SNIPPET.yaml` resolves to the recipes above
