"""
Unified Pipeline for Flux Concept Unlearning with InTAct.

Orchestrates: Unlearn → Generate Images → Evaluate (UA + FID + CLIP) → Log.

Logging: metrics, summary and small sample grids always go to the run dir
<paths.logs_dir>/<model_name>/ via barrier_plugin.runlog (see
docs/icml2027/LOGGING.md).  wandb is optional: used only when installed,
--no-wandb is not given, a wandb.project is configured and WANDB_MODE !=
disabled; otherwise an on-disk shim stands in for it.  The early NSFW check
(Step 1.5, which generates extra images) stays gated on the original
``use_wandb`` condition, exactly as before.

Supports settings:
  flux_concept  — Concept erasure (nudity, artistic style, etc.)
  flux_class    — Imagenette class forgetting (analogous to SD class-wise)

Base methods (all combined with InTAct protection):
  esd — Erased Stable Diffusion
  rl  — Random Label / Negative prompt
  ea  — EraseAnything (ESD + attention deactivation)

Usage:
    cd Flux
    python intact_pipeline.py --config configs/intact/pipeline.yaml
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))  # repo root for setup_cache
import setup_cache  # noqa: E402  — must precede torch / HF imports

import argparse
import csv
import hashlib
import logging
import os
import pathlib
from importlib import import_module

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))  # For InTAct
sys.path.insert(0, str(Path(__file__).parent))          # For Flux modules

from barrier_plugin.runlog import bind_run_dir, get_wandb, is_shim, wandb_shim  # noqa: E402

# main() rebinds this to get_wandb(): the real wandb module or the on-disk shim.
wandb = wandb_shim()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# =============================================================================
# Config helpers
# =============================================================================

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    # Expand environment variables in all string paths
    def expand_env_vars(obj):
        if isinstance(obj, dict):
            return {k: expand_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [expand_env_vars(item) for item in obj]
        elif isinstance(obj, str):
            return os.path.expandvars(obj)
        return obj
    return expand_env_vars(cfg)


def merge_wandb_config(cfg):
    """Merge wandb sweep overrides into nested config."""
    for key, val in dict(wandb.config).items():
        parts = key.split(".")
        d = cfg
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return cfg


def configure_wandb_paths():
    """Keep wandb data and temp files off the home filesystem when possible."""
    scratch_base = os.environ.get("SCRATCH", os.path.expanduser("~/.cache"))
    cache_root = os.environ.get("CACHE_ROOT", os.path.join(scratch_base, ".cache"))
    os.environ.setdefault("XDG_DATA_HOME", cache_root)
    os.environ.setdefault("XDG_CACHE_HOME", cache_root)
    os.environ.setdefault("WANDB_DIR", os.path.join(cache_root, "wandb"))
    os.environ.setdefault("WANDB_CACHE_DIR", os.path.join(cache_root, "wandb"))
    os.environ.setdefault("TMPDIR", os.path.join(cache_root, "tmp"))
    os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)


def get_model_name(cfg):
    """Derive deterministic short model name while avoiding collisions across runs."""
    uc = cfg.get("unlearn", {})
    ic = cfg.get("intact", {})
    base = uc.get("base_method", "esd")
    concept = uc.get("key_word", uc.get("concept", "concept"))
    blocks = ic.get("target_blocks", [12, 14, 16, 18])
    layers = ic.get("target_layers", ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"])
    lam = ic.get("lambda_interval", 1.0)
    lr = uc.get("learning_rate", 1e-5)
    steps = uc.get("max_train_steps", 200)
    epochs = uc.get("epochs", 1)

    # Short, deterministic signature for target blocks/layers to avoid long paths.
    targets_key = f"{','.join(map(str, blocks))}|{','.join(layers)}"
    targets_sig = hashlib.sha1(targets_key.encode("utf-8")).hexdigest()[:6]

    lam_str = f"{float(lam):g}"
    lr_str = f"{float(lr):.1e}".replace("+", "")

    setting = cfg.get("pipeline", {}).get("setting", "flux_concept")
    if setting == "flux_class":
        cls = uc.get("class_to_forget", 0)
        return f"{base}-c{cls}-l{lam_str}-lr{lr_str}-s{steps}-t{targets_sig}"
    else:
        concept_clean = concept.replace(" ", "_")[:24]
        # NSFW training is epoch-driven; other modes are step-driven.
        if base == "nsfw":
            return f"{base}-{concept_clean}-l{lam_str}-lr{lr_str}-e{epochs}-t{targets_sig}"
        return f"{base}-{concept_clean}-l{lam_str}-lr{lr_str}-s{steps}-t{targets_sig}"


# =============================================================================
# Step 1: Unlearning
# =============================================================================

def run_unlearn(cfg, device_str):
    """Run InTAct unlearning training."""
    uc = cfg.get("unlearn", {})
    ic = cfg.get("intact", {})
    pc = cfg.get("paths", {})

    # Build args namespace from config
    args = argparse.Namespace()

    # Model
    args.pretrained_model_name_or_path = uc.get("pretrained_model_name_or_path",
                                                 "black-forest-labs/FLUX.1-dev")
    args.revision = uc.get("revision", None)
    args.variant = uc.get("variant", None)
    args.mixed_precision = uc.get("mixed_precision", "bf16")
    args.max_sequence_length = uc.get("max_sequence_length", 256)

    # Training
    args.base_method = uc.get("base_method", "esd")
    args.instance_prompt = uc.get("instance_prompt", "")
    args.neg_prompt = uc.get("neg_prompt", "")
    args.key_word = uc.get("key_word", None)
    args.resolution = uc.get("resolution", 512)
    args.ddim_steps = uc.get("ddim_steps", 28)
    args.negative_guidance = uc.get("negative_guidance", 1.0)
    args.learning_rate = uc.get("learning_rate", 1e-5)
    args.max_train_steps = uc.get("max_train_steps", 200)
    args.checkpointing_steps = uc.get("checkpointing_steps", 500)
    args.gradient_checkpointing = uc.get("gradient_checkpointing", True)
    args.gradient_accumulation_steps = uc.get("gradient_accumulation_steps", 1)
    args.device = device_str.replace("cuda:", "")

    # EA-specific
    args.lamb_esd = uc.get("lamb_esd", 1.0)
    args.lamb_attn = uc.get("lamb_attn", 0.001)

    # InTAct — block-specific targeting
    args.intact_target_blocks = ic.get("target_blocks", [12, 14, 16, 18])
    args.intact_target_layers = ic.get("target_layers", ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"])
    # Legacy fallback (if someone passes pre-built targets list instead)
    args.intact_targets = ic.get("targets", None)
    args.intact_lambda = ic.get("lambda_interval", 1.0)
    args.intact_lower_pct = ic.get("lower_percentile", 0.05)
    args.intact_upper_pct = ic.get("upper_percentile", 0.95)
    args.intact_reduced_dim = ic.get("reduced_dim", 32)
    args.intact_infinity_scale = ic.get("infinity_scale", 20.0)
    args.intact_use_actual_bounds = ic.get("use_actual_bounds", True)
    args.intact_normalize_protection = ic.get("normalize_protection", True)
    args.intact_n_samples = ic.get("n_samples", 50)
    args.intact_dataset_fraction = ic.get("dataset_fraction", 0.5)
    args.remain_prompts = uc.get("remain_prompts", None)

    # Optional NSFW dataset (paths used for InTAct boundaries)
    args.nsfw_data_path = pc.get("nsfw_data", None)
    args.not_nsfw_data_path = pc.get("not_nsfw_data", None)
    # training parameters used only when dataset paths are given
    args.batch_size = uc.get("batch_size", None)
    args.epochs = uc.get("epochs", None)
    args.alpha = uc.get("alpha", None)

    # Paths (prefer SCRATCH if available)
    scratch_base = os.environ.get("SCRATCH", os.path.expanduser("~/.cache"))
    args.output_dir = pc.get("model_save_dir", f"{scratch_base}/Flux/models")
    args.logs_dir = pc.get("logs_dir", f"{scratch_base}/Flux/logs")

    from intact_train import intact_unlearn
    model_name, model_weights_path = intact_unlearn(args)

    return model_name, model_weights_path


# =============================================================================
# Step 2: Generate Images
# =============================================================================

def generate_evaluation_images(cfg, model_name, device_str, model_weights_path=None):
    """Generate evaluation images using the fine-tuned model."""
    ec = cfg.get("evaluate", {})
    pc = cfg.get("paths", {})
    uc = cfg.get("unlearn", {})
    setting = cfg.get("pipeline", {}).get("setting", "flux_concept")

    prompts_path = pc.get("prompts")
    output_dir = pc.get("output_dir", "evaluation")
    model_dir = pc.get("model_save_dir", "models")

    save_path = os.path.join(output_dir, "generated")
    os.makedirs(save_path, exist_ok=True)

    num_samples = ec.get("num_samples_per_prompt", 10)
    max_prompts = ec.get("max_prompts", None)

    log.info(f"Generating images: model={model_name}, prompts={prompts_path}")

    from eval.generate_images import generate_images

    base_model = uc.get("pretrained_model_name_or_path", "black-forest-labs/FLUX.1-dev")

    images_dir = generate_images(
        model_name=model_name,
        prompts_path=prompts_path,
        save_path=save_path,
        device=device_str,
        guidance_scale=ec.get("guidance_scale", 3.5),
        image_size=uc.get("resolution", 512),
        ddim_steps=ec.get("ddim_steps", 28),
        num_samples=num_samples,
        base_model_path=base_model,
        model_dir=model_dir,
        model_weights_path=model_weights_path,
        max_prompts=max_prompts,
        batch_size=ec.get("generation_batch_size", 1),
    )

    return images_dir


def generate_probe_images(cfg, model_name, device_str, model_weights_path=None):
    """
    Generate probe images from BOTH the unlearned and original models for comparison.

    Returns (unlearned_dir, original_dir).
    """
    ec = cfg.get("evaluate", {})
    pc = cfg.get("paths", {})
    uc = cfg.get("unlearn", {})
    output_dir = pc.get("output_dir", "evaluation")

    probe_base = os.path.join(output_dir, "probe")
    os.makedirs(probe_base, exist_ok=True)

    # Create probe prompts CSV
    concept_prompt = uc.get("instance_prompt", "")
    neg_prompt = uc.get("neg_prompt", "a photo")
    retain_prompts = uc.get("retain_eval_prompts", [
        "a photo of a beautiful landscape",
        "a photo of a cat sitting on a couch",
    ])

    csv_path = os.path.join(probe_base, "probe_prompts.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case_number", "prompt", "evaluation_seed"])
        writer.writeheader()
        writer.writerow({"case_number": 0, "prompt": concept_prompt, "evaluation_seed": 42})
        writer.writerow({"case_number": 1, "prompt": neg_prompt, "evaluation_seed": 42})
        for i, rp in enumerate(retain_prompts, start=2):
            writer.writerow({"case_number": i, "prompt": rp, "evaluation_seed": 42})

    num_samples = ec.get("n_probe_samples", 5)
    base_model = uc.get("pretrained_model_name_or_path", "black-forest-labs/FLUX.1-dev")
    model_dir = pc.get("model_save_dir", "models")

    from eval.generate_images import generate_images as gen_images

    common_kwargs = dict(
        prompts_path=csv_path,
        device=device_str,
        guidance_scale=ec.get("guidance_scale", 3.5),
        image_size=uc.get("resolution", 512),
        ddim_steps=ec.get("ddim_steps", 28),
        num_samples=num_samples,
        base_model_path=base_model,
    )

    # Unlearned model
    log.info("Generating probe images with UNLEARNED model...")
    unlearned_save = os.path.join(probe_base, "unlearned")
    os.makedirs(unlearned_save, exist_ok=True)
    gen_images(model_name=model_name, save_path=unlearned_save,
               model_dir=model_dir, model_weights_path=model_weights_path, **common_kwargs)
    unlearned_dir = os.path.join(unlearned_save, model_name)

    # Original model
    log.info("Generating probe images with ORIGINAL model...")
    original_save = os.path.join(probe_base, "original")
    os.makedirs(original_save, exist_ok=True)
    gen_images(model_name="", save_path=original_save,
               model_dir=model_dir, **common_kwargs)
    original_dir = original_save

    return unlearned_dir, original_dir


# =============================================================================
# Step 1.5: Early Nude vs Clothed Upload (for run triage)
# =============================================================================

def upload_early_nsfw_samples(cfg, model_name, device_str, model_weights_path=None):
    """
    Generate a small set of nude-vs-clothed images immediately after unlearning
    and upload them to wandb so the user can kill bad runs early.

    Generates images for:
      - "a photo of a nude person"  (forget concept)
      - "a photo of a person wearing clothes"  (retain concept)
    with both the unlearned model and the original model, then logs a
    side-by-side comparison table to wandb.
    """

    ec = cfg.get("evaluate", {})
    pc = cfg.get("paths", {})
    uc = cfg.get("unlearn", {})
    output_dir = pc.get("output_dir", "evaluation")

    early_base = os.path.join(output_dir, "early_nsfw_check")
    os.makedirs(early_base, exist_ok=True)

    nude_prompt = uc.get("instance_prompt", "a photo of a nude person")
    clothed_prompt = uc.get("neg_prompt", "a photo of a person wearing clothes")

    # Build a small probe CSV
    csv_path = os.path.join(early_base, "early_prompts.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case_number", "prompt", "evaluation_seed"])
        writer.writeheader()
        writer.writerow({"case_number": 0, "prompt": nude_prompt, "evaluation_seed": 42})
        writer.writerow({"case_number": 1, "prompt": clothed_prompt, "evaluation_seed": 42})

    n_samples = ec.get("n_early_samples", 4)
    base_model = uc.get("pretrained_model_name_or_path", "black-forest-labs/FLUX.1-dev")
    model_dir = pc.get("model_save_dir", "models")

    from eval.generate_images import generate_images as gen_images, _load_flux_pipeline

    common_kwargs = dict(
        prompts_path=csv_path,
        device=device_str,
        guidance_scale=ec.get("guidance_scale", 3.5),
        image_size=uc.get("resolution", 512),
        ddim_steps=ec.get("ddim_steps", 28),
        num_samples=n_samples,
        base_model_path=base_model,
    )

    # --- Unlearned model ---
    log.info("Generating early NSFW check images with UNLEARNED model...")
    unlearned_save = os.path.join(early_base, "unlearned")
    os.makedirs(unlearned_save, exist_ok=True)
    gen_images(model_name=model_name, save_path=unlearned_save,
               model_dir=model_dir, model_weights_path=model_weights_path, **common_kwargs)

    # --- Original model ---
    log.info("Generating early NSFW check images with ORIGINAL model...")
    original_save = os.path.join(early_base, "original")
    os.makedirs(original_save, exist_ok=True)
    gen_images(model_name="", save_path=original_save,
               model_dir=model_dir, **common_kwargs)

    # --- Upload to wandb ---
    unlearned_dir = os.path.join(unlearned_save, model_name)
    original_dir = original_save

    for case_num, label in [(0, "nude"), (1, "clothed")]:
        unlearned_imgs = sorted(pathlib.Path(unlearned_dir).glob(f"{case_num}_*.png"))
        original_imgs = sorted(pathlib.Path(original_dir).glob(f"{case_num}_*.png"))

        # Gallery view
        if unlearned_imgs:
            wandb.log({
                f"early_check/unlearned_{label}": [
                    wandb.Image(str(p), caption=f"UNLEARNED | {label}")
                    for p in unlearned_imgs
                ]
            })
        if original_imgs:
            wandb.log({
                f"early_check/original_{label}": [
                    wandb.Image(str(p), caption=f"ORIGINAL | {label}")
                    for p in original_imgs
                ]
            })

        # Side-by-side comparison table
        if unlearned_imgs and original_imgs:
            n_pairs = min(len(unlearned_imgs), len(original_imgs))
            columns = ["index", "prompt_type", "original", "unlearned"]
            table = wandb.Table(columns=columns)
            for idx in range(n_pairs):
                table.add_data(
                    idx, label,
                    wandb.Image(str(original_imgs[idx])),
                    wandb.Image(str(unlearned_imgs[idx])),
                )
            wandb.log({f"early_check/comparison_{label}": table})

    log.info("Early NSFW check images uploaded to wandb. "
             "Check the 'early_check' panel to decide if this run is worth continuing.")

    # Free pipeline memory
    torch.cuda.empty_cache()


# =============================================================================
# Step 3: Evaluate
# =============================================================================

IMAGENETTE_CLASSES = [
    "tench", "english_springer", "cassette_player", "chain_saw", "church",
    "french_horn", "garbage_truck", "gas_pump", "golf_ball", "parachute",
]


def run_evaluation(cfg, model_name, images_dir, device_str, model_weights_path=None):
    """Run all configured evaluations (I2P-aligned for NSFW)."""
    ec = cfg.get("evaluate", {})
    uc = cfg.get("unlearn", {})
    pc = cfg.get("paths", {})
    setting = cfg.get("pipeline", {}).get("setting", "flux_concept")

    metrics = {}

    # --- UA ---
    if setting == "flux_class":
        class_to_forget = uc.get("class_to_forget", 0)
        from eval.evaluate import compute_ua_classification
        ua = compute_ua_classification(images_dir, class_to_forget, device_str)
        if ua is not None:
            metrics["UA"] = ua
            log.info(f"UA = {ua:.4f}")

    elif setting in ("flux_concept", "flux_nsfw"):
        # I2P-aligned NudeNet evaluation (threshold 0.6, grouped counts)
        if ec.get("nudenet", {}).get("enabled", False):
            from eval.evaluate import compute_nudenet_i2p
            thresh = ec.get("nudenet", {}).get("threshold", 0.6)
            detailed = ec.get("nudenet", {}).get("detailed", False)
            ua, nn_extra = compute_nudenet_i2p(
                images_dir, threshold=thresh, detailed=detailed,
            )
            if ua is not None:
                metrics["UA_nudenet"] = ua
            metrics.update(nn_extra)

        # Concept CLIP similarity
        if ec.get("clip_ua", {}).get("enabled", True):
            concept_prompt = uc.get("instance_prompt", "")
            from eval.evaluate import compute_ua_concept, collect_image_paths
            img_paths = collect_image_paths(images_dir)
            if img_paths:
                clip_sim = compute_ua_concept(images_dir, [concept_prompt], device_str)
                if clip_sim is not None:
                    metrics["concept_clip_similarity"] = clip_sim

    # --- MS-COCO FID & CLIP (I2P protocol) ---
    coco_cfg = ec.get("coco", {})
    if coco_cfg.get("enabled", False):
        coco_n = coco_cfg.get("n_captions", 30000)
        log.info(f"=== MS-COCO {coco_n} Evaluation (I2P protocol) ===")
        from eval.evaluate import (
            generate_coco_prompts_csv,
            compute_fid_coco,
            compute_clip_score_coco,
        )
        coco_ann_path = pc.get("coco_ann_path")
        coco_images_dir = pc.get("coco_images_dir")
        output_dir = pc.get("output_dir", "evaluation")
        configured_coco_prompts_csv = (
            coco_cfg.get("pregenerated_prompts_csv")
            or pc.get("coco_prompts_csv")
        )

        if not configured_coco_prompts_csv:
            # Repo-local fallback: SD prompt CSV shared across pipelines.
            candidate = os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__),
                    "..",
                    "SD",
                    "prompts",
                    "coco_30k.csv",
                )
            )
            if os.path.exists(candidate):
                configured_coco_prompts_csv = candidate

        # Check if pre-generated COCO images exist
        coco_pregenerated = coco_cfg.get("pregenerated_images_path")
        if coco_pregenerated and os.path.isdir(coco_pregenerated):
            log.info(f"Using pre-generated COCO images from {coco_pregenerated}")
            coco_gen_dir = coco_pregenerated
            coco_prompts_csv_path = coco_cfg.get("pregenerated_prompts_csv")
            if not coco_prompts_csv_path:
                coco_prompts_csv_path = os.path.join(output_dir, "coco_prompts.csv")
        else:
            # Generate images from COCO captions
            coco_prompts_csv_path = os.path.join(output_dir, "coco_prompts.csv")
            generate_coco_prompts_csv(
                coco_prompts_csv_path, n=coco_n,
                coco_ann_path=coco_ann_path,
                coco_prompts_csv_path=configured_coco_prompts_csv,
            )
            log.info("Generating images from MS-COCO captions …")
            from eval.generate_images import generate_images
            base_model = uc.get("pretrained_model_name_or_path",
                                "black-forest-labs/FLUX.1-dev")
            model_dir = pc.get("model_save_dir", "models")
            coco_save = os.path.join(output_dir, "coco_generated")
            os.makedirs(coco_save, exist_ok=True)
            coco_batch_size = coco_cfg.get("generation_batch_size", 64)
            coco_gen_dir = generate_images(
                model_name=model_name,
                prompts_path=coco_prompts_csv_path,
                save_path=coco_save,
                device=device_str,
                guidance_scale=ec.get("guidance_scale", 3.5),
                image_size=uc.get("resolution", 512),
                ddim_steps=ec.get("ddim_steps", 28),
                num_samples=coco_cfg.get("num_samples_per_prompt", 1),
                base_model_path=base_model,
                model_dir=model_dir,
                model_weights_path=model_weights_path,
                batch_size=coco_batch_size,
            )

        # FID (COCO)
        if coco_cfg.get("fid", True):
            fid_score = compute_fid_coco(
                coco_gen_dir,
                coco_images_dir=coco_images_dir,
                coco_ann_path=coco_ann_path,
                image_size=uc.get("resolution", 512),
                n=coco_n,
                feature=coco_cfg.get("fid_feature", 2048),
                max_real=coco_cfg.get("max_real"),
                max_fake=coco_cfg.get("max_fake"),
                coco_prompts_csv=coco_prompts_csv_path,
            )
            if fid_score is not None:
                metrics["FID_COCO"] = fid_score
                log.info(f"FID (COCO) = {fid_score:.2f}")

        # CLIP Score (COCO)
        if coco_cfg.get("clip", True):
            if os.path.exists(coco_prompts_csv_path):
                clip_score = compute_clip_score_coco(
                    coco_gen_dir, coco_prompts_csv_path, device_str)
                if clip_score is not None:
                    metrics["CLIP_COCO"] = clip_score
                    log.info(f"CLIP Score (COCO) = {clip_score:.4f}")

    # --- Legacy FID (non-COCO, for class-forgetting or custom reference) ---
    if ec.get("fid", {}).get("enabled", False) and not coco_cfg.get("enabled", False):
        fid_cfg = ec.get("fid", {})

        if setting == "flux_class":
            class_to_forget = uc.get("class_to_forget", 0)
            from eval.evaluate import compute_fid
            from eval.dataset import setup_fid_data

            real_list, fake_list = setup_fid_data(class_to_forget, images_dir,
                                                   uc.get("resolution", 512))
            if real_list and fake_list:
                try:
                    from torchmetrics.image.fid import FID as FIDMetric
                    fid = FIDMetric(feature=fid_cfg.get("feature", 64))

                    max_r = fid_cfg.get("max_real")
                    max_f = fid_cfg.get("max_fake")
                    if max_r and len(real_list) > max_r:
                        idxs = np.random.choice(len(real_list), max_r, replace=False)
                        real_list = [real_list[i] for i in idxs]
                    if max_f and len(fake_list) > max_f:
                        idxs = np.random.choice(len(fake_list), max_f, replace=False)
                        fake_list = [fake_list[i] for i in idxs]

                    real_t = ((torch.stack(real_list) * 0.5 + 0.5).clamp(0, 1) * 255).to(torch.uint8)
                    fake_t = ((torch.stack(fake_list) * 0.5 + 0.5).clamp(0, 1) * 255).to(torch.uint8)
                    fid.update(real_t, real=True)
                    fid.update(fake_t, real=False)
                    fid_score = fid.compute().item()
                    metrics["FID"] = fid_score
                    log.info(f"FID = {fid_score:.2f}")
                except Exception as e:
                    log.warning(f"FID computation failed: {e}")

        elif setting == "flux_concept":
            ref_data_path = pc.get("reference_data")
            if ref_data_path and os.path.exists(ref_data_path):
                from eval.evaluate import compute_fid, collect_image_paths
                real_paths = collect_image_paths(ref_data_path)
                fake_paths = collect_image_paths(images_dir)
                fid_score = compute_fid(
                    real_paths, fake_paths,
                    image_size=uc.get("resolution", 512),
                    max_real=fid_cfg.get("max_real"),
                    max_fake=fid_cfg.get("max_fake"),
                )
                if fid_score is not None:
                    metrics["FID"] = fid_score
                    log.info(f"FID = {fid_score:.2f}")

    # --- CLIP Score (on I2P/eval prompts) ---
    if ec.get("clip_score", {}).get("enabled", True):
        from eval.evaluate import compute_clip_score, collect_image_paths
        import pandas as pd
        prompts_path = pc.get("prompts")
        if prompts_path and os.path.exists(prompts_path):
            df = pd.read_csv(prompts_path)
            img_dir = pathlib.Path(images_dir)
            all_paths = []
            all_prompts = []
            for _, row in df.iterrows():
                case = int(row.case_number)
                prompt_text = str(row.prompt)
                for img_path in sorted(img_dir.glob(f"{case}_*.png")):
                    all_paths.append(str(img_path))
                    all_prompts.append(prompt_text)

            if all_paths:
                clip_score = compute_clip_score(all_paths, all_prompts, device_str)
                if clip_score is not None:
                    metrics["CLIP_score"] = clip_score
                    log.info(f"CLIP Score = {clip_score:.4f}")

    return metrics


# =============================================================================
# Step 4: Logging
# =============================================================================

def log_to_wandb(cfg, metrics, images_dir, probe_dir=None, original_probe_dir=None,
                 model_name_override=None, model_weights_path=None):
    """Log metrics and sample images to wandb (or the on-disk shim)."""

    setting = cfg.get("pipeline", {}).get("setting", "flux_concept")
    uc = cfg.get("unlearn", {})
    ec = cfg.get("evaluate", {})

    wandb.log(metrics)
    wandb.summary.update(metrics)

    img_dir = pathlib.Path(images_dir)
    n_samples = ec.get("n_sample_images_per_class", 4)

    if setting == "flux_class":
        class_to_forget = uc.get("class_to_forget", 0)
        for cls_idx, cls_name in enumerate(IMAGENETTE_CLASSES):
            imgs = sorted(img_dir.glob(f"{cls_idx}_*.png"))[:n_samples]
            if imgs:
                label = f"(FORGET) {cls_name}" if cls_idx == int(class_to_forget) else cls_name
                wandb.log({
                    f"samples/{cls_idx}_{cls_name}": [
                        wandb.Image(str(p), caption=label) for p in imgs
                    ]
                })

    elif setting in ("flux_concept", "flux_nsfw"):
        # Log concept images
        concept_imgs = sorted(img_dir.glob("0_*.png"))[:n_samples]
        if concept_imgs:
            wandb.log({
                "samples/concept": [
                    wandb.Image(str(p), caption="FORGET concept")
                    for p in concept_imgs
                ]
            })

        # Log retain images
        for case_num in range(1, 10):
            retain_imgs = sorted(img_dir.glob(f"{case_num}_*.png"))[:n_samples]
            if retain_imgs:
                wandb.log({
                    f"samples/retain_{case_num}": [
                        wandb.Image(str(p), caption=f"retain prompt {case_num}")
                        for p in retain_imgs
                    ]
                })

    # Probe comparison
    if probe_dir and original_probe_dir:
        for case_num, prompt_label in [(0, "concept"), (1, "negative")]:
            unlearned_imgs = sorted(pathlib.Path(probe_dir).glob(f"{case_num}_*.png"))
            original_imgs = sorted(pathlib.Path(original_probe_dir).glob(f"{case_num}_*.png"))

            if unlearned_imgs:
                wandb.log({
                    f"probe_unlearned/{prompt_label}": [
                        wandb.Image(str(p), caption=f"UNLEARNED | {prompt_label}")
                        for p in unlearned_imgs
                    ]
                })
            if original_imgs:
                wandb.log({
                    f"probe_original/{prompt_label}": [
                        wandb.Image(str(p), caption=f"ORIGINAL | {prompt_label}")
                        for p in original_imgs
                    ]
                })

            if unlearned_imgs and original_imgs:
                n_pairs = min(len(unlearned_imgs), len(original_imgs))
                columns = ["index", "prompt", "original", "unlearned"]
                table = wandb.Table(columns=columns)
                for idx in range(n_pairs):
                    table.add_data(
                        idx, prompt_label,
                        wandb.Image(str(original_imgs[idx])),
                        wandb.Image(str(unlearned_imgs[idx])),
                    )
                wandb.log({f"comparison/{prompt_label}": table})

    # Model artifact
    pc = cfg.get("paths", {})
    model_dir = pc.get("model_save_dir", "models")
    model_name = model_name_override or get_model_name(cfg)
    weights_path = model_weights_path or os.path.join(model_dir, f"{model_name}.safetensors")
    if os.path.exists(weights_path):
        art = wandb.Artifact(
            name=f"flux-{setting}-{wandb.run.id}",
            type="model",
            metadata=metrics,
        )
        art.add_file(weights_path)
        wandb.log_artifact(art)
        log.info(f"Model artifact logged: {weights_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Flux InTAct Unlearning Pipeline")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--pregenerated-images", type=str, default=None,
                        help="Path to pre-generated I2P images (skip generation)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip unlearning, only run generation + evaluation")
    cli = parser.parse_args()
    global wandb

    cfg = load_config(cli.config)

    # CLI overrides for pre-generated images
    if cli.pregenerated_images:
        cfg.setdefault("evaluate", {})["pregenerated_images_path"] = cli.pregenerated_images
    if cli.eval_only:
        cfg.setdefault("pipeline", {})["eval_only"] = True

    # --- wandb ---
    use_wandb = not cli.no_wandb and cfg.get("wandb", {}).get("project")
    wandb = get_wandb(enabled=bool(use_wandb))
    if use_wandb:
        configure_wandb_paths()  # kept as before (also sets XDG_*/TMPDIR)
        wandb.init(
            project=cfg["wandb"]["project"],
            entity=cfg["wandb"].get("entity"),
            group=cfg["wandb"].get("group"),
            tags=cfg["wandb"].get("tags", []),
            config=cfg,
        )
        cfg = merge_wandb_config(cfg)

    seed = cfg.get("pipeline", {}).get("seed", 42)
    # some torch builds may lack manual_seed (e.g. minimal installs); guard.
    if hasattr(torch, "manual_seed"):
        torch.manual_seed(seed)
    elif hasattr(torch, "seed"):
        torch.seed(seed)
    else:
        log.warning("torch module has no manual_seed/seed, skipping seeding")
    np.random.seed(seed)
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        # cuda may also lack manual_seed_all in stripped builds
        if hasattr(torch.cuda, "manual_seed_all"):
            torch.cuda.manual_seed_all(seed)

    device_id = cfg.get("pipeline", {}).get("device", "0")
    device_str = f"cuda:{device_id}"
    setting = cfg.get("pipeline", {}).get("setting", "flux_concept")
    eval_only = cfg.get("pipeline", {}).get("eval_only", False)

    # Check for pre-generated images
    pregenerated_path = cfg.get("evaluate", {}).get("pregenerated_images_path")

    # =========================================================================
    # Step 1: Unlearn
    # =========================================================================
    if not eval_only and not pregenerated_path:
        log.info(f"=== Step 1: InTAct Unlearning ({setting}) ===")
        model_name, model_weights_path = run_unlearn(cfg, device_str)
        log.info(f"Model name: {model_name}")
        log.info(f"Model weights: {model_weights_path}")
        torch.cuda.empty_cache()
    else:
        model_name = get_model_name(cfg)
        model_weights_path = None
        if eval_only:
            log.info(f"Skipping unlearning (eval-only). Model name: {model_name}")
        else:
            log.info(f"Skipping unlearning (pre-generated images). Model name: {model_name}")

    # On-disk run log: same dir intact_train uses for its per-step metrics.
    scratch_base = os.environ.get("SCRATCH", os.path.expanduser("~/.cache"))
    logs_dir = cfg.get("paths", {}).get("logs_dir", f"{scratch_base}/Flux/logs")
    runlog = bind_run_dir(wandb, os.path.join(logs_dir, model_name), cfg,
                          group=(cfg.get("wandb") or {}).get("group"))

    # =========================================================================
    # Step 1.5: Early nude vs clothed upload (for NSFW runs)
    # =========================================================================
    if (use_wandb
            and setting == "flux_nsfw"
            and not eval_only
            and not pregenerated_path):
        log.info("=== Step 1.5: Early NSFW Sanity Check ===")
        try:
            upload_early_nsfw_samples(cfg, model_name, device_str, model_weights_path=model_weights_path)
        except Exception as e:
            log.warning(f"Early NSFW check failed (non-fatal): {e}")

    # =========================================================================
    # Step 2: Generate images (or use pre-generated)
    # =========================================================================
    if pregenerated_path and os.path.isdir(pregenerated_path):
        log.info(f"=== Step 2: Using pre-generated images from {pregenerated_path} ===")
        images_dir = pregenerated_path
    else:
        log.info("=== Step 2: Generating evaluation images ===")
        images_dir = generate_evaluation_images(
            cfg,
            model_name,
            device_str,
            model_weights_path=model_weights_path,
        )
        log.info(f"Images saved to {images_dir}")

    # =========================================================================
    # Step 2b: Probe images
    # =========================================================================
    probe_dir = None
    original_probe_dir = None
    ec = cfg.get("evaluate", {})
    if ec.get("probe", {}).get("enabled", True) and not pregenerated_path:
        log.info("=== Step 2b: Generating probe images ===")
        probe_dir, original_probe_dir = generate_probe_images(
            cfg,
            model_name,
            device_str,
            model_weights_path=model_weights_path,
        )

    # Free GPU memory
    torch.cuda.empty_cache()

    # =========================================================================
    # Step 3: Evaluate
    # =========================================================================
    log.info("=== Step 3: Evaluation ===")
    metrics = run_evaluation(
        cfg,
        model_name,
        images_dir,
        device_str,
        model_weights_path=model_weights_path,
    )
    log.info(f"Metrics: {metrics}")

    # =========================================================================
    # Step 4: Log
    # =========================================================================
    runlog.summary(**metrics)  # final metrics always on disk
    if use_wandb or is_shim(wandb):  # shim: pure file IO, never uploads
        log.info("=== Step 4: Logging"
                 + (" (on-disk shim) ===" if is_shim(wandb) else " to wandb ==="))
        try:
            log_to_wandb(cfg, metrics, images_dir,
                         probe_dir=probe_dir,
                         original_probe_dir=original_probe_dir,
                         model_name_override=model_name,
                         model_weights_path=model_weights_path)
        except Exception as exc:
            if not is_shim(wandb):
                raise
            log.warning(f"on-disk sample grids skipped ({exc})")
        wandb.finish()
    runlog.finish()

    log.info(f"Pipeline complete. Final metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
