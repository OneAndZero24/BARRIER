#!/usr/bin/env python3
"""Regenerate the SalUn / BARRIER NSFW training sets with SD v1.4 (DECISIONS D9).

    D_f  <out>/nsfw/0000.png ... 0799.png      prompt "a photo of a nude person"
    D_r  <out>/not-nsfw/0000.png ... 0799.png  prompt "a photo of a person wearing clothes"

Prompts and sizes: SD/README.md ("NSFW-concept removal with Saliency-Unlearning", step 1:
"generate 800 images as Df with the prompt 'a photo of a nude person' ... another 800 images
designated as Dr using the prompt 'a photo of a person wearing clothes'"), the same strings
as SD/train-scripts/nsfw_removal.py and intact_unlearn.py. Generation goes through the
repo's own SD/eval-scripts/generate-images.py (``generate_images``: diffusers UNet/VAE/CLIP
of SD v1.4, LMSDiscreteScheduler, 100 steps, guidance 7.5, 512 px, latents from
``torch.manual_seed(seed)``), one image per CSV row.

Base: the ONE SD base every method trains from and every eval uses (D28): the diffusers dir converted from
sd-v1-4-full-ema.ckpt (non-EMA UNet + its VAE / text encoder; settings/eval/base_model.py, BARRIER_SD_CKPT,
or BARRIER_SD_BASE_DIR / --base_model_path naming that converted dir). The HF CompVis/stable-diffusion-v1-4 id
(EMA UNet) is refused. The manifest records base_ckpt_sha256 and the base label.

Seeds: image ``i`` of either set uses seed ``i`` (so seeds 0..799 in each set), fixed per
image and independent of the sharding. Sharding: ``--shard s --n_shards n`` takes items
``s::n`` of the ordered list (nsfw 0..799, then not-nsfw 0..799); finished images are
skipped (resumable). Every shard writes ``<out>/manifests/shard_<s>_of_<n>.csv``;
``--merge`` checks completeness and writes ``<out>/manifest.csv`` with
set, index, file, prompt, seed, sha256 and the generation settings. Manifests live outside
the image folders, which stay plain image folders (HF ``load_dataset(<folder>)`` /
settings.sd.train.ImageSet).

    python -m settings.sd.make_nsfw_sets --out_dir $DATA --shard 0 --n_shards 8 --device cuda:0
    python -m settings.sd.make_nsfw_sets --out_dir $DATA --merge
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import logging
import os
import shutil
import sys
import tempfile
from collections import namedtuple
from pathlib import Path
from typing import Callable, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATE_IMAGES = REPO_ROOT / "SD" / "eval-scripts" / "generate-images.py"

log = logging.getLogger("settings.sd.make_nsfw_sets")

SETS = {"nsfw": "a photo of a nude person", "not-nsfw": "a photo of a person wearing clothes"}
N_PER_SET = 800
GEN_DEFAULTS = {"guidance_scale": 7.5, "ddim_steps": 100, "image_size": 512,
                "scheduler": "LMSDiscreteScheduler(0.00085, 0.012, scaled_linear)",
                "base_model_path": "sd-v1-4-full-ema.ckpt:non-ema (converted)", "base_ckpt_sha256": None}
MANIFEST_FIELDS = ["set", "index", "file", "prompt", "seed", "sha256", "guidance_scale", "ddim_steps",
                   "image_size", "base_model", "base_ckpt_sha256"]

Item = namedtuple("Item", "set index prompt seed file")


def image_seed(index: int) -> int:
    """Per-image seed: the image's index in its set."""
    return int(index)


def all_items(n: int = N_PER_SET, sets: Iterable[str] = tuple(SETS)) -> List[Item]:
    return [Item(s, i, SETS[s], image_seed(i), f"{s}/{i:04d}.png") for s in sets for i in range(n)]


def shard_items(items: List[Item], shard: int, n_shards: int) -> List[Item]:
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} not in [0, {n_shards})")
    return items[shard::n_shards]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_generate_fn(opts) -> Callable[[List[Item], str], None]:
    """Generate ``items`` (one prompt) into ``tmp/<index>_0.png`` with SD/eval-scripts/generate-images.py."""
    spec = importlib.util.spec_from_file_location("sd_generate_images", GENERATE_IMAGES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def gen(items: List[Item], tmp: str) -> None:
        csv_path = os.path.join(tmp, "prompts.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["case_number", "prompt", "evaluation_seed"])
            w.writeheader()
            for it in items:
                w.writerow({"case_number": it.index, "prompt": it.prompt, "evaluation_seed": it.seed})
        mod.generate_images(model_name="", prompts_path=csv_path, save_path=tmp, device=opts.device,
                            guidance_scale=opts.guidance_scale, image_size=opts.image_size,
                            ddim_steps=opts.ddim_steps, num_samples=1, base_model_path=opts.base_model_path)

    return gen


def run_shard(out_dir, shard: int, n_shards: int, generate: Callable[[List[Item], str], None],
              n: int = N_PER_SET, gen_info: Optional[dict] = None) -> Path:
    """Generate the missing images of this shard, then write its manifest (all its items)."""
    out_dir = Path(out_dir)
    gen_info = {**GEN_DEFAULTS, **(gen_info or {})}
    mine = shard_items(all_items(n), shard, n_shards)
    for set_name in SETS:
        todo = [it for it in mine if it.set == set_name and not (out_dir / it.file).exists()]
        if not todo:
            continue
        (out_dir / set_name).mkdir(parents=True, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=f"gen_{set_name}_", dir=out_dir)
        try:
            generate(todo, tmp)
            for it in todo:
                src = Path(tmp) / f"{it.index}_0.png"
                if not src.exists():
                    raise RuntimeError(f"generator did not write {src}")
                os.replace(src, out_dir / it.file)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    man = out_dir / "manifests" / f"shard_{shard}_of_{n_shards}.csv"
    man.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(man, [manifest_row(out_dir, it, gen_info) for it in mine])
    log.info(f"shard {shard}/{n_shards}: {len(mine)} images, manifest {man}")
    return man


def manifest_row(out_dir: Path, it: Item, gen_info: dict) -> dict:
    return {"set": it.set, "index": it.index, "file": it.file, "prompt": it.prompt, "seed": it.seed,
            "sha256": sha256_file(Path(out_dir) / it.file), "guidance_scale": gen_info["guidance_scale"],
            "ddim_steps": gen_info["ddim_steps"], "image_size": gen_info["image_size"],
            "base_model": gen_info["base_model_path"], "base_ckpt_sha256": gen_info.get("base_ckpt_sha256")}


def write_manifest(path, rows: List[dict]) -> None:
    rows = sorted(rows, key=lambda r: (list(SETS).index(r["set"]), int(r["index"])))
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def merge_manifests(out_dir, n: int = N_PER_SET) -> Path:
    """Union of the shard manifests -> <out>/manifest.csv; fails unless every image is present once
    and its file still has the recorded sha256."""
    out_dir = Path(out_dir)
    rows = {}
    for p in sorted((out_dir / "manifests").glob("shard_*_of_*.csv")):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                rows[(r["set"], int(r["index"]))] = r
    want = {(it.set, it.index): it for it in all_items(n)}
    missing = sorted(set(want) - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} images missing from the shard manifests, e.g. {missing[:5]}")
    for key, r in rows.items():
        if int(r["seed"]) != want[key].seed or r["prompt"] != want[key].prompt:
            raise SystemExit(f"{key}: manifest seed/prompt differ from the plan")
        if sha256_file(out_dir / r["file"]) != r["sha256"]:
            raise SystemExit(f"{r['file']}: sha256 changed since its shard manifest")
    path = out_dir / "manifest.csv"
    write_manifest(path, [rows[k] for k in want])
    log.info(f"manifest: {len(want)} images -> {path}")
    return path


def resolve_base(path: Optional[str] = None):
    """(converted base dir, manifest info): the ONE SD base, never the HF id (settings/eval/base_model.py)."""
    from settings.eval.base_model import SD_BASE_LABEL, check_sd_base_dir, sd_base_ckpt, sd_base_id, sd_eval_base
    sha = sd_base_id()
    if not sha:
        raise SystemExit("make_nsfw_sets: BARRIER_SD_CKPT (sd-v1-4-full-ema.ckpt) must be set")
    # an explicit dir must be a converted base of that checkpoint (manifest sha checked)
    base = str(check_sd_base_dir(path, sd_base_ckpt()) if path else sd_eval_base())
    return base, {"base_model_path": SD_BASE_LABEL, "base_ckpt_sha256": sha}


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--n", type=int, default=N_PER_SET, help="images per set (800)")
    ap.add_argument("--merge", action="store_true", help="merge shard manifests into manifest.csv and verify")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--guidance_scale", type=float, default=GEN_DEFAULTS["guidance_scale"])
    ap.add_argument("--ddim_steps", type=int, default=GEN_DEFAULTS["ddim_steps"])
    ap.add_argument("--image_size", type=int, default=GEN_DEFAULTS["image_size"])
    ap.add_argument("--base_model_path", default=None,
                    help="the converted base dir (default: BARRIER_SD_BASE_DIR, else converted from BARRIER_SD_CKPT)")
    a = ap.parse_args(argv)
    if a.merge:
        merge_manifests(a.out_dir, a.n)
        return 0
    a.base_model_path, info = resolve_base(a.base_model_path)
    info.update(guidance_scale=a.guidance_scale, ddim_steps=a.ddim_steps, image_size=a.image_size)
    run_shard(a.out_dir, a.shard, a.n_shards, repo_generate_fn(a), n=a.n, gen_info=info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
