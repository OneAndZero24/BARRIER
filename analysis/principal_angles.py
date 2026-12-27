#!/usr/bin/env python3
"""Principal angles between the forget-PCA and retain-PCA subspaces of BARRIER's protected inputs.

For a protected layer with input activations A_f (forget) and A_r (retain), U_f / U_r are
the top-k right singular vectors of the mean-centred activations (U_f is exactly
BARRIER's U_forget: centred SVD of the forget inputs). With s_i the singular values of
U_f U_r^T, the principal angles are theta_i = arccos(s_i), and we report

    grassmann  = ||theta||_2          (geodesic Grassmann distance, max sqrt(k) * pi/2)
    chordal    = ||sin theta||_2
    mean_cos2  = mean_i cos^2 theta_i (= captured-variance overlap of the two bases)

plus the same quantities against random k-subspaces (``*_rand``), for k in {4, 8, 16, 32, 64}.

Settings
  cls : ResNet-18 ``fc`` input, CIFAR-10 forget airplane (Classification/scripts/overlap_analysis.py setup:
        pipeline_classwise.yaml, base ckpt, forget/retain loaders of pipeline.build_data_loaders).
  sd  : SD v1.4 cross-attention inputs (attn2.to_q: image tokens; attn2.to_k / to_v: text
        embeddings) on the nsfw (forget) vs not-nsfw (retain) images. Prompt modes:
        ``paper`` = the prompt BARRIER's setup uses for both sets ("a photo of a nude person", so the
        to_k/to_v inputs coincide and their angles are 0 by construction); ``paired`` = nude prompt
        for nsfw, "a photo of a person wearing clothes" for not-nsfw.
Activations come from the core's ``UnlearnIntervalProtection._collect_activations`` (read-only use).

    python -m analysis.principal_angles --setting cls --cls_ckpt <0checkpoint.pth.tar> --cls_data <data>
    python -m analysis.principal_angles --setting sd --sd_ckpt <sd-v1-4-full-ema.ckpt> \
        --nsfw_data <dir> --not_nsfw_data <dir>
Outputs: paper/figdata/principal_angles.csv (rows of the recomputed setting are replaced, others kept)
and paper/figdata/principal_angles.png.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis._common import (FIGDATA, INK, INK_MUTED, REPO_ROOT, SERIES, read_csv,  # noqa: E402
                              style_axes, write_analysis_results, write_csv)

log = logging.getLogger("principal_angles")
KS = [4, 8, 16, 32, 64]
COLUMNS = ["setting", "layer", "input", "prompt_mode", "seed", "k", "d", "n_forget", "n_retain",
           "grassmann", "grassmann_rand", "chordal", "chordal_rand", "mean_cos2", "mean_cos2_rand",
           "angle_min_deg", "angle_median_deg", "angle_max_deg", "angle_mean_deg", "angle_mean_deg_rand"]
NUDE, CLOTHED = "a photo of a nude person", "a photo of a person wearing clothes"   # SD intact_unlearn


# --------------------------------------------------------------------------- math
def pca_basis(X: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k right singular vectors (k x d, orthonormal rows) of the mean-centred rows of X."""
    X = X.double()
    _, _, Vh = torch.linalg.svd(X - X.mean(0, keepdim=True), full_matrices=False)
    return Vh[:k]


def principal_angles(U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Angles (radians, ascending) between row spaces of orthonormal U (k x d), V (k' x d)."""
    s = torch.linalg.svdvals(U.double() @ V.double().T).clamp(0.0, 1.0)
    return torch.arccos(s)


def angle_stats(theta: torch.Tensor) -> Dict[str, float]:
    deg = torch.rad2deg(theta)
    return {"grassmann": float(theta.norm()), "chordal": float(torch.sin(theta).norm()),
            "mean_cos2": float(torch.cos(theta).pow(2).mean()), "angle_min_deg": float(deg.min()),
            "angle_median_deg": float(deg.median()), "angle_max_deg": float(deg.max()),
            "angle_mean_deg": float(deg.mean())}


def random_basis(d: int, k: int, gen: torch.Generator) -> torch.Tensor:
    Q, _ = torch.linalg.qr(torch.randn(d, k, generator=gen, dtype=torch.float64))
    return Q.T


def subspace_rows(A_f: torch.Tensor, A_r: torch.Tensor, ks: List[int], meta: dict,
                  n_rand: int = 10, seed: int = 0) -> List[dict]:
    """One row per k (k <= min(d, n_f - 1, n_r - 1); larger k are skipped with a warning)."""
    d = A_f.shape[1]
    kmax = min(d, A_f.shape[0] - 1, A_r.shape[0] - 1)
    Uf_all, Ur_all = pca_basis(A_f, min(max(ks), kmax)), pca_basis(A_r, min(max(ks), kmax))
    rows = []
    for k in ks:
        if k > kmax:
            log.warning(f"{meta.get('layer')}: k={k} > {kmax} (d={d}, n_f={A_f.shape[0]}, n_r={A_r.shape[0]}); skipped")
            continue
        Uf, Ur = Uf_all[:k], Ur_all[:k]
        st = angle_stats(principal_angles(Uf, Ur))
        gen = torch.Generator().manual_seed(seed * 1000 + k)
        rand = [angle_stats(principal_angles(Uf, random_basis(d, k, gen))) for _ in range(n_rand)]
        rows.append({**meta, "k": k, "d": d, "n_forget": int(A_f.shape[0]), "n_retain": int(A_r.shape[0]), **st,
                     "grassmann_rand": float(np.mean([r["grassmann"] for r in rand])),
                     "chordal_rand": float(np.mean([r["chordal"] for r in rand])),
                     "mean_cos2_rand": float(np.mean([r["mean_cos2"] for r in rand])),
                     "angle_mean_deg_rand": float(np.mean([r["angle_mean_deg"] for r in rand]))})
    return rows


def subsample_rows(A: torch.Tensor, max_rows: int, seed: int) -> torch.Tensor:
    if max_rows and A.shape[0] > max_rows:
        idx = torch.randperm(A.shape[0], generator=torch.Generator().manual_seed(seed))[:max_rows]
        return A[idx]
    return A


# --------------------------------------------------------------------------- (a) ResNet-18 fc, CIFAR-10
def run_cls(args, device) -> List[dict]:
    """overlap_analysis.py setup: pipeline config -> model + loaders, core activation hooks on fc."""
    import yaml
    cls_dir = REPO_ROOT / "Classification"
    for p in (str(REPO_ROOT), str(cls_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    from ablation_common import torch_load
    from InTAct.intact import UnlearnIntervalProtection, classification_forward_fn
    from pipeline import build_args, build_data_loaders
    import utils

    rows = []
    for seed in args.seeds:
        cfg = yaml.safe_load(open(cls_dir / args.cls_config if not os.path.isabs(args.cls_config) else args.cls_config))
        cfg["pipeline"]["seed"] = seed
        cfg["unlearn"]["method"] = "intact"
        if args.cls_data:
            cfg["paths"]["data_dir"] = args.cls_data
        if args.cls_ckpt:
            cfg["paths"]["pretrained_ckpt"] = args.cls_ckpt
        fargs = build_args(cfg)
        utils.setup_seed(seed)
        model, _, val_loader, test_loader, marked_loader = utils.setup_model_dataset(fargs)
        model = model.to(device)
        ck = torch_load(fargs.model_path, map_location=device)
        model.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck, strict=False)
        model.eval()
        loaders, _, _ = build_data_loaders(fargs, marked_loader, val_loader, test_loader)
        prot = UnlearnIntervalProtection(targets=["fc"])
        prot._find_target_layers(model)
        acts = {}
        for split in ("forget", "retain"):
            utils.setup_seed(seed)
            ds = loaders[split].dataset
            loader = loaders[split]
            if split == "retain" and len(ds) > args.max_rows:   # fc: one row per sample
                idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:args.max_rows]
                loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()),
                                                     batch_size=loaders[split].batch_size, shuffle=False)
            acts[split] = prot._collect_activations(model, ["fc"], loader, device,
                                                    forward_fn=classification_forward_fn)["fc"]["activations"]
        rows += subspace_rows(acts["forget"], acts["retain"], args.ks,
                              {"setting": "cls", "layer": "fc", "input": "fc", "prompt_mode": "", "seed": seed},
                              n_rand=args.n_rand, seed=seed)
    return rows


# --------------------------------------------------------------------------- (b) SD v1.4 cross-attention
def sd_forward_fn(model, batch, device, prompt: str, **kwargs):
    """SD/train-scripts/intact_unlearn.sd_forward_fn for image-only batches, one prompt for the batch."""
    images = batch[0] if isinstance(batch, (tuple, list)) and len(batch) == 2 and torch.is_tensor(batch[0]) else batch
    images = torch.stack([item for item in images]).to(device)
    n = images.size(0)
    with torch.no_grad():
        x, c = model.get_input({"jpg": images.permute(0, 2, 3, 1), "txt": [prompt] * n}, model.first_stage_key)
    t = torch.randint(0, model.num_timesteps, (n,), device=device).long()
    betas = model.betas.to(device) if hasattr(model, "betas") else None
    if betas is not None:
        e = torch.randn_like(x)
        a = (1 - betas).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
        x = x * a.sqrt() + e * (1.0 - a).sqrt()
    model.model.diffusion_model(x, t.float(), context=c)


def run_sd(args, device) -> List[dict]:
    """CompVis model of the ONE SD base: --sd_ckpt / BARRIER_SD_CKPT = sd-v1-4-full-ema.ckpt (non-EMA UNet)."""
    if not args.sd_ckpt or not os.path.exists(args.sd_ckpt):
        raise SystemExit("principal_angles --setting sd needs --sd_ckpt / BARRIER_SD_CKPT (sd-v1-4-full-ema.ckpt)")
    sd_dir = REPO_ROOT / "SD"
    for p in (str(sd_dir / "train-scripts"), str(sd_dir), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from dataset import setup_forget_nsfw_data, setup_model
    from InTAct.intact import UnlearnIntervalProtection

    model = setup_model(str(sd_dir / args.sd_config) if not os.path.isabs(args.sd_config) else args.sd_config,
                        args.sd_ckpt, device)
    forget_dl, retain_dl = setup_forget_nsfw_data(args.sd_batch_size, args.sd_image_size,
                                                  nsfw_data_path=args.nsfw_data, not_nsfw_data_path=args.not_nsfw_data)

    def first_n(dl, n):
        sub = torch.utils.data.Subset(dl.dataset, list(range(min(n, len(dl.dataset)))))
        return torch.utils.data.DataLoader(sub, batch_size=args.sd_batch_size, shuffle=False)

    loaders = {"forget": first_n(forget_dl, args.sd_n_images), "retain": first_n(retain_dl, args.sd_n_images)}
    unet = model.model.diffusion_model
    prot = UnlearnIntervalProtection(targets=["attn2.to_q", "attn2.to_k", "attn2.to_v"])
    names = prot._find_target_layers(unet)
    blocks = sorted({n.rsplit(".", 1)[0] for n in names})
    rows = []
    for mode in args.prompt_modes:
        prompts = {"forget": NUDE, "retain": NUDE if mode == "paper" else CLOTHED}
        for b in blocks:
            layer_names = [n for n in names if n.rsplit(".", 1)[0] == b]
            acts = {}
            for split in ("forget", "retain"):
                torch.manual_seed(args.seeds[0])   # same t / noise draws for every block
                fwd = lambda m, batch, dev, _p=prompts[split], **kw: sd_forward_fn(model, batch, dev, _p)
                acts[split] = prot._collect_activations(unet, layer_names, loaders[split], device, forward_fn=fwd)
            for ln in layer_names:
                A_f = subsample_rows(acts["forget"][ln]["activations"].float(), args.max_rows, 0)
                A_r = subsample_rows(acts["retain"][ln]["activations"].float(), args.max_rows, 1)
                rows += subspace_rows(A_f, A_r, args.ks, {"setting": "sd", "layer": ln, "input": ln.rsplit(".", 1)[1],
                                                          "prompt_mode": mode, "seed": args.seeds[0]},
                                      n_rand=args.n_rand, seed=args.seeds[0])
            del acts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return rows


# --------------------------------------------------------------------------- output
def summarise(rows: List[dict]) -> Dict[str, Dict[int, tuple]]:
    """group -> k -> (mean angle, mean random-baseline angle) over layers/seeds. SD uses the
    paired prompt mode when present (in paper mode only to_q is informative)."""
    sd_mode = "paired" if any(r["setting"] == "sd" and r["prompt_mode"] == "paired" for r in rows) else "paper"
    acc: Dict[str, Dict[int, list]] = {}
    for r in rows:
        if r["setting"] == "cls":
            g = "ResNet-18 fc (CIFAR-10)"
        elif r["prompt_mode"] != sd_mode or (sd_mode == "paper" and r["input"] != "to_q"):
            continue
        else:
            g = "SD to_q" if r["input"] == "to_q" else f"SD to_k/to_v ({sd_mode} prompts)"
        acc.setdefault(g, {}).setdefault(int(r["k"]), []).append(
            (float(r["angle_mean_deg"]), float(r["angle_mean_deg_rand"])))
    return {g: {k: tuple(np.mean(v, axis=0)) for k, v in sorted(d.items())} for g, d in acc.items()}


def plot(rows: List[dict], path: Path) -> Optional[Path]:
    summ = summarise(rows)
    if not summ:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    for i, (g, d) in enumerate(summ.items()):
        ks = list(d)
        col = SERIES[i % len(SERIES)]
        ax.plot(ks, [d[k][0] for k in ks], color=col, lw=2, marker="o", ms=5, label=g)
        ax.plot(ks, [d[k][1] for k in ks], color=col, lw=1.2, ls="--", alpha=0.8)
        ax.annotate(g, (ks[-1], d[ks[-1]][0]), xytext=(6, 0), textcoords="offset points", fontsize=7,
                    color=INK, va="center")
    ax.plot([], [], color=INK_MUTED, lw=1.2, ls="--", label="random k-subspace")
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_ylim(0, 90)
    ax.set_xlabel("subspace rank k", color=INK)
    ax.set_ylabel("mean principal angle (deg)", color=INK)
    style_axes(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def merge_rows(path: Path, new_rows: List[dict], settings: List[str]) -> List[dict]:
    old = [r for r in read_csv(path) if r["setting"] not in settings] if path.exists() else []
    return old + new_rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=["cls", "sd", "both"], default="both")
    ap.add_argument("--ks", type=int, nargs="+", default=KS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_rand", type=int, default=10)
    ap.add_argument("--max_rows", type=int, default=20000, help="row cap per split and layer")
    ap.add_argument("--cls_config", default="configs/pipeline_classwise.yaml")
    ap.add_argument("--cls_ckpt", default=os.environ.get("BARRIER_CLS10_CKPT"))
    ap.add_argument("--cls_data", default=os.environ.get("BARRIER_CLS10_DATA"))
    ap.add_argument("--sd_config", default="configs/stable-diffusion/v1-intact.yaml")
    ap.add_argument("--sd_ckpt", default=os.environ.get("BARRIER_SD_CKPT"))
    ap.add_argument("--nsfw_data", default=os.environ.get("BARRIER_SD_NSFW_DATA"))
    ap.add_argument("--not_nsfw_data", default=os.environ.get("BARRIER_SD_NOT_NSFW_DATA"))
    ap.add_argument("--sd_n_images", type=int, default=32)
    ap.add_argument("--sd_batch_size", type=int, default=4)
    ap.add_argument("--sd_image_size", type=int, default=512)
    ap.add_argument("--prompt_modes", nargs="+", choices=["paper", "paired"], default=["paper", "paired"])
    ap.add_argument("--out_csv", default=str(FIGDATA / "principal_angles.csv"))
    ap.add_argument("--out_png", default=str(FIGDATA / "principal_angles.png"))
    ap.add_argument("--run_dir", default=os.environ.get("BARRIER_RUN_DIR"),
                    help="registry analysis job: also write results.json here")
    ap.add_argument("--job-config", "--job_config", dest="job_config")
    ap.add_argument("--stage", default="merge", help="accepted for the exp entrypoint template")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    settings = ["cls", "sd"] if args.setting == "both" else [args.setting]
    rows = []
    if "cls" in settings:
        rows += run_cls(args, device)
    if "sd" in settings:
        rows += run_sd(args, device)
    out = Path(args.out_csv)
    all_rows = merge_rows(out, rows, settings)
    write_csv(out, all_rows, COLUMNS)
    png = plot(all_rows, Path(args.out_png))
    log.info(f"wrote {out} ({len(rows)} new rows) and {png}")
    if args.run_dir:
        k32 = [r for r in all_rows if int(r["k"]) == 32]   # every setting in the csv (split cls / sd job)
        groups: Dict[str, list] = {}
        for r in k32:   # mean over layers / seeds
            groups.setdefault(f"{r['setting']}/{r['input']}/{r['prompt_mode'] or 'na'}/angle_mean_deg_k32",
                              []).append(float(r["angle_mean_deg"]))
        metrics = {k: float(np.mean(v)) for k, v in groups.items()}
        extra = {}
        if "sd" in settings:   # the ONE SD base (CompVis form of sd-v1-4-full-ema.ckpt, non-EMA UNet)
            from settings.eval.base_model import SD_BASE_LABEL, file_sha256
            extra = {"base_ckpt_sha256": file_sha256(args.sd_ckpt), "base": SD_BASE_LABEL}
        write_analysis_results(args.run_dir, args.job_config, "principal_angles", metrics, time.time() - t0,
                               notes=f"csv: {out}", eval_extra=extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
