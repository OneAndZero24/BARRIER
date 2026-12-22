#!/usr/bin/env python3
"""DDPM CIFAR-10 "nearest" classes to the forget class (airplane) + the near/far table helper.

Rule (pre-registered in eval/ddpm_neighbours.json, run BEFORE any unlearning result exists):
the eval classifier, i.e. ResNet-34 with a 10-way fc, Resize(224) + ToTensor + Normalize(0.5) exactly as
DDPM/pipeline.classifier_eval, is applied to the real CIFAR-10 test set. P is the row-normalised confusion matrix,
and the confusion mass of class j with airplane (a) is P[a, j] + P[j, a]. The 2 classes with the
largest mass are the "near" classes; the other retained classes are "far". Expected answer: bird and ship.

    python -m analysis.ddpm_nearest_classes measure --classifier_ckpt cifar10_resnet34.pth --data_path <root> \
        [--results_root <root>]   # refuses to write if DDPM unlearning results already exist there
    python -m analysis.ddpm_nearest_classes table --results_root <root>   # -> paper/figdata/ddpm_near_far.csv

The table averages the per-class RA (ra/<class>) and, where measured, per-class FID (fid/<class>)
over the near and far classes of each DDPM main run, then takes mean ± std over seeds per (method, variant).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis._common import FIGDATA, REPO_ROOT, iter_results, mean_std, write_csv  # noqa: E402

log = logging.getLogger("ddpm_nearest")
CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
NEIGHBOURS_JSON = REPO_ROOT / "eval" / "ddpm_neighbours.json"
EXPECTED = ["bird", "ship"]
RULE = ("top 2 classes j != forget by symmetric confusion mass P[f, j] + P[j, f], P = row-normalised confusion "
        "matrix of the eval RN34 (DDPM/pipeline.classifier_eval: Resize 224, ToTensor, Normalize 0.5) on the real "
        "CIFAR-10 test set (10k images)")


def confusion_matrix(preds, labels, n: int = 10) -> np.ndarray:
    C = np.zeros((n, n), dtype=np.int64)
    np.add.at(C, (np.asarray(labels), np.asarray(preds)), 1)
    return C


def confusion_mass(C: np.ndarray, target: int) -> np.ndarray:
    P = C / np.maximum(C.sum(1, keepdims=True), 1)
    mass = P[target, :] + P[:, target]
    mass[target] = -np.inf
    return mass


def nearest(C: np.ndarray, target: int = 0, top: int = 2) -> List[int]:
    mass = confusion_mass(C, target)
    return [int(i) for i in np.argsort(-mass, kind="stable")[:top]]


def classify_test_set(classifier_ckpt: str, data_path: str, device, batch_size: int = 128):
    import torch
    import torch.nn as nn
    import torchvision
    import torchvision.transforms as transforms
    model = torchvision.models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.load_state_dict(torch.load(classifier_ckpt, map_location="cpu"))
    model = model.to(device).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
    ds = torchvision.datasets.CIFAR10(data_path, train=False, transform=tf, download=False)
    preds, labels = [], []
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4):
            preds.append(model(x.to(device)).argmax(1).cpu())
            labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def unlearning_results_exist(roots: List[str]) -> List[str]:
    return [r["job_id"] for r in iter_results(roots)
            if r["setting"] == "ddpm" and r["method"] != "base" and r.get("kind") in ("main", "neighbour", "ablation")]


def measure(args) -> dict:
    import torch
    if args.results_root and not args.force:
        found = unlearning_results_exist(args.results_root)
        if found:
            raise SystemExit(f"DDPM unlearning results already exist ({found[:3]}...): the neighbour set must be "
                             "fixed before them (use --force only to re-check, never to change the set)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds, labels = classify_test_set(args.classifier_ckpt, args.data_path, device)
    f = CIFAR10_CLASSES.index(args.forget_class)
    C = confusion_matrix(preds, labels)
    mass = confusion_mass(C, f)
    near = [CIFAR10_CLASSES[i] for i in nearest(C, f, 2)]
    with open(args.classifier_ckpt, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    prev = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    from exp.results_io import atomic_write_text, now_iso
    rec = {**prev, "forget_class": args.forget_class, "rule": RULE, "expected": prev.get("expected", EXPECTED),
           "status": "measured", "neighbours": near,
           "far": [c for c in CIFAR10_CLASSES if c not in near and c != args.forget_class],
           "matches_expected": sorted(near) == sorted(prev.get("expected", EXPECTED)),
           "confusion_mass": {CIFAR10_CLASSES[j]: float(mass[j]) for j in range(10) if j != f},
           "confusion_matrix": C.tolist(), "classes": list(CIFAR10_CLASSES),
           "test_acc": float(100.0 * (preds == labels).mean()), "n_test": int(len(labels)),
           "classifier_sha256": sha, "measured_at": now_iso()}
    atomic_write_text(args.out, json.dumps(rec, indent=2) + "\n")
    log.info(f"nearest to {args.forget_class}: {near} (expected {rec['expected']}) -> {args.out}")
    return rec


def load_neighbours(path=NEIGHBOURS_JSON) -> dict:
    rec = json.loads(Path(path).read_text())
    if not rec.get("neighbours"):
        raise SystemExit(f"{path}: neighbours not measured yet (run `measure` first)")
    return rec


def near_far_rows(records: List[dict], near: List[str], forget: str = "airplane") -> List[dict]:
    """Per (method, variant): mean ± std over seeds of the near / far per-class RA and FID."""
    far = [c for c in CIFAR10_CLASSES if c not in near and c != forget]
    per_run: Dict[tuple, List[dict]] = {}
    for r in records:
        if r["setting"] != "ddpm" or r["proxy"] or r.get("kind") not in ("main", "ref"):
            continue
        m = r["metrics"]
        vals = {}
        for name, prefix in (("ra", "ra/"), ("fid", "fid/")):
            for grp, cls in (("near", near), ("far", far)):
                xs = [m.get(prefix + c) for c in cls]
                if all(x is not None for x in xs):
                    vals[f"{name}_{grp}"] = float(np.mean(xs))
        if vals:
            per_run.setdefault((r["method"], r["variant"]), []).append({**vals, "seed": int(r["seed"])})
    out = []
    for (method, variant), rr in sorted(per_run.items()):
        row = {"method": method, "variant": variant, "seeds": " ".join(str(x["seed"]) for x in rr)}
        for key in ("ra_near", "ra_far", "fid_near", "fid_far"):
            mu, sd, n = mean_std([x.get(key) for x in rr])
            row.update({f"{key}_mean": mu, f"{key}_std": sd, f"{key}_n": n})
        row["ra_gap_mean"] = row["ra_far_mean"] - row["ra_near_mean"]
        out.append(row)
    return out


TABLE_FIELDS = ["method", "variant", "seeds"] + [f"{k}_{s}" for k in ("ra_near", "ra_far", "fid_near", "fid_far")
                                                 for s in ("mean", "std", "n")] + ["ra_gap_mean"]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--classifier_ckpt", default=os.environ.get("BARRIER_DDPM_CLASSIFIER"), required=False)
    m.add_argument("--data_path", default=os.environ.get("BARRIER_DDPM_DATA"))
    m.add_argument("--forget_class", default="airplane")
    m.add_argument("--results_root", nargs="*", default=[])
    m.add_argument("--force", action="store_true")
    m.add_argument("--out", default=str(NEIGHBOURS_JSON))
    t = sub.add_parser("table")
    t.add_argument("--results_root", nargs="+", required=True)
    t.add_argument("--neighbours", default=str(NEIGHBOURS_JSON))
    t.add_argument("--out", default=str(FIGDATA / "ddpm_near_far.csv"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if args.cmd == "measure":
        if not args.classifier_ckpt or not args.data_path:
            raise SystemExit("--classifier_ckpt and --data_path are required")
        measure(args)
    else:
        nb = load_neighbours(args.neighbours)
        rows = near_far_rows(iter_results(args.results_root), nb["neighbours"], nb.get("forget_class", "airplane"))
        write_csv(args.out, rows, TABLE_FIELDS)
        log.info(f"wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
