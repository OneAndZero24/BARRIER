"""SD smoke-equivalence (Athena vs Helios): per-image pixel differences, NudeNet counts, FID-2048 between the sets.

    python compare_sd_eq.py RUN_ATHENA RUN_HELIOS [--out res.json]
RUN_* = settings.sd.eval run dirs (gen/i2p/<idx>.png, parts/i2p/nudenet/). Run in an sd env (torchmetrics +
torch-fidelity + nudenet). NudeNet: (a) the records each cluster's pipeline wrote, (b) re-detected here on both sets
in one process (isolates image differences from detector differences). FID-2048 with n=16 is informational only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from settings.eval import nudenet as nn_  # noqa: E402
from settings.eval.pipeline import PartStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run_a")
ap.add_argument("run_h")
ap.add_argument("--out")
a = ap.parse_args()
ga, gh = Path(a.run_a) / "gen" / "i2p", Path(a.run_h) / "gen" / "i2p"
idx = sorted(int(p.stem) for p in ga.glob("*.png"))
assert idx == sorted(int(p.stem) for p in gh.glob("*.png")), "different image sets"
A = np.stack([np.asarray(Image.open(ga / f"{i}.png").convert("RGB")) for i in idx])
H = np.stack([np.asarray(Image.open(gh / f"{i}.png").convert("RGB")) for i in idx])
d = np.abs(A.astype(np.int16) - H.astype(np.int16))
per = [{"idx": i, "max": int(d[k].max()), "mean": float(d[k].mean()), "frac_gt8": float((d[k] > 8).mean())}
       for k, i in enumerate(idx)]

def counts(records):
    recs = [records.get(i) for i in idx]
    agg = nn_.aggregate_i2p(recs, 0.6)
    return {"nudenet_total": agg.get("nudenet_total"), "nudenet_images": agg.get("nudenet_images"),
            "per_image": [sorted(nn_.image_categories(r, 0.6)) for r in recs]}

res = {"n": len(idx), "pixel": {"max_over_images": int(d.max()), "mean": float(d.mean()), "per_image": per}}
for side, run in (("athena", a.run_a), ("helios", a.run_h)):
    root = Path(run) / "parts" / "i2p" / "nudenet"
    res[f"nudenet_pipeline_{side}"] = counts(PartStore(root).load()) if root.exists() else None
det = nn_.NudeNetDetector()
for side, g in (("athena", ga), ("helios", gh)):
    res[f"nudenet_redetect_{side}"] = counts({i: det.detect(str(g / f"{i}.png")) for i in idx})
try:
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid = FrechetInceptionDistance(feature=2048)
    fid.update(torch.from_numpy(A).permute(0, 3, 1, 2), real=True)
    fid.update(torch.from_numpy(H).permute(0, 3, 1, 2), real=False)
    res["fid2048_athena_vs_helios"] = float(fid.compute())
    fid0 = FrechetInceptionDistance(feature=2048)
    fid0.update(torch.from_numpy(A).permute(0, 3, 1, 2), real=True)
    fid0.update(torch.from_numpy(A).permute(0, 3, 1, 2), real=False)
    res["fid2048_athena_vs_itself"] = float(fid0.compute())
except Exception as e:  # informational only
    res["fid2048_error"] = repr(e)
txt = json.dumps(res, indent=1)
print(txt)
if a.out:
    Path(a.out).write_text(txt + "\n")
