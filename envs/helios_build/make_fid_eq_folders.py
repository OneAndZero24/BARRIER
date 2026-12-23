"""Write the real-CIFAR-10 folders used by the FID equivalence test and the 45k FID profile.

    python make_fid_eq_folders.py --data DATA_ROOT --out OUT
OUT/real_test_c123  CIFAR-10 test, classes 1,2,3 (automobile, bird, cat), 1000 each = 3000 PNG
OUT/real_test_c789  CIFAR-10 test, classes 7,8,9 (horse, ship, truck),   1000 each = 3000 PNG
OUT/train45k        CIFAR-10 train, classes 1..9, 5000 each = 45000 PNG (same count as the paper's FID set)
Deterministic (dataset order, PIL PNG); built once on Athena and copied byte-identical to Helios.
"""
import argparse
import os
import pickle

import numpy as np
from PIL import Image


def load(root, files):
    xs, ys = [], []
    for f in files:
        with open(os.path.join(root, "cifar-10-batches-py", f), "rb") as fh:
            d = pickle.load(fh, encoding="latin1")
        xs.append(d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.extend(d["labels"])
    return np.concatenate(xs), np.array(ys)


def dump(x, y, classes, out):
    os.makedirs(out, exist_ok=True)
    n = 0
    for c in classes:
        for j, i in enumerate(np.flatnonzero(y == c)):
            Image.fromarray(x[i]).save(os.path.join(out, f"c{c}_{j:05d}.png"))
            n += 1
    print(out, n)


ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
xt, yt = load(a.data, ["test_batch"])
dump(xt, yt, [1, 2, 3], os.path.join(a.out, "real_test_c123"))
dump(xt, yt, [7, 8, 9], os.path.join(a.out, "real_test_c789"))
xr, yr = load(a.data, [f"data_batch_{i}" for i in range(1, 6)])
dump(xr, yr, list(range(1, 10)), os.path.join(a.out, "train45k"))
