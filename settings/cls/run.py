#!/usr/bin/env python3
"""CIFAR-100 ResNet-18 neighbour experiment (brief §3.2) for the BARRIER ICML 2027 campaign.

Forget the pre-registered class ``maple_tree`` (settings/cls/PREREGISTERED.md) and
measure what happens to its 4 superclass siblings (oak/palm/pine/willow_tree) vs
the other 95 classes, for methods rl / salun x variants R / B (P and ``none`` are
supported but not planned).

    # once: the base model (SalUn / Classification recipe, see README.md)
    python -m settings.cls.run --stage base --base_ckpt <path> --data_path <cifar root>
    # registry jobs
    python -m settings.cls.run --job-config <run_dir>/config.resolved.yaml --run_dir <run_dir> \
        --seed 0 --stage {train,eval,merge,all}
    # by hand (results are then marked proxy)
    python -m settings.cls.run --method rl --variant B --seed 0 --run_dir /tmp/c \
        --base_ckpt <path> --data_path <cifar root>

Shared across variants (the paired invariants of settings/ddpm, tested in
tests/test_settings_cls.py): trainable set = the BARRIER target set (``fc``),
resolved by the core matcher for every variant; RE-SEED after preserver setup
and SalUn mask; a retain batch is drawn at every step in every variant; R's
retain forward runs inside ``torch.random.fork_rng``; ``grad_mode: clean``
(all grads cleared each step; no clipping, as in Classification/); BatchNorm
in eval mode during unlearning (``bn_mode: eval``, frozen backbone statistics,
so R's extra retain forward cannot change the model through BN buffers).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import logging
import os
import pickle
import random
import sys
import time
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CLS_DIR = REPO_ROOT / "Classification"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from barrier_plugin.preservers import BarrierLoss, PointwiseKeyLoss, Preserver, RetainLoss  # noqa: E402
from barrier_plugin.runlog import RunLogger  # noqa: E402
from barrier_plugin import weights_hash as WH  # noqa: E402

log = logging.getLogger("settings.cls")

SUPERCLASS_JSON = REPO_ROOT / "eval" / "cls" / "cifar100_superclasses.json"
PREREGISTERED_FORGET_CLASS = "maple_tree"   # settings/cls/PREREGISTERED.md
CIFAR100_MEAN = [0.5071, 0.4866, 0.4409]    # Classification/utils.setup_model_dataset
CIFAR100_STD = [0.2673, 0.2564, 0.2762]
VARIANTS = ("R", "P", "B", "none")
METHODS = {
    "rl": {"mask": False},
    "salun": {"mask": True},     # SalUn = RL objective + saliency mask (as settings/ddpm)
    "base": None,                # no training: evaluate the base model (ref job)
}
GRAD_MODES = ("clean",)
BN_MODES = ("eval", "train")
TRAIN_JSON = "train.json"
EVAL_JSON = "eval_metrics.json"
CKPT_REL = os.path.join("ckpts", "ckpt.pth")

# Base-model recipe: Classification/main_train.py + arg_parser defaults (SalUn protocol),
# as run by Classification/scripts/slurm_train_base_cls.sh (seed 1, train_seed 1).
BASE_RECIPE = {"arch": "resnet18", "epochs": 182, "lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4,
               "batch_size": 256, "milestones": [91, 136], "gamma": 0.1, "seed": 1,
               "augment": "RandomCrop(32, padding=4) + RandomHorizontalFlip",
               "split": "45k train / 5k val (10% per class, RandomState(split_seed))"}

DEFAULTS: Dict[str, Any] = {
    "method": "rl", "variant": "B", "seed": 0, "run_dir": None,
    "base_ckpt": None, "data_path": None,
    "forget_class": PREREGISTERED_FORGET_CLASS, "split_seed": 1,
    "targets": ["fc"],
    # unlearning (paper hyperparameter table, CIFAR-100 row: fc, k 32, lambda 1, SGD 1e-3, 5 epochs)
    "epochs": 5, "lr": 1e-3, "batch_size": 256, "momentum": 0.9, "weight_decay": 5e-4,
    "alpha": 1.0, "lam": 1.0, "mu": 1.0, "key_seed": 0,
    "reduced_dim": 32, "lower_percentile": 0.05, "upper_percentile": 0.95, "infinity_scale": 20.0,
    "use_actual_bounds": True, "normalize_protection": True,
    "mask_ratio": 0.5, "draw_retain": True, "grad_mode": "clean", "bn_mode": "eval",
    "log_freq": 10, "eval_batch_size": 512, "num_workers": 4,
    "proxy": False,
    # base stage
    "base_epochs": BASE_RECIPE["epochs"], "base_lr": BASE_RECIPE["lr"],
    "base_batch_size": BASE_RECIPE["batch_size"], "base_seed": BASE_RECIPE["seed"],
}
RUN_CONTROL = {"run_dir", "base_ckpt", "data_path", "log_freq", "eval_batch_size", "num_workers",
               "base_epochs", "base_lr", "base_batch_size", "base_seed"}


# --------------------------------------------------------------------------- superclasses
def load_superclasses(path: Path | str = SUPERCLASS_JSON) -> Dict[str, List[str]]:
    sc = json.loads(Path(path).read_text())
    names = [n for v in sc.values() for n in v]
    if len(sc) != 20 or len(names) != 100 or len(set(names)) != 100:
        raise ValueError(f"{path}: expected 20 superclasses x 5 distinct fine classes")
    return sc


def fine_class_names(sc: Dict[str, List[str]]) -> List[str]:
    """CIFAR-100 fine label order = alphabetical (torchvision ``classes``; checked at data load)."""
    return sorted(n for v in sc.values() for n in v)


def superclass_of(name: str, sc: Dict[str, List[str]]) -> str:
    for k, v in sc.items():
        if name in v:
            return k
    raise KeyError(f"{name} is not a CIFAR-100 fine class")


def siblings_of(name: str, sc: Dict[str, List[str]]) -> List[str]:
    return sorted(n for n in sc[superclass_of(name, sc)] if n != name)


def verify_superclass_map(root: str, sc: Dict[str, List[str]]) -> dict:
    """Check the json map against the official CIFAR-100 python meta (torchvision layout).

    ``<root>/cifar-100-python/meta`` gives the fine / coarse names, ``test`` the
    (fine, coarse) label pairs. Raises ValueError on any mismatch.
    """
    base = Path(root) / "cifar-100-python"
    with open(base / "meta", "rb") as f:
        meta = pickle.load(f, encoding="latin1")
    with open(base / "test", "rb") as f:
        test = pickle.load(f, encoding="latin1")
    fine, coarse = list(meta["fine_label_names"]), list(meta["coarse_label_names"])
    actual: Dict[str, set] = {}
    for fl, cl in set(zip(test["fine_labels"], test["coarse_labels"])):
        actual.setdefault(coarse[cl], set()).add(fine[fl])
    errors = []
    if fine != fine_class_names(sc):
        errors.append("fine label order != sorted json names")
    for k in sorted(set(actual) | set(sc)):
        if set(sc.get(k, [])) != actual.get(k, set()):
            errors.append(f"{k}: json {sorted(sc.get(k, []))} != meta {sorted(actual.get(k, set()))}")
    if errors:
        raise ValueError("CIFAR-100 superclass map mismatch: " + "; ".join(errors))
    return {"verified": True, "n_superclasses": len(actual), "meta": str(base / "meta")}


# --------------------------------------------------------------------------- options
def build_parser() -> argparse.ArgumentParser:
    S = argparse.SUPPRESS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 argument_default=S)
    ap.add_argument("--job-config", "--job_config", dest="job_config")
    ap.add_argument("--stage", choices=["all", "base", "train", "eval", "merge"], default="all")
    ap.add_argument("--shard", type=int, default=0)       # accepted for the exp template; 1 shard
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--method", choices=sorted(METHODS))
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--run_dir")
    ap.add_argument("--base_ckpt", help="base ResNet-18 checkpoint (written by --stage base)")
    ap.add_argument("--data_path", help="CIFAR-100 root (torchvision layout)")
    ap.add_argument("--forget_class")
    ap.add_argument("--split_seed", type=int)
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--lambda", dest="lam", type=float)
    ap.add_argument("--mu", type=float)
    ap.add_argument("--reduced_dim", "--k", dest="reduced_dim", type=int)
    ap.add_argument("--mask_ratio", type=float)
    ap.add_argument("--bn_mode", choices=BN_MODES)
    ap.add_argument("--log_freq", type=int)
    ap.add_argument("--eval_batch_size", type=int)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--base_epochs", type=int)
    ap.add_argument("--base_lr", type=float)
    ap.add_argument("--base_batch_size", type=int)
    ap.add_argument("--base_seed", type=int)
    return ap


def _opts_from_job_config(resolved: dict) -> dict:
    out: Dict[str, Any] = {}
    job = resolved.get("job") or {}
    c = resolved.get("config") or {}
    if "seed" in job:
        out["seed"] = int(job["seed"])
    if job.get("variant") in VARIANTS:
        out["variant"] = job["variant"]
    if job.get("method") in METHODS:
        out["method"] = job["method"]
    m = c.get("method") or {}
    if isinstance(m, dict) and m.get("name"):
        out["method"] = m["name"]
    p = c.get("preserver") or {}
    for k, dest in {"variant": "variant", "lambda": "lam", "alpha": "alpha", "mu": "mu", "k": "reduced_dim",
                    "reduced_dim": "reduced_dim", "targets": "targets", "key_seed": "key_seed",
                    "infinity_scale": "infinity_scale", "use_actual_bounds": "use_actual_bounds",
                    "normalize_protection": "normalize_protection", "lower_percentile": "lower_percentile",
                    "upper_percentile": "upper_percentile"}.items():
        if k in p:
            out[dest] = p[k]
    if "percentiles" in p:
        lo, hi = p["percentiles"]
        scale = 100.0 if max(lo, hi) > 1 else 1.0
        out["lower_percentile"], out["upper_percentile"] = lo / scale, hi / scale
    tr = c.get("train") or {}
    if tr.get("optimizer", "sgd").lower() != "sgd":
        raise SystemExit(f"cls: only optimizer sgd is supported, got {tr.get('optimizer')!r}")
    for k in ("epochs", "lr", "batch_size", "momentum", "weight_decay", "draw_retain", "grad_mode",
              "bn_mode", "mask_ratio", "log_freq"):
        if k in tr:
            out[k] = tr[k]
    d = c.get("data") or {}
    if d.get("dataset", "cifar100") != "cifar100":
        raise SystemExit(f"cls: dataset must be cifar100, got {d.get('dataset')!r}")
    for k in ("forget_class", "split_seed", "data_path"):
        if k in d:
            out[k] = d[k]
    paths = c.get("paths") or {}
    if paths.get("base_ckpt"):
        out["base_ckpt"] = paths["base_ckpt"]
    ev = c.get("eval") or {}
    if "batch_size" in ev:
        out["eval_batch_size"] = ev["batch_size"]
    if "proxy" in c:
        out["proxy"] = bool(c["proxy"])
    return out


def _resolve_path(p: Optional[str]) -> Optional[str]:
    if not p:
        return p
    p = os.path.expandvars(os.path.expanduser(str(p)))
    if os.path.isabs(p):
        return p
    for b in (Path.cwd(), REPO_ROOT):
        if (b / p).exists():
            return str((b / p).resolve())
    return str((Path.cwd() / p).resolve())


def resolve_options(argv: Optional[List[str]] = None) -> SimpleNamespace:
    """DEFAULTS < job config < env path overrides < explicit CLI."""
    cli = vars(build_parser().parse_args(argv))
    opts = dict(DEFAULTS)
    resolved = None
    if cli.get("job_config"):
        resolved = yaml.safe_load(Path(cli["job_config"]).read_text())
        opts.update(_opts_from_job_config(resolved))
    for env, dest in (("BARRIER_CLS_BASE_CKPT", "base_ckpt"), ("BARRIER_CLS_DATA", "data_path")):
        if os.environ.get(env):
            opts[dest] = os.environ[env]
    opts.update(cli)
    for k in ("stage", "shard", "n_shards", "job_config"):
        opts.setdefault(k, None)
    o = SimpleNamespace(**opts)
    o.resolved = resolved
    for k in ("base_ckpt", "data_path", "run_dir"):
        setattr(o, k, _resolve_path(getattr(o, k)))
    if o.method not in METHODS:
        raise SystemExit(f"unknown method {o.method}")
    if o.variant not in VARIANTS:
        raise SystemExit(f"unknown variant {o.variant}")
    if o.grad_mode not in GRAD_MODES:
        raise SystemExit(f"grad_mode must be one of {GRAD_MODES}")
    if o.bn_mode not in BN_MODES:
        raise SystemExit(f"bn_mode must be one of {BN_MODES}")
    if o.variant == "R" and not o.draw_retain:
        raise SystemExit("variant R needs the retain batch (draw_retain must be true)")
    o.targets = list(o.targets)
    return o


def training_options(o: SimpleNamespace) -> dict:
    return {k: getattr(o, k) for k in DEFAULTS if k not in RUN_CONTROL}


def run_config_hash(o: SimpleNamespace) -> str:
    from exp.runs import config_hash
    obj = o.resolved if o.resolved is not None else {"setting": "cls", "options": training_options(o)}
    return config_hash(json.loads(json.dumps(obj, default=str)))


def job_identity(o: SimpleNamespace) -> dict:
    job = (o.resolved or {}).get("job") or {}
    jid = os.environ.get("BARRIER_JOB_ID") or (
        "cls.base.ref.s%d" % o.seed if o.method == "base" else f"cls.{o.method}.{o.variant}.s{o.seed}")
    return {"job_id": jid, "kind": job.get("kind", "ref" if o.method == "base" else "main"),
            "row": job.get("row")}


# --------------------------------------------------------------------------- model / data
def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cuda_devices() -> List[int]:
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def _load_file_module(name: str, path: Path):
    """Import a Classification/ file under a private name (its top-level package
    names ``models``/``dataset``/``utils`` collide with DDPM's)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_model(o: SimpleNamespace, n_classes: int = 100) -> nn.Module:
    """Classification/models/ResNet.resnet18 + CIFAR-100 normalisation (utils.setup_model_dataset)."""
    rn = _load_file_module("barrier_cls_resnet", CLS_DIR / "models" / "ResNet.py")
    model = rn.resnet18(num_classes=n_classes)
    model.normalize = rn.NormalizeByChannelMeanStd(mean=CIFAR100_MEAN, std=CIFAR100_STD)
    return model


def load_base_model(o: SimpleNamespace, n_classes: int, device) -> nn.Module:
    if not o.base_ckpt or not os.path.exists(o.base_ckpt):
        raise SystemExit(f"base checkpoint not found: {o.base_ckpt!r} (run --stage base first)")
    model = build_model(o, n_classes)
    ck = torch.load(o.base_ckpt, map_location="cpu")
    if isinstance(ck, dict) and "state_dict" in ck:
        ck = ck["state_dict"]
    model.load_state_dict(ck, strict=True)
    return model.to(device)


def _split_marked(marked_ds):
    """pipeline.build_data_loaders: targets < 0 mark the forget samples (-t-1)."""
    forget = copy.deepcopy(marked_ds)
    m = forget.targets < 0
    forget.data, forget.targets = forget.data[m], -forget.targets[m] - 1
    retain = copy.deepcopy(marked_ds)
    m = retain.targets >= 0
    retain.data, retain.targets = retain.data[m], retain.targets[m]
    return forget, retain


def _as_eval(ds):
    import torchvision.transforms as T
    ds = copy.deepcopy(ds)
    ds.transform = T.Compose([T.ToTensor()])   # utils.dataset_convert_to_test
    ds.train = False
    return ds


def load_data(o: SimpleNamespace) -> SimpleNamespace:
    """CIFAR-100 exactly as Classification/dataset.cifar100_dataloaders builds it.

    The train/val split uses ``split_seed`` (default 1 = the split the base model
    was trained on: setup_model_dataset's unmarked call always uses seed 1) for
    the base model AND every unlearning run, so forget/retain are exactly the
    base model's training images. Test set = all 10k images (all 100 classes).
    """
    sc = load_superclasses()
    names = fine_class_names(sc)
    forget_idx = names.index(o.forget_class)
    ds_mod = _load_file_module("barrier_cls_dataset", CLS_DIR / "dataset.py")
    root = o.data_path or str(REPO_ROOT / "data")
    full_train, val, test = ds_mod.cifar100_dataloaders(batch_size=o.batch_size, data_dir=root, num_workers=0,
                                                        seed=o.split_seed)
    sc_report = verify_superclass_map(root, sc)      # data is downloaded by now
    if list(full_train.dataset.classes) != names:
        raise ValueError("torchvision CIFAR-100 class order != sorted superclass-json names")
    marked, _, _ = ds_mod.cifar100_dataloaders(batch_size=o.batch_size, data_dir=root, num_workers=0,
                                               class_to_replace=forget_idx, seed=o.split_seed,
                                               only_mark=True, shuffle=True)
    forget, retain = _split_marked(marked.dataset)
    log.info(f"forget {o.forget_class} (idx {forget_idx}): {len(forget)}  retain: {len(retain)}  "
             f"test: {len(test.dataset)}  superclass map verified: {sc_report}")
    return SimpleNamespace(class_names=names, forget_train=forget, retain_train=retain,
                           forget_eval=_as_eval(forget), retain_eval=_as_eval(retain),
                           test=test.dataset, val=val.dataset, base_train=full_train.dataset,
                           superclass_check=sc_report)


def make_loader(ds, batch_size: int, shuffle: bool, num_workers: int = 0):
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                                       pin_memory=torch.cuda.is_available())


def cycle(dl):
    while True:
        for x in dl:
            yield x



# --------------------------------------------------------------------------- preservers
RetainBatch = namedtuple("RetainBatch", "x y step")


class NoPreserver(Preserver):
    variant = "none"

    def setup(self, model, forget_dl, retain_dl, targets, forward_fn=None, device=None, **kw):
        self._resolve(model, targets)

    def loss(self, model, batch=None):
        return None


def retain_forward_seed(base_seed: int, step: int) -> int:
    return (int(base_seed) * 1_000_003 + 7_919 * (int(step) + 1)) % (2 ** 63 - 1)


def make_retain_loss_fn(base_seed: int):
    """R: cross-entropy on the retain batch (RL's own retain term), forward under fork_rng."""
    ce = nn.CrossEntropyLoss()

    def retain_loss_fn(model, batch: RetainBatch):
        with torch.random.fork_rng(devices=_cuda_devices()):
            torch.manual_seed(retain_forward_seed(base_seed, batch.step))
            return ce(model(batch.x), batch.y)

    return retain_loss_fn


def core_kwargs(o: SimpleNamespace) -> dict:
    """The UnlearnIntervalProtection kwargs of Classification/pipeline.run_intact_unlearn."""
    return dict(lambda_interval=float(o.lam), lower_percentile=float(o.lower_percentile),
                upper_percentile=float(o.upper_percentile), reduced_dim=int(o.reduced_dim),
                infinity_scale=float(o.infinity_scale), use_actual_bounds=bool(o.use_actual_bounds),
                normalize_protection=bool(o.normalize_protection))


def make_preserver(o: SimpleNamespace) -> Preserver:
    if o.variant == "R":
        return RetainLoss(make_retain_loss_fn(o.seed), alpha=o.alpha)
    if o.variant == "P":
        return PointwiseKeyLoss(mu=o.mu, key_seed=o.key_seed)
    if o.variant == "B":
        return BarrierLoss(**core_kwargs(o))
    return NoPreserver()


# --------------------------------------------------------------------------- SalUn mask
def hard_mask(gradients: Dict[str, torch.Tensor], ratio: float) -> Dict[str, torch.Tensor]:
    """Classification/generate_mask.save_gradient_ratio: global top-``ratio`` of |grad|."""
    all_elements = -torch.cat([t.flatten() for t in gradients.values()])
    threshold_index = int(len(all_elements) * ratio)
    ranks = torch.argsort(torch.argsort(all_elements))
    out, start = {}, 0
    for key, tensor in gradients.items():
        r = ranks[start:start + tensor.numel()]
        m = torch.zeros_like(r)
        m[r < threshold_index] = 1
        out[key] = m.reshape(tensor.shape)
        start += tensor.numel()
    return out


def compute_saliency_mask(model, forget_loader, device, ratio: float = 0.5) -> Dict[str, torch.Tensor]:
    """generate_mask.save_gradient_ratio on a loaded model: model.eval(), loss = -CE on the
    forget set, sum of grads per param, |.|, global threshold over ALL params."""
    ce = nn.CrossEntropyLoss()
    grads = {n: torch.zeros_like(p, device="cpu") for n, p in model.named_parameters()}
    was = model.training
    model.eval()
    for x, y in forget_loader:
        loss = -ce(model(x.to(device)), y.to(device))
        model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.grad is not None:
                    grads[n] += p.grad.detach().cpu()
    model.zero_grad(set_to_none=True)
    model.train(was)
    return hard_mask({n: g.abs() for n, g in grads.items()}, ratio)


# --------------------------------------------------------------------------- training
def set_bn_mode(model: nn.Module, bn_mode: str) -> None:
    model.train(bn_mode == "train")


def unlearn_steps(model, preserver: Preserver, optimizer, forget_iter, retain_iter, n_steps: int,
                  n_classes: int, device, *, draw_retain: bool = True, grad_mask=None,
                  bn_mode: str = "eval", log_freq: int = 10, runlog=None) -> dict:
    """RL forget step (CE to uniformly random labels, Classification/pipeline rl) + preserver.

    Order per step, identical for every variant: retain batch (augmentation draws),
    forget batch, random labels, forward, preserver term, clean backward, mask, step.
    """
    ce = nn.CrossEntropyLoss()
    needs_batch = isinstance(preserver, RetainLoss)
    set_bn_mode(model, bn_mode)
    last, t_window = {}, time.time()
    for step in range(n_steps):
        rb = None
        if draw_retain:
            xr, yr = next(retain_iter)
            rb = RetainBatch(xr.to(device), torch.as_tensor(yr).to(device), step)
        xf, yf = next(forget_iter)
        xf = xf.to(device)
        rand_t = torch.randint(0, n_classes, tuple(torch.as_tensor(yf).shape)).to(device)
        forget_loss = ce(model(xf), rand_t)
        if needs_batch:
            if rb is None:
                raise RuntimeError("RetainLoss needs draw_retain=True")
            pl = preserver.loss(model, rb)
        else:
            pl = preserver.loss(model)
        loss = forget_loss if pl is None else forget_loss + pl
        optimizer.zero_grad()
        model.zero_grad(set_to_none=True)
        loss.backward()
        if grad_mask is not None:
            for p, m in grad_mask:
                if p.grad is not None:
                    p.grad *= m
        optimizer.step()
        model.zero_grad(set_to_none=True)
        if (step + 1) % log_freq == 0 or step == n_steps - 1:
            last = {"forget_loss": float(forget_loss), "preserve_loss": float(pl) if pl is not None else 0.0,
                    "total_loss": float(loss)}
            log.info(f"step {step}: {last}")
            if runlog is not None:
                runlog.log_step_stats(step, (time.time() - t_window) / max(log_freq, 1),
                                      lr=optimizer.param_groups[0]["lr"], **last)
                t_window = time.time()
    return last


def prepare_training(o: SimpleNamespace, model, data, device) -> SimpleNamespace:
    """Preserver setup, SalUn mask, RE-SEED, loaders/iterators, optimizer."""
    from InTAct.intact import classification_forward_fn
    forget_dl = make_loader(data.forget_train, o.batch_size, True)
    retain_dl = make_loader(data.retain_train, o.batch_size, True)
    preserver = make_preserver(o)
    named = dict(model.named_parameters())
    masks, mask_names = None, None
    if METHODS[o.method]["mask"]:
        from barrier_plugin.hooks import module_params, resolve_target_modules
        ids = {id(p) for p in module_params(resolve_target_modules(model, o.targets))}
        mask_names = [n for n, p in named.items() if id(p) in ids]
        with torch.random.fork_rng(devices=_cuda_devices()):
            seed_everything(o.seed)
            full = compute_saliency_mask(model, forget_dl, device, o.mask_ratio)
        masks = {n: full[n] for n in mask_names}
    t0 = time.time()
    preserver.setup(model, forget_dl, retain_dl, o.targets, classification_forward_fn, device)
    setup_wall = time.time() - t0
    trainable = preserver.trainable_params(model)
    grad_mask = None
    if masks is not None:
        by_id = {id(p): n for n, p in named.items()}
        assert [by_id[id(p)] for p in trainable] == mask_names
        grad_mask = [(p, masks[by_id[id(p)]].to(device=p.device, dtype=p.dtype)) for p in trainable]
    seed_everything(o.seed)   # RE-SEED: setup / mask consumed the RNG differently per variant
    forget_iter, retain_iter = cycle(forget_dl), cycle(retain_dl)
    optimizer = torch.optim.SGD(trainable, lr=float(o.lr), momentum=float(o.momentum),
                                weight_decay=float(o.weight_decay))
    n_steps = int(o.epochs) * len(forget_dl)
    return SimpleNamespace(preserver=preserver, trainable=trainable, grad_mask=grad_mask, optimizer=optimizer,
                           forget_iter=forget_iter, retain_iter=retain_iter, n_steps=n_steps,
                           setup_wall=setup_wall)


def run_training(o: SimpleNamespace, model, data, device, runlog=None) -> dict:
    from exp.results_io import now_iso
    started = now_iso()
    prep = prepare_training(o, model, data, device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    last = unlearn_steps(model, prep.preserver, prep.optimizer, prep.forget_iter, prep.retain_iter, prep.n_steps,
                         len(data.class_names), device, draw_retain=o.draw_retain, grad_mask=prep.grad_mask,
                         bn_mode=o.bn_mode, log_freq=o.log_freq, runlog=runlog)
    wall = time.time() - t0
    desc = prep.preserver.describe(model)
    return {"steps": int(prep.n_steps), "wall_s": float(wall), "s_per_step": float(wall / max(prep.n_steps, 1)),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
            "trainable_params": desc["trainable_params"],
            "trainable_param_names_sha": desc["trainable_param_names_sha"],
            "setup_wall_s": float(prep.setup_wall), "preserver": desc, "last_log": last,
            "draw_retain": bool(o.draw_retain), "grad_mode": o.grad_mode, "bn_mode": o.bn_mode,
            "salun_mask": prep.grad_mask is not None, "started_at": started, "finished_at": now_iso()}


# --------------------------------------------------------------------------- base model
def train_base(o: SimpleNamespace, data, device) -> dict:
    """Classification/main_train.py recipe (BASE_RECIPE); resumable per epoch."""
    if not o.base_ckpt:
        raise SystemExit("--base_ckpt is required for --stage base")
    partial = o.base_ckpt + ".partial"
    seed_everything(o.base_seed)
    model = build_model(o, len(data.class_names)).to(device)
    opt = torch.optim.SGD(model.parameters(), o.base_lr, momentum=BASE_RECIPE["momentum"],
                          weight_decay=BASE_RECIPE["weight_decay"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=BASE_RECIPE["milestones"],
                                                 gamma=BASE_RECIPE["gamma"])
    start, hist = 0, []
    if os.path.exists(partial):
        st = torch.load(partial, map_location="cpu")
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        start, hist = int(st["epoch"]), st["history"]
        torch.set_rng_state(st["rng"])
        log.info(f"base: resuming at epoch {start}")
    loader = make_loader(data.base_train, o.base_batch_size, True, o.num_workers)
    ce = nn.CrossEntropyLoss()
    t0 = time.time()
    for epoch in range(start, o.base_epochs):
        model.train()
        for x, y in loader:
            loss = ce(model(x.to(device)), torch.as_tensor(y).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        val = accuracy(model, data.val, device, o.eval_batch_size) if data.val is not None else None
        hist.append({"epoch": epoch + 1, "loss": float(loss), "val_acc": val})
        log.info(f"base epoch {epoch + 1}/{o.base_epochs}: loss {float(loss):.4f} val {val}")
        os.makedirs(os.path.dirname(os.path.abspath(partial)), exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "epoch": epoch + 1, "history": hist,
                    "rng": torch.get_rng_state()}, partial)
    preds, labels = predict(model, data.test, device, o.eval_batch_size)
    info = {"recipe": {**BASE_RECIPE, "epochs": o.base_epochs, "lr": o.base_lr, "batch_size": o.base_batch_size,
                       "seed": o.base_seed, "split_seed": o.split_seed},
            "test_acc": float(100.0 * (preds == labels).mean()), "history": hist,
            "train_wall_s": time.time() - t0}
    torch.save({"state_dict": model.state_dict(), **info}, o.base_ckpt)
    Path(o.base_ckpt + ".json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    if os.path.exists(partial):
        os.remove(partial)
    log.info(f"base model -> {o.base_ckpt} (test acc {info['test_acc']:.2f})")
    return info


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, ds, device, batch_size: int = 512):
    was = model.training
    model.eval()
    preds, labels = [], []
    for x, y in make_loader(ds, batch_size, False):
        preds.append(model(x.to(device)).argmax(1).cpu())
        labels.append(torch.as_tensor(y).cpu())
    model.train(was)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def accuracy(model, ds, device, batch_size=512) -> float:
    p, y = predict(model, ds, device, batch_size)
    return float(100.0 * (p == y).mean())


def neighbour_metrics(test_pred, test_y, class_names: List[str], forget: str,
                      siblings: List[str]) -> Dict[str, float]:
    """Test-set accuracies (%): forget class, its superclass siblings, the other
    classes, all retained classes (SalUn TA: test set without the forget class)."""
    fi = class_names.index(forget)
    si = [class_names.index(s) for s in siblings]
    correct = test_pred == test_y

    def acc(mask):
        return float(100.0 * correct[mask].mean())

    out = {"forget_acc": acc(test_y == fi),
           "sibling_acc": acc(np.isin(test_y, si)),
           "other_acc": acc(~np.isin(test_y, si + [fi])),
           "test_acc": acc(test_y != fi)}
    for s, i in zip(siblings, si):
        out[f"sibling_acc/{s}"] = acc(test_y == i)
    out["neighbour/acc"] = out["sibling_acc"]
    return out


def compute_metrics(o: SimpleNamespace, model, data, device) -> Dict[str, float]:
    sc = load_superclasses()
    sib = siblings_of(o.forget_class, sc)
    tp, ty = predict(model, data.test, device, o.eval_batch_size)
    m = neighbour_metrics(tp, ty, data.class_names, o.forget_class, sib)
    m["forget_train_acc"] = accuracy(model, data.forget_eval, device, o.eval_batch_size)
    m["retain_acc"] = accuracy(model, data.retain_eval, device, o.eval_batch_size)
    m["ua"] = 100.0 - m["forget_train_acc"]
    m["ra"] = m["retain_acc"]
    return m


# --------------------------------------------------------------------------- stages
def _read_json(path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path, obj) -> None:
    from exp.results_io import atomic_write_text
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def data_index(name: str) -> int:
    return fine_class_names(load_superclasses()).index(name)


def _ckpt_path(o) -> str:
    return o.base_ckpt if o.method == "base" else os.path.join(o.run_dir, CKPT_REL)


def _ckpt_token(o) -> str:
    p = _ckpt_path(o)
    if not p or not os.path.exists(p):
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def stage_train(o, chash, runlog, data=None) -> Optional[dict]:
    if o.method == "base":
        return None
    tj = _read_json(os.path.join(o.run_dir, TRAIN_JSON))
    if tj and tj.get("config_hash") == chash and os.path.exists(os.path.join(o.run_dir, CKPT_REL)):
        log.info("train: ckpt + train.json with matching config hash exist; skipping")
        return tj
    data = data or load_data(o)
    device = _device()
    seed_everything(o.seed)
    model = load_base_model(o, len(data.class_names), device)
    stats = run_training(o, model, data, device, runlog=runlog)
    stats["config_hash"] = chash
    stats["superclass_check"] = getattr(data, "superclass_check", None)
    stats.update(WH.train_record(target_tensors(o, model)))   # AUDIT class 9
    os.makedirs(os.path.join(o.run_dir, "ckpts"), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "steps": stats["steps"]}, os.path.join(o.run_dir, CKPT_REL))
    _write_json(os.path.join(o.run_dir, TRAIN_JSON), stats)
    runlog.summary(**{f"train/{k}": v for k, v in stats.items() if isinstance(v, (int, float))})
    return stats


def target_tensors(o, model) -> dict:
    from barrier_plugin.hooks import resolve_target_modules
    return WH.module_tensors(model.state_dict(), resolve_target_modules(model, o.targets))


def stage_eval(o, data=None) -> dict:
    path = os.path.join(o.run_dir, EVAL_JSON)
    token = _ckpt_token(o)
    if not token:
        raise SystemExit(f"no checkpoint at {_ckpt_path(o)}; run --stage train first")
    cache = _read_json(path)
    if cache and cache.get("ckpt") == token and cache.get("metrics") and cache.get("weights"):
        return cache
    t0 = time.time()
    data = data or load_data(o)
    device = _device()
    if o.method == "base":
        model = load_base_model(o, len(data.class_names), device)
    else:
        model = build_model(o, len(data.class_names)).to(device)
        model.load_state_dict(torch.load(os.path.join(o.run_dir, CKPT_REL), map_location="cpu")["state_dict"])
    metrics = compute_metrics(o, model, data, device)
    rec = {"ckpt": token, "metrics": metrics, "wall_s": time.time() - t0,
           "weights": WH.eval_record(target_tensors(o, model)),
           "n": {"test": len(data.test), "forget_train": len(data.forget_eval),
                 "retain_train": len(data.retain_eval)}}
    _write_json(path, rec)
    return rec


def stage_merge(o, chash, runlog, data=None) -> dict:
    from exp.results_io import environment_info, now_iso, write_results
    ev = stage_eval(o, data)
    tj = _read_json(os.path.join(o.run_dir, TRAIN_JSON))
    try:
        if o.method == "base":
            base = build_model(o)
            ck = torch.load(o.base_ckpt, map_location="cpu")
            base.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
            WH.check_match(None, ev.get("weights"),
                           base_expected=WH.eval_record(target_tensors(o, base))["model_weights_sha256"])
        else:
            WH.check_match(tj, ev.get("weights"))
    except WH.WeightsMismatch as exc:
        raise SystemExit(f"{o.run_dir}: {exc}")
    train = None
    if o.method != "base":
        if not tj:
            raise SystemExit("train.json missing")
        train = {k: tj.get(k) for k in ("steps", "wall_s", "s_per_step", "peak_mem_gb", "trainable_params",
                                        "trainable_param_names_sha", "setup_wall_s", "preserver", "draw_retain",
                                        "grad_mode", "bn_mode", "salun_mask", "final_ckpt_sha256")}
    ident = job_identity(o)
    env = environment_info()
    if not env.get("cluster"):
        env["cluster"] = os.environ.get("SLURM_CLUSTER_NAME", "")
    table_tags, proxy = _registry_tags(o, ident["job_id"], chash)
    metrics = {k: float(v) for k, v in ev["metrics"].items() if np.isfinite(v)}
    rec = {
        "schema": 1, "run_id": f"{ident['job_id']}@{chash}#{env.get('slurm_job_id') or os.getpid()}",
        "job_id": ident["job_id"], "setting": "cls", "method": o.method,
        "variant": "none" if o.method == "base" else o.variant, "seed": int(o.seed),
        "table_tags": table_tags, "proxy": proxy, "config_hash": chash,
        "resolved_config": json.loads(json.dumps(o.resolved if o.resolved is not None else
                                                 {"options": training_options(o)}, default=str)),
        **env, "started_at": (tj or {}).get("started_at") or now_iso(), "finished_at": now_iso(),
        "train": train,
        "eval": {"wall_s": float(ev.get("wall_s", 0.0)), "n_samples": {k: int(v) for k, v in ev["n"].items()},
                 "prompt_list_sha": None, "eval_seed": None,
                 "model_weights_sha256": ev["weights"]["model_weights_sha256"],
                 "forget_class": {"name": o.forget_class, "index": data_index(o.forget_class)}},
        "metrics": metrics, "status": "complete", "kind": ident["kind"], "row": ident["row"],
        "notes": f"forget {o.forget_class}; siblings {siblings_of(o.forget_class, load_superclasses())}",
    }
    write_results(o.run_dir, rec)
    runlog.summary(**metrics)
    return rec


def _registry_tags(o, job_id: str, chash: str):
    if o.resolved is None:
        return [], True
    try:
        from exp.registry import expand, load_plan
        for j in expand(load_plan()):
            if j.job_id == job_id:
                if j.config_hash == chash:
                    return list(j.table_tags), bool(o.proxy)
                log.warning(f"{job_id}: plan hash {j.config_hash} != run hash {chash}; table_tags left empty")
                break
    except Exception as exc:  # pragma: no cover
        log.warning(f"registry lookup failed: {exc}")
    return [], bool(o.proxy)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    o = resolve_options(argv)
    stage = o.stage or "all"
    if stage == "base":
        train_base(o, load_data(o), _device())
        return 0
    o.run_dir = o.run_dir or os.environ.get("BARRIER_RUN_DIR")
    if not o.run_dir:
        raise SystemExit("--run_dir is required")
    os.makedirs(o.run_dir, exist_ok=True)
    chash = run_config_hash(o)
    runlog = RunLogger(o.run_dir, {"options": training_options(o), "config_hash": chash},
                       name=job_identity(o)["job_id"], group="cls")
    data = load_data(o) if stage == "all" else None
    if stage in ("all", "train"):
        stage_train(o, chash, runlog, data)
    if stage in ("all", "eval"):
        stage_eval(o, data)
    if stage in ("all", "merge"):
        rec = stage_merge(o, chash, runlog, data)
        log.info(f"results: {rec['metrics']}")
    runlog.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
