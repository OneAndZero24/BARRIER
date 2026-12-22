"""On-disk run logging for the BARRIER campaign (replaces wandb as a hard dep).

Layout written under one run directory (see docs/icml2027/LOGGING.md)::

    <run_dir>/
        metrics.jsonl        one JSON object per log() call: {"step", "t", **scalars}
        summary.json         final / summary metrics (atomic rewrite on every update)
        runlog_config.json   the config dict passed to RunLogger / wandb.init
        run_info.json        id, name, project, group, tags, state, start/end time
        samples/<name>.png   small image grids
        tables/<name>.csv    tables (wandb.Table equivalents)
        artifacts.jsonl      artifact records (name, type, files, metadata); no copies

``wandb_shim()`` returns an object with the subset of the wandb module API that
the campaign code uses (init/log/summary/config/finish/Image/Table/Artifact/
log_artifact/run) and routes everything to a RunLogger.  It ignores unknown
kwargs and never raises.  ``get_wandb()`` returns the real wandb module when it is
installed and ``WANDB_MODE != disabled``, else the shim.

This module only imports the standard library at import time; torch,
torchvision, PIL and numpy are imported lazily where needed.
"""

from __future__ import annotations

import csv
import copy
import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional

log = logging.getLogger(__name__)

METRICS_FILE = "metrics.jsonl"
SUMMARY_FILE = "summary.json"
CONFIG_FILE = "runlog_config.json"
INFO_FILE = "run_info.json"
ARTIFACTS_FILE = "artifacts.jsonl"
# The shim keeps grids small: at most this many images per wandb.log() key.
SHIM_MAX_GRID_IMAGES = 16


# =============================================================================
# helpers
# =============================================================================

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_jsonable(v: Any) -> Any:
    """Convert tensors / numpy scalars / paths to plain JSON values.

    Note: a CUDA tensor passed here is synchronised by ``.item()``; callers in
    training loops pass Python floats they already computed.
    """
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v
    if isinstance(v, dict):
        return {str(k): _to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_jsonable(x) for x in v]
    numel = getattr(v, "numel", None)
    if callable(numel) and hasattr(v, "detach"):  # torch tensor
        try:
            return _to_jsonable(v.item() if numel() == 1 else v.detach().cpu().tolist())
        except Exception:
            pass
    if type(v).__module__.split(".")[0] == "numpy":
        try:
            return _to_jsonable(v.item() if getattr(v, "size", 0) == 1 else v.tolist())
        except Exception:
            pass
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    return str(v)


def _atomic_write_text(path: str, text: str) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_json(path: str, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(_to_jsonable(obj), indent=2, sort_keys=True, default=str))


def _safe_name(name: str) -> str:
    """'samples/0_airplane' -> 'samples__0_airplane' (one flat file per name)."""
    name = str(name).replace(os.sep, "__").replace("/", "__")
    name = re.sub(r"[^A-Za-z0-9._()\-=+]+", "_", name).strip("._")
    return name or "unnamed"


def _read_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return default


def _is_scalar(v: Any) -> bool:
    if isinstance(v, (bool, int, float, str)) or v is None:
        return True
    numel = getattr(v, "numel", None)
    if callable(numel):
        try:
            return numel() == 1
        except Exception:
            return False
    if type(v).__module__ == "numpy" and getattr(v, "ndim", 1) == 0:
        return True
    return False


# =============================================================================
# RunLogger
# =============================================================================

class RunLogger:
    """Append-only per-step metrics + atomic summary for one run directory."""

    def __init__(self, run_dir: str, config: Optional[dict] = None, *,
                 run_id: Optional[str] = None, name: Optional[str] = None,
                 project: Optional[str] = None, group: Optional[str] = None,
                 tags: Optional[Iterable[str]] = None):
        self.run_dir = os.path.abspath(os.fspath(run_dir))
        os.makedirs(self.run_dir, exist_ok=True)
        self.metrics_path = os.path.join(self.run_dir, METRICS_FILE)
        self.summary_path = os.path.join(self.run_dir, SUMMARY_FILE)
        self.config_path = os.path.join(self.run_dir, CONFIG_FILE)
        self.info_path = os.path.join(self.run_dir, INFO_FILE)
        self._finished = False

        # Merge with what a previous process wrote to the same run dir.
        prev = _read_json(self.summary_path, {})
        self._summary: Dict[str, Any] = prev if isinstance(prev, dict) else {}
        info = _read_json(self.info_path, {})
        self.info: Dict[str, Any] = info if isinstance(info, dict) else {}
        self.info.update({
            "id": run_id or self.info.get("id") or uuid.uuid4().hex[:8],
            "state": "running",
            "started_at": self.info.get("started_at") or _now_iso(),
            "pid": os.getpid(),
        })
        for k, v in (("name", name), ("project", project), ("group", group)):
            if v is not None:
                self.info[k] = v
        if tags is not None:
            self.info["tags"] = list(tags)
        self.info.setdefault("name", os.path.basename(self.run_dir))
        self._write_info()
        self.config: Dict[str, Any] = {}
        if config:
            self.update_config(config)

    # ---- identity ---------------------------------------------------------
    @property
    def run_id(self) -> str:
        return self.info["id"]

    def set_info(self, **kw) -> None:
        self.info.update({k: v for k, v in kw.items() if v is not None})
        self._write_info()

    def _write_info(self) -> None:
        try:
            _atomic_write_json(self.info_path, self.info)
        except Exception as exc:  # pragma: no cover - IO failure is non-fatal
            log.warning(f"runlog: could not write {self.info_path}: {exc}")

    def update_config(self, config: dict) -> None:
        try:
            self.config.update(_to_jsonable(dict(config)))
            _atomic_write_json(self.config_path, self.config)
        except Exception as exc:
            log.warning(f"runlog: could not write config: {exc}")

    # ---- per-step metrics -------------------------------------------------
    def log(self, step: Optional[int] = None, **scalars) -> None:
        rec = {"step": step, "t": time.time()}
        rec.update({str(k): _to_jsonable(v) for k, v in scalars.items()})
        line = json.dumps(rec, default=str)
        with open(self.metrics_path, "a") as f:
            f.write(line + "\n")
            f.flush()

    def log_step_stats(self, step: int, step_time_s: float,
                       peak_mem_gb: Optional[float] = None, **extra) -> None:
        """Log step time and peak memory (GB = 1e9 bytes) plus any extras."""
        if peak_mem_gb is None:
            peak_mem_gb = cuda_peak_mem_gb()
        self.log(step=step, step_time_s=step_time_s, peak_mem_gb=peak_mem_gb, **extra)

    # ---- summary ----------------------------------------------------------
    def summary(self, **metrics) -> Dict[str, Any]:
        self._summary.update({str(k): _to_jsonable(v) for k, v in metrics.items()})
        _atomic_write_json(self.summary_path, self._summary)
        return dict(self._summary)

    @property
    def summary_dict(self) -> Dict[str, Any]:
        return dict(self._summary)

    # ---- images / tables / artifacts --------------------------------------
    def save_image_grid(self, name: str, images_or_tensor: Any, nrow: int = 8,
                        normalize: bool = False) -> Optional[str]:
        """Save a small grid to <run_dir>/samples/<name>.png.

        Accepts a float tensor [B,C,H,W] / [C,H,W] in [0,1] (or set
        ``normalize``), or a list of image paths / PIL images / HWC uint8
        arrays / tensors.  Returns the written path (None if nothing to save).
        """
        out_dir = os.path.join(self.run_dir, "samples")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, _safe_name(name) + ".png")
        x = images_or_tensor
        if hasattr(x, "dim") and hasattr(x, "detach"):
            _save_tensor_grid(x, path, nrow=nrow, normalize=normalize)
            return path
        items = list(x) if isinstance(x, (list, tuple)) else [x]
        if not items:
            return None
        if all(hasattr(i, "dim") and hasattr(i, "detach") for i in items):
            import torch
            _save_tensor_grid(torch.stack([i.detach().float().cpu() for i in items]),
                              path, nrow=nrow, normalize=normalize)
            return path
        pil = [_to_pil(i) for i in items]
        pil = [p for p in pil if p is not None]
        if not pil:
            return None
        _pil_grid(pil, nrow).save(path)
        return path

    def log_table(self, name: str, rows: List[dict]) -> str:
        out_dir = os.path.join(self.run_dir, "tables")
        path = os.path.join(out_dir, _safe_name(name) + ".csv")
        cols: List[str] = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        os.makedirs(out_dir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tbl.", suffix=".tmp", dir=out_dir)
        with os.fdopen(fd, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({c: _cell(r.get(c, "")) for c in cols})
        os.replace(tmp, path)
        return path

    def log_artifact(self, name: str, type: Optional[str] = None,
                     files: Optional[List[str]] = None,
                     metadata: Optional[dict] = None) -> None:
        rec = {"t": time.time(), "name": name, "type": type,
               "files": [os.path.abspath(os.fspath(p)) for p in (files or [])],
               "metadata": _to_jsonable(metadata or {})}
        with open(os.path.join(self.run_dir, ARTIFACTS_FILE), "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()

    # ---- lifecycle --------------------------------------------------------
    def finish(self, state: str = "finished") -> None:
        if self._finished:
            return
        self._finished = True
        try:
            self.info.update({"state": state, "finished_at": _now_iso()})
            self._write_info()
        except Exception:
            pass

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finish("failed" if exc_type is not None else "finished")
        return False


def _cell(v: Any) -> Any:
    if isinstance(v, _Image):
        return v.path or ""
    v = _to_jsonable(v)
    if isinstance(v, (dict, list)):
        return json.dumps(v, default=str)
    return v


def cuda_peak_mem_gb() -> Optional[float]:
    """torch.cuda.max_memory_allocated() in GB (1e9 B), or None without CUDA."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    return None


def _save_tensor_grid(t: Any, path: str, nrow: int, normalize: bool) -> None:
    t = t.detach().float().cpu()
    if t.dim() == 3:
        t = t.unsqueeze(0)
    try:
        from torchvision.utils import save_image
        save_image(t, path, nrow=nrow, normalize=normalize)
        return
    except ImportError:
        pass
    if normalize:
        t = (t - t.min()) / (t.max() - t.min() + 1e-12)
    arrs = (t.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
    _pil_grid([_to_pil(a) for a in arrs], nrow).save(path)


def _to_pil(x: Any):
    from PIL import Image as PILImage
    try:
        if isinstance(x, _Image):
            x = x.path if x.path is not None else x.data
        if x is None:
            return None
        if isinstance(x, (str, os.PathLike)):
            with PILImage.open(x) as im:
                return im.convert("RGB")
        if isinstance(x, PILImage.Image):
            return x.convert("RGB")
        if hasattr(x, "detach"):
            t = x.detach().float().cpu()
            if t.dim() == 3 and t.shape[0] in (1, 3):
                t = t.permute(1, 2, 0)
            if t.max() <= 1.0:
                t = t * 255
            x = t.clamp(0, 255).byte().numpy()
        import numpy as np
        a = np.asarray(x)
        if a.dtype != np.uint8:
            a = np.clip(a * (255 if a.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
        if a.ndim == 3 and a.shape[-1] == 1:
            a = a[..., 0]
        return PILImage.fromarray(a).convert("RGB")
    except Exception as exc:
        log.warning(f"runlog: could not convert image ({exc})")
        return None


def _pil_grid(images: list, nrow: int, pad: int = 2):
    from PIL import Image as PILImage
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    ncol = max(1, min(nrow, len(images)))
    nrows = int(math.ceil(len(images) / ncol))
    grid = PILImage.new("RGB", (ncol * w + (ncol + 1) * pad, nrows * h + (nrows + 1) * pad))
    for idx, im in enumerate(images):
        r, c = divmod(idx, ncol)
        grid.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    return grid


# ---- process-wide registry (one logger per run dir) -------------------------

_REGISTRY: Dict[str, RunLogger] = {}


def get_run_logger(run_dir: str, config: Optional[dict] = None, **kw) -> RunLogger:
    """Return the RunLogger for ``run_dir`` (created once per process)."""
    key = os.path.realpath(os.path.abspath(os.fspath(run_dir)))
    lg = _REGISTRY.get(key)
    if lg is None:
        lg = RunLogger(run_dir, config, **kw)
        _REGISTRY[key] = lg
    else:
        if config:
            lg.update_config(config)
        if kw:
            lg.set_info(**{k: v for k, v in kw.items() if k != "run_id"})
    return lg


# =============================================================================
# wandb shim
# =============================================================================

class _Image:
    def __init__(self, data_or_path: Any = None, caption: Optional[str] = None, *a, **kw):
        self.caption = caption
        if isinstance(data_or_path, (str, os.PathLike)):
            self.path, self.data = os.fspath(data_or_path), None
        else:
            self.path, self.data = None, data_or_path


class _Table:
    def __init__(self, columns: Optional[List[str]] = None, data: Optional[list] = None,
                 rows: Optional[list] = None, dataframe: Any = None, *a, **kw):
        self.columns = list(columns or [])
        self.data: List[list] = []
        if dataframe is not None:
            try:
                self.columns = [str(c) for c in dataframe.columns]
                data = dataframe.values.tolist()
            except Exception:
                pass
        for row in (data if data is not None else rows) or []:
            self.add_data(*row)

    def add_data(self, *row, **kw) -> None:
        self.data.append(list(row))

    def to_rows(self) -> List[dict]:
        cols = self.columns or [f"c{i}" for i in range(max((len(r) for r in self.data), default=0))]
        return [{c: (r[i] if i < len(r) else "") for i, c in enumerate(cols)} for r in self.data]


class _Artifact:
    def __init__(self, name: Optional[str] = None, type: Optional[str] = None,
                 metadata: Optional[dict] = None, *a, **kw):
        self.name, self.type, self.metadata = name, type, dict(metadata or {})
        self.files: List[str] = []

    def add_file(self, local_path: Any = None, *a, **kw) -> None:
        if local_path is not None:
            self.files.append(os.fspath(local_path))

    def add_dir(self, local_path: Any = None, *a, **kw) -> None:
        self.add_file(local_path)

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _noop


def _noop(*a, **kw):
    return None


class _Config(dict):
    """dict with wandb.config-style attribute access and tolerant update()."""

    def update(self, d: Any = None, *a, **kw) -> None:  # allow_val_change etc. ignored
        try:
            if d:
                dict.update(self, dict(d))
            extra = {k: v for k, v in kw.items() if k not in ("allow_val_change",)}
            if extra:
                dict.update(self, extra)
        except Exception:
            pass

    def setdefaults(self, d: Any = None, *a, **kw) -> None:
        for k, v in dict(d or {}).items():
            self.setdefault(k, v)

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return self.get(item)

    def __setattr__(self, key, value):
        self[key] = value


class _Summary:
    def __init__(self, shim: "WandbShim"):
        self._shim = shim
        self._data: Dict[str, Any] = {}

    def update(self, d: Any = None, *a, **kw) -> None:
        try:
            data = dict(d or {})
            data.update(kw)
            self._data.update(data)
            self._shim._emit(("summary", data))
        except Exception as exc:
            log.warning(f"wandb_shim.summary.update ignored: {exc}")

    def __setitem__(self, k, v):
        self.update({k: v})

    def __getitem__(self, k):
        return self._data[k]

    def get(self, k, default=None):
        return self._data.get(k, default)

    def keys(self):
        return self._data.keys()

    def items(self):
        return self._data.items()


class _Run:
    def __init__(self, shim: "WandbShim"):
        self._shim = shim
        self.id = uuid.uuid4().hex[:8]
        self.name = None
        self.project = None
        self.group = None
        self.entity = None
        self.tags: List[str] = []

    @property
    def dir(self):
        return self._shim.run_dir

    @property
    def summary(self):
        return self._shim.summary

    @property
    def config(self):
        return self._shim.config

    def log(self, *a, **kw):
        return self._shim.log(*a, **kw)

    def finish(self, *a, **kw):
        return self._shim.finish(*a, **kw)

    def log_artifact(self, *a, **kw):
        return self._shim.log_artifact(*a, **kw)

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _noop


class WandbShim:
    """Drop-in for the subset of the ``wandb`` module used in this repo.

    Records go to ``RunLogger(run_dir)``.  Until a run dir is known (call
    ``set_run_dir``), records are buffered in memory; ``finish()`` falls back
    to ``$BARRIER_RUN_DIR``, ``init(dir=...)`` or ``./runlog/<run id>``.
    """

    Image = _Image
    Table = _Table
    Artifact = _Artifact
    is_shim = True

    def __init__(self, run_dir: Optional[str] = None):
        self.config = _Config()
        self.summary = _Summary(self)
        self.run = _Run(self)
        self._logger: Optional[RunLogger] = None
        self._buffer: List[tuple] = []
        self._step = 0
        self._init_dir: Optional[str] = None
        self._finished = False
        if run_dir:
            self.set_run_dir(run_dir)

    # -- wiring ---------------------------------------------------------------
    @property
    def run_dir(self) -> Optional[str]:
        return self._logger.run_dir if self._logger else None

    @property
    def logger(self) -> Optional[RunLogger]:
        return self._logger

    def set_run_dir(self, run_dir: str) -> Optional[RunLogger]:
        try:
            self._logger = get_run_logger(
                run_dir, dict(self.config) or None, run_id=self.run.id,
                name=self.run.name, project=self.run.project, group=self.run.group,
                tags=self.run.tags or None,
            )
            buf, self._buffer = self._buffer, []
            for rec in buf:
                self._write(rec)
            return self._logger
        except Exception as exc:
            log.warning(f"wandb_shim.set_run_dir({run_dir}) failed: {exc}")
            return None

    def _emit(self, rec: tuple) -> None:
        if self._logger is None:
            self._buffer.append(rec)
        else:
            self._write(rec)

    def _write(self, rec: tuple) -> None:
        lg = self._logger
        try:
            kind = rec[0]
            if kind == "log":
                _, data, step = rec
                scalars = {}
                for k, v in data.items():
                    if isinstance(v, _Image) or (isinstance(v, (list, tuple)) and v
                                                 and all(isinstance(i, _Image) for i in v)):
                        imgs = [v] if isinstance(v, _Image) else list(v)
                        p = lg.save_image_grid(k, imgs[:SHIM_MAX_GRID_IMAGES], nrow=8)
                        caps = [i.caption for i in imgs if i.caption]
                        if p is not None:
                            scalars[k] = {"_type": "images", "path": p, "n": len(imgs),
                                          "captions": caps[:8]}
                    elif isinstance(v, _Table):
                        p = lg.log_table(k, v.to_rows())
                        scalars[k] = {"_type": "table", "path": p, "n": len(v.data)}
                    elif _is_scalar(v) or isinstance(v, (dict, list, tuple)):
                        scalars[k] = v
                    else:
                        scalars[k] = str(v)
                if scalars:
                    lg.log(step=step, **scalars)
            elif kind == "summary":
                lg.summary(**rec[1])
            elif kind == "artifact":
                art = rec[1]
                lg.log_artifact(art.name, art.type, art.files, art.metadata)
        except Exception as exc:
            log.warning(f"wandb_shim: dropped record ({exc})")

    # -- wandb API -------------------------------------------------------------
    def init(self, *a, project=None, entity=None, group=None, tags=None, name=None,
             config=None, dir=None, id=None, **kw):
        try:
            self.run.project, self.run.entity, self.run.group = project, entity, group
            self.run.name = name
            self.run.tags = list(tags or [])
            if id:
                self.run.id = str(id)
            if config:
                try:
                    cfg = copy.deepcopy(dict(config))
                except Exception:
                    cfg = dict(config)
                dict.update(self.config, cfg)
            self._init_dir = dir
            if self._logger is not None:
                self._logger.update_config(dict(self.config))
                self._logger.set_info(project=project, group=group, name=name,
                                      tags=self.run.tags)
        except Exception as exc:
            log.warning(f"wandb_shim.init ignored: {exc}")
        return self.run

    def log(self, data: Any = None, step: Optional[int] = None, commit: Any = None, *a, **kw):
        try:
            if step is None:
                step = self._step
            self._step = max(self._step, int(step)) + 1
            self._emit(("log", dict(data or {}), step))
        except Exception as exc:
            log.warning(f"wandb_shim.log ignored: {exc}")

    def log_artifact(self, artifact: Any = None, *a, **kw):
        try:
            if isinstance(artifact, _Artifact):
                self._emit(("artifact", artifact))
        except Exception as exc:
            log.warning(f"wandb_shim.log_artifact ignored: {exc}")

    def finish(self, *a, exit_code: Optional[int] = None, **kw):
        try:
            if self._logger is None and (self._buffer or self.summary._data):
                fallback = (os.environ.get("BARRIER_RUN_DIR") or self._init_dir
                            or os.path.join(os.getcwd(), "runlog", self.run.id))
                self.set_run_dir(fallback)
            if self._logger is not None:
                self._logger.finish("failed" if exit_code else "finished")
        except Exception as exc:
            log.warning(f"wandb_shim.finish ignored: {exc}")

    def __getattr__(self, item):
        # wandb.watch / define_metric / alert / save / Api / util ... -> no-op
        if item.startswith("__"):
            raise AttributeError(item)
        return _noop


_SHIM: Optional[WandbShim] = None


def wandb_shim(run_dir: Optional[str] = None, new: bool = False) -> WandbShim:
    """Process-wide shim singleton (``new=True`` makes a fresh one)."""
    global _SHIM
    if _SHIM is None or new:
        _SHIM = WandbShim()
    if run_dir:
        _SHIM.set_run_dir(run_dir)
    return _SHIM


def wandb_disabled() -> bool:
    return (os.environ.get("WANDB_MODE", "").strip().lower() == "disabled"
            or os.environ.get("WANDB_DISABLED", "").strip().lower() in ("1", "true", "yes")
            or os.environ.get("BARRIER_NO_WANDB", "").strip().lower() in ("1", "true", "yes"))


def get_wandb(enabled: bool = True):
    """Real ``wandb`` module if enabled, installed and not disabled; else the shim."""
    if not enabled or wandb_disabled():
        return wandb_shim()
    try:
        import wandb  # noqa: F401
        return wandb
    except Exception:
        return wandb_shim()


def is_shim(wb: Any) -> bool:
    return isinstance(wb, WandbShim)


def bind_run_dir(wb: Any, run_dir: str, config: Optional[dict] = None, **info) -> RunLogger:
    """Point a shim at ``run_dir`` (no-op for real wandb) and return its RunLogger.

    ``info`` (e.g. group=..., project=..., tags=...) goes to run_info.json, so
    local analysis can filter like it did on wandb groups.  With real wandb the
    wandb run id is recorded too.
    """
    lg = wb.set_run_dir(run_dir) if is_shim(wb) else None
    if lg is None:
        lg = get_run_logger(run_dir)
    if config:
        lg.update_config(config)
    if not is_shim(wb):
        rid = getattr(getattr(wb, "run", None), "id", None)
        if rid:
            info.setdefault("wandb_run_id", rid)
    if info:
        lg.set_info(**info)
    return lg


# =============================================================================
# local "Api": read runs back from results directories
# =============================================================================

class LocalRun:
    """wandb.Api run lookalike: .id .name .state .config .summary .path .group"""

    def __init__(self, path: str):
        self.path = path
        info = _read_json(os.path.join(path, INFO_FILE), {}) or {}
        summ = _read_json(os.path.join(path, SUMMARY_FILE), None)
        if summ is None:  # legacy pipelines: metrics.json only
            summ = _read_json(os.path.join(path, "metrics.json"), {}) or {}
            if not info:
                info = {"state": "finished"}
        self.summary: Dict[str, Any] = summ if isinstance(summ, dict) else {}
        cfg = _read_json(os.path.join(path, CONFIG_FILE), {}) or {}
        self.config: Dict[str, Any] = cfg if isinstance(cfg, dict) else {}
        self.id = info.get("id") or os.path.basename(path)
        self.name = info.get("name") or os.path.basename(path)
        self.state = info.get("state", "unknown")
        self.group = info.get("group")
        self.project = info.get("project")
        self.tags = info.get("tags") or []
        self.url = path

    def __repr__(self) -> str:
        return f"LocalRun({self.path!r}, state={self.state!r})"


def iter_local_runs(root: str, group: Optional[str] = None,
                    states: Optional[Iterable[str]] = None,
                    include_legacy: bool = True) -> Iterator[LocalRun]:
    """Yield runs under ``root`` (recursive): dirs holding summary.json
    (or, with ``include_legacy``, a bare metrics.json)."""
    states = set(states) if states else None
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if SUMMARY_FILE in filenames or (include_legacy and "metrics.json" in filenames):
            run = LocalRun(dirpath)
            if group is not None and run.group != group:
                continue
            if states is not None and run.state not in states:
                continue
            yield run
