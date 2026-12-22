"""Results JSON schema v1 validator (see exp/SCHEMA.md). Pure python, no jsonschema dependency."""
from __future__ import annotations

import math
import re
from typing import Any

SCHEMA_VERSION = 1
HASH_RE = re.compile(r"^[0-9a-f]{12}$")

_STR = (str,)
_OPT_STR = (str, type(None))


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


TOP_LEVEL = {
    # name: (checker, description)
    "schema": (lambda v: v == SCHEMA_VERSION, "== 1"),
    "run_id": (lambda v: isinstance(v, str) and v != "", "non-empty str"),
    "job_id": (lambda v: isinstance(v, str) and v != "", "non-empty str"),
    "setting": (lambda v: isinstance(v, str) and v != "", "non-empty str"),
    "method": (lambda v: isinstance(v, str) and v != "", "non-empty str"),
    "variant": (lambda v: isinstance(v, str) and v != "", "non-empty str"),
    "seed": (_is_int, "int"),
    "table_tags": (lambda v: isinstance(v, list) and all(isinstance(t, str) for t in v), "list[str]"),
    "proxy": (lambda v: isinstance(v, bool), "bool"),
    "config_hash": (lambda v: isinstance(v, str) and bool(HASH_RE.match(v)), "12 lowercase hex chars"),
    "resolved_config": (lambda v: isinstance(v, dict), "dict"),
    "git_sha": (lambda v: isinstance(v, str), "str"),
    "git_dirty": (lambda v: isinstance(v, bool), "bool"),
    "core_sha256": (lambda v: isinstance(v, dict) and all(isinstance(k, str) and isinstance(s, str) for k, s in v.items()), "dict[str,str]"),
    "cluster": (lambda v: isinstance(v, str), "str"),
    "node": (lambda v: isinstance(v, str), "str"),
    "gpu": (lambda v: isinstance(v, str), "str"),
    "slurm_job_id": (lambda v: v is None or isinstance(v, str) or _is_int(v), "str|int|null"),
    "started_at": (lambda v: isinstance(v, str) and v != "", "ISO-8601 str"),
    "finished_at": (lambda v: isinstance(v, str) and v != "", "ISO-8601 str"),
    "train": (lambda v: v is None or isinstance(v, dict), "dict|null"),
    "eval": (lambda v: isinstance(v, dict), "dict"),
    "metrics": (lambda v: isinstance(v, dict), "dict"),
    "status": (lambda v: v == "complete", '== "complete"'),
}

OPTIONAL_TOP_LEVEL = {
    "kind": (lambda v: isinstance(v, str), "str"),
    "row": (lambda v: v is None or isinstance(v, str), "str|null"),
    "notes": (lambda v: isinstance(v, str), "str"),
}

TRAIN_FIELDS = {
    "steps": (lambda v: v is None or _is_int(v), "int|null"),
    "wall_s": (_is_num, "number"),
    "s_per_step": (lambda v: v is None or _is_num(v), "number|null"),
    "peak_mem_gb": (lambda v: v is None or _is_num(v), "number|null"),
    "trainable_params": (lambda v: v is None or _is_int(v), "int|null"),
    "trainable_param_names_sha": (lambda v: v is None or isinstance(v, str), "str|null"),
}

EVAL_FIELDS = {
    "wall_s": (_is_num, "number"),
    "n_samples": (lambda v: isinstance(v, dict) and all(isinstance(k, str) and _is_int(n) for k, n in v.items()), "dict[str,int]"),
    "prompt_list_sha": (lambda v: v is None or isinstance(v, str), "str|null"),
    "eval_seed": (lambda v: v is None or _is_int(v), "int|null"),
}


def _check_fields(obj: dict, spec: dict, prefix: str, errors: list[str]) -> None:
    for name, (ok, desc) in spec.items():
        if name not in obj:
            errors.append(f"{prefix}{name}: missing")
        elif not ok(obj[name]):
            errors.append(f"{prefix}{name}: expected {desc}, got {obj[name]!r}"[:200])


def validate(rec: Any) -> list[str]:
    """Return a list of human-readable errors; empty list means valid."""
    if not isinstance(rec, dict):
        return ["record is not a JSON object"]
    errors: list[str] = []
    _check_fields(rec, TOP_LEVEL, "", errors)
    for name, (ok, desc) in OPTIONAL_TOP_LEVEL.items():
        if name in rec and not ok(rec[name]):
            errors.append(f"{name}: expected {desc}")
    unknown = set(rec) - set(TOP_LEVEL) - set(OPTIONAL_TOP_LEVEL)
    if unknown:
        errors.append(f"unknown top-level keys: {sorted(unknown)}")
    if isinstance(rec.get("train"), dict):
        _check_fields(rec["train"], TRAIN_FIELDS, "train.", errors)
    if isinstance(rec.get("eval"), dict):
        _check_fields(rec["eval"], EVAL_FIELDS, "eval.", errors)
    if isinstance(rec.get("metrics"), dict):
        for k, v in rec["metrics"].items():
            if not isinstance(k, str) or not k:
                errors.append(f"metrics: bad key {k!r}")
            elif not _is_num(v):
                errors.append(f"metrics.{k}: expected finite number, got {v!r}")
    return errors
