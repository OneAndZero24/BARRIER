"""The one checkpoint contract between the T2I trainers and every reader (eval, attacks).

Every trainer (settings/sd/train.py, settings/sd/advunlearn.py, settings/flux/train.py) writes

    <run_dir>/ckpt/manifest.json                {"format": "barrier-modules-v1", "setting": "sd" | "flux",
                                                 "component": "unet" | "transformer",
                                                 "file": "trained_modules.safetensors", "base_model": "<base label>",
                                                 "dtype": "float32", "keys": [...], "n_keys", "n_params",
                                                 "keys_sha", "sha256", "writer", ...free extra keys}
    <run_dir>/ckpt/trained_modules.safetensors  fp32 state-dict entries of the trained modules only, in the
                                                 diffusers naming of ``component``
                                                 (SD:   down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight,
                                                  Flux: transformer_blocks.15.ff.net.0.proj.weight / .bias)

(written with ``write_modules``; the tensor file first, the manifest last, both atomically, so a manifest
always names a complete file). Readers call ``find_checkpoint`` / ``read_modules`` / ``load_into``: base
component + ``load_state_dict(strict=False)`` of these entries, every key must exist with the same shape.

The trainers keep their own native files next to it (SD ``ckpts/unet_trained.pt``, AdvUnlearn
``ckpts/unet_attn2_qkv.pt`` + ``ckpts/MANIFEST.json``, Flux ``ckpt/checkpoint.json`` + ``lora.safetensors``);
nothing reads those for evaluation.

SD key names: training runs on the CompVis LatentDiffusion (``model.diffusion_model.*``), eval on the diffusers
UNet. ``compvis_to_diffusers_unet_key`` is the attention-block index arithmetic of diffusers'
``convert_ldm_unet_checkpoint`` (tests check it against that converter on the SD v1 layout and the test layout).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

MANIFEST_FORMAT = "barrier-modules-v1"
CKPT_DIR = "ckpt"
MANIFEST = "manifest.json"
MODULES_FILE = "trained_modules.safetensors"
DEFAULT_COMPONENT = {"sd": "unet", "flux": "transformer"}
# manifest label of the base the trained entries belong to (not a load path). SD: the non-EMA UNet of
# sd-v1-4-full-ema.ckpt, which readers convert (settings/eval/base_model.py), never the HF EMA copy.
BASE_MODEL = {"sd": "sd-v1-4-full-ema.ckpt:non-ema", "flux": "black-forest-labs/FLUX.1-dev"}
COMPVIS_UNET_PREFIX = "model.diffusion_model."
SD_LAYERS_PER_BLOCK = 2           # SD v1 UNet: num_res_blocks 2


def _contract_error(ck: Path, why: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"{why} in {ck}: expected ckpt/{MANIFEST} ({MANIFEST_FORMAT}) + ckpt/{MODULES_FILE} "
        "(settings/common/ckpt.py; settings/eval/README.md, 'Loader contract')")


def file_sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def keys_sha(keys) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- write
def write_modules(run_dir, setting: str, state: Dict, *, base_model: Optional[str] = None,
                  component: Optional[str] = None, writer: str = "", extra: Optional[dict] = None) -> dict:
    """Write ``state`` (diffusers keys of ``component``) as the eval contract; returns the manifest."""
    import torch
    from safetensors.torch import save_file
    if setting not in DEFAULT_COMPONENT:
        raise ValueError(f"unknown setting {setting!r}")
    if not state:
        raise ValueError("empty trained-module state dict")
    ck = Path(run_dir) / CKPT_DIR
    ck.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in state.items()}
    base_model = base_model or BASE_MODEL[setting]
    tmp = ck / f".{MODULES_FILE}.tmp"
    # no safetensors metadata: its header order is not stable, and the file sha is the eval weights id
    save_file(tensors, str(tmp))
    os.replace(tmp, ck / MODULES_FILE)
    return write_manifest(run_dir, setting, base_model=base_model, component=component, writer=writer, extra=extra)


def write_manifest(run_dir, setting: str, *, base_model: Optional[str] = None, component: Optional[str] = None,
                   writer: str = "", extra: Optional[dict] = None) -> dict:
    """Manifest for the existing ``ckpt/trained_modules.safetensors`` (keys, sizes and sha read from the file;
    used directly only to add the manifest to runs from before the contract without rewriting their file)."""
    from safetensors import safe_open
    ck = Path(run_dir) / CKPT_DIR
    with safe_open(str(ck / MODULES_FILE), "pt") as f:
        keys = sorted(f.keys())
        shapes = {k: f.get_slice(k).get_shape() for k in keys}
        dtypes = {f.get_slice(k).get_dtype() for k in keys}
    n_params = 0
    for shp in shapes.values():
        n = 1
        for d in shp:
            n *= int(d)
        n_params += n
    man = dict(extra or {})
    man.update({"format": MANIFEST_FORMAT, "setting": setting, "component": component or DEFAULT_COMPONENT[setting],
                "file": MODULES_FILE, "base_model": base_model or BASE_MODEL[setting],
                "dtype": "float32" if dtypes == {"F32"} else ",".join(sorted(dtypes)), "keys": keys,
                "n_keys": len(keys), "n_params": n_params, "keys_sha": keys_sha(keys),
                "sha256": file_sha256(ck / MODULES_FILE), "writer": writer})
    tmp = ck / f".{MANIFEST}.tmp"
    tmp.write_text(json.dumps(man, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, ck / MANIFEST)
    return man


# --------------------------------------------------------------------------- read
def read_manifest(run_dir) -> Optional[dict]:
    try:
        return json.loads((Path(run_dir) / CKPT_DIR / MANIFEST).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def checkpoint_complete(run_dir, setting: Optional[str] = None) -> bool:
    man = read_manifest(run_dir)
    if not man or man.get("format") != MANIFEST_FORMAT:
        return False
    if setting is not None and man.get("setting") != setting:
        return False
    return (Path(run_dir) / CKPT_DIR / man.get("file", MODULES_FILE)).exists()


def find_checkpoint(run_dir, setting: str) -> Tuple[Path, dict]:
    """(state-dict file, manifest) of a training run dir. Raises FileNotFoundError naming the contract."""
    ck = Path(run_dir) / CKPT_DIR
    man_p = ck / MANIFEST
    if not man_p.exists():
        raise _contract_error(ck, "no checkpoint manifest")
    man = json.loads(man_p.read_text())
    if man.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{man_p}: format {man.get('format')!r} != {MANIFEST_FORMAT!r}")
    if man.get("setting", setting) != setting:
        raise ValueError(f"{man_p}: setting {man.get('setting')!r} != {setting!r}")
    man.setdefault("component", DEFAULT_COMPONENT[setting])
    path = ck / man.get("file", MODULES_FILE)
    if not path.exists():
        raise _contract_error(ck, f"manifest names missing file {path.name}")
    return path, man


def load_state_dict_file(path) -> dict:
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    import torch
    sd = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    return sd


def read_modules(run_dir, setting: str, verify_sha: bool = False) -> Tuple[dict, dict]:
    path, man = find_checkpoint(run_dir, setting)
    if verify_sha and man.get("sha256") and file_sha256(path) != man["sha256"]:
        raise RuntimeError(f"sha256 mismatch for {path}")
    state = load_state_dict_file(path)
    if man.get("keys") is not None and sorted(state) != sorted(man["keys"]):
        raise RuntimeError(f"{path}: keys differ from the manifest's")
    return state, man


def apply_trained_modules(component, state: dict) -> dict:
    """Load a (partial) state dict over ``component`` (cast to its dtype). Every key must exist and match in
    shape; keys not in ``state`` keep the base weights. Returns {"n_keys", "n_params", "keys_sha"}."""
    own = component.state_dict()
    unknown = [k for k in state if k not in own]
    if unknown:
        raise KeyError(f"{len(unknown)} checkpoint keys not in the component, e.g. {unknown[:3]}")
    bad = [k for k, v in state.items() if tuple(v.shape) != tuple(own[k].shape)]
    if bad:
        raise ValueError(f"shape mismatch for {bad[:3]}")
    component.load_state_dict(state, strict=False)
    keys = sorted(state)
    return {"n_keys": len(keys), "n_params": int(sum(state[k].numel() for k in keys)), "keys_sha": keys_sha(keys)}


def load_into(component, run_dir, setting: str, verify_sha: bool = False) -> dict:
    """Base ``component`` + the run's trained modules, in place. Returns the manifest (+ "applied" info)."""
    state, man = read_modules(run_dir, setting, verify_sha=verify_sha)
    return {**man, "applied": apply_trained_modules(component, state)}


# --------------------------------------------------------------------------- SD key mapping
def _strip_prefix(key: str) -> str:
    return key[len(COMPVIS_UNET_PREFIX):] if key.startswith(COMPVIS_UNET_PREFIX) else key


def compvis_to_diffusers_unet_key(key: str, layers_per_block: int = SD_LAYERS_PER_BLOCK) -> str:
    """CompVis UNet attention key (with or without ``model.diffusion_model.``) -> diffusers UNet key.

    As diffusers' convert_ldm_unet_checkpoint: input_blocks.i.1 -> down_blocks.(i-1)//(L+1).attentions.(i-1)%(L+1),
    middle_block.1 -> mid_block.attentions.0, output_blocks.i.1 -> up_blocks.i//(L+1).attentions.i%(L+1)
    (L = layers_per_block = num_res_blocks); the part inside the SpatialTransformer keeps its name.
    Only SpatialTransformer keys are supported (KeyError otherwise)."""
    parts = _strip_prefix(key).split(".")
    n = layers_per_block + 1
    if parts[0] == "input_blocks" and len(parts) > 3 and parts[2] == "1":
        i = int(parts[1])
        return f"down_blocks.{(i - 1) // n}.attentions.{(i - 1) % n}." + ".".join(parts[3:])
    if parts[0] == "middle_block" and len(parts) > 2 and parts[1] == "1":
        return "mid_block.attentions.0." + ".".join(parts[2:])
    if parts[0] == "output_blocks" and len(parts) > 3 and parts[2] == "1":
        i = int(parts[1])
        return f"up_blocks.{i // n}.attentions.{i % n}." + ".".join(parts[3:])
    raise KeyError(f"not a CompVis SpatialTransformer key: {key}")


def diffusers_to_compvis_unet_key(key: str, layers_per_block: int = SD_LAYERS_PER_BLOCK,
                                  prefix: str = COMPVIS_UNET_PREFIX) -> str:
    """Inverse of ``compvis_to_diffusers_unet_key`` (returns the key with ``prefix``)."""
    parts = key.split(".")
    n = layers_per_block + 1
    if parts[0] == "down_blocks" and parts[2] == "attentions":
        b, a = int(parts[1]), int(parts[3])
        return f"{prefix}input_blocks.{b * n + a + 1}.1." + ".".join(parts[4:])
    if parts[0] == "mid_block" and parts[1] == "attentions" and parts[2] == "0":
        return f"{prefix}middle_block.1." + ".".join(parts[3:])
    if parts[0] == "up_blocks" and parts[2] == "attentions":
        b, a = int(parts[1]), int(parts[3])
        return f"{prefix}output_blocks.{b * n + a}.1." + ".".join(parts[4:])
    raise KeyError(f"not a diffusers UNet attention key: {key}")


def compvis_to_diffusers_unet_state(state: Dict, layers_per_block: int = SD_LAYERS_PER_BLOCK) -> Dict:
    out = {compvis_to_diffusers_unet_key(k, layers_per_block): v for k, v in state.items()}
    if len(out) != len(state):
        raise RuntimeError("CompVis -> diffusers key mapping is not injective")
    return out


def diffusers_to_compvis_unet_state(state: Dict, layers_per_block: int = SD_LAYERS_PER_BLOCK) -> Dict:
    return {diffusers_to_compvis_unet_key(k, layers_per_block): v for k, v in state.items()}


def sd_layers_per_block(sd_config) -> int:
    """``num_res_blocks`` of the CompVis UNet config (yaml path or dict); SD v1 = 2."""
    cfg = sd_config
    if not isinstance(cfg, dict):
        import yaml
        cfg = yaml.safe_load(Path(cfg).read_text())
    try:
        return int(cfg["model"]["params"]["unet_config"]["params"]["num_res_blocks"])
    except (KeyError, TypeError):
        return SD_LAYERS_PER_BLOCK


# --------------------------------------------------------------------------- exp run dirs
def upstream_run_dirs(run_dir, resolved: Optional[dict]) -> Dict[str, Path]:
    """{job_id: run dir} of the job's upstream jobs, from the resolved job config's ``upstream`` ({job_id:
    config_hash}, written by exp/registry.py) and the layout <results_root>/<setting>/<job_id>/<hash>
    (exp/runs.py ``run_dir``): this run dir's results_root/setting + the upstream's job id and hash."""
    from exp.runs import run_dir as layout
    up = (resolved or {}).get("upstream") or {}
    rd = Path(run_dir).resolve()
    results_root, setting = rd.parents[2], rd.parents[1].name
    return {jid: layout(results_root, setting, jid, h) for jid, h in up.items()}
